"""Contratos de comunicación entre agentes, inspirados en A2A (Agent2Agent).

Conceptos A2A que se reflejan aquí:
  - AgentCard  : "tarjeta" pública del agente (nombre, descripción, rol, skills, herramientas,
                 entradas/salidas, restricciones, ejemplo de llamada). Se publica en agent_cards/*.json.
  - A2ATask    : mensaje de solicitud que un agente (normalmente el Orquestador) envía a otro.
  - A2AResult  : respuesta con estado del ciclo de vida de la tarea (completed / rejected / failed).
  - AgentRegistry.dispatch : único punto de envío -> valida skill, mide latencia y registra la
                 llamada en agent_call_log (trazabilidad exigida por la rúbrica).

TODOS los agentes (RAG, WebSearch, Resumidor, Transaccional) deben heredar de BaseAgent.
"""
from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from common.config import ROOT_DIR


class Skill(BaseModel):
    name: str
    description: str


class AgentCard(BaseModel):
    agent_name: str
    description: str
    role: str
    model: str
    skills: list[Skill]
    allowed_tools: list[str]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    restrictions: list[str]
    example_call: dict[str, Any]
    version: str = "1.0"

    def save(self, folder: Path | None = None) -> Path:
        folder = folder or ROOT_DIR / "agent_cards"
        folder.mkdir(exist_ok=True)
        path = folder / f"{self.agent_name}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


class A2ATask(BaseModel):
    """Solicitud entre agentes."""
    task_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str | None = None
    trace_id: str | None = None                 # id de traza de Langfuse para enlazar spans
    user_id: str | None = None
    sender: str = "OrchestratorAgent"
    receiver: str
    skill: str
    justification: str                          # por qué el emisor delega en este agente
    input: dict[str, Any]                       # p.ej. {"query": "...", "context": "..."}
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class Source(BaseModel):
    """Evidencia usada por el agente (fragmento RAG, URL web, tabla/consulta MCP, mensaje de memoria)."""
    kind: Literal["notes", "web", "mcp", "memory"]
    title: str
    reference: str | None = None                # archivo/página, URL, herramienta MCP, id de mensaje
    author: str | None = None
    snippet: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class A2AResult(BaseModel):
    task_id: str
    agent_name: str
    status: Literal["completed", "rejected", "failed"]
    answer: str
    sources: list[Source] = Field(default_factory=list)
    data_used: dict[str, Any] = Field(default_factory=dict)  # explicación de datos usados (regla MCP)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)       # tokens / modelo
    latency_ms: int | None = None
    error: str | None = None


class BaseAgent(ABC):
    card: AgentCard

    @property
    def name(self) -> str:
        return self.card.agent_name

    @abstractmethod
    def handle(self, task: A2ATask) -> A2AResult:
        """Procesa la tarea. Nunca debe lanzar excepciones hacia el orquestador: devolver status=failed."""


class AgentRegistry:
    """Registro + despachador. El Orquestador sólo habla con otros agentes a través de dispatch()."""

    def __init__(self, call_logger=None):
        self._agents: dict[str, BaseAgent] = {}
        self._logger = call_logger      # callable(task, result) -> None (ver memory.store.log_agent_call)

    def register(self, agent: BaseAgent) -> None:
        self._agents[agent.name] = agent

    def cards(self) -> list[AgentCard]:
        return [a.card for a in self._agents.values()]

    def get(self, name: str) -> BaseAgent:
        return self._agents[name]

    def dispatch(self, task: A2ATask) -> A2AResult:
        t0 = time.perf_counter()
        agent = self._agents.get(task.receiver)
        if agent is None:
            result = A2AResult(task_id=task.task_id, agent_name=task.receiver, status="failed",
                               answer="", error=f"Agente desconocido: {task.receiver}")
        elif task.skill not in {s.name for s in agent.card.skills}:
            result = A2AResult(task_id=task.task_id, agent_name=agent.name, status="rejected", answer="",
                               error=f"{agent.name} no tiene el skill '{task.skill}'")
        else:
            try:
                result = agent.handle(task)
            except Exception as exc:  # contrato: el orquestador siempre recibe un A2AResult
                result = A2AResult(task_id=task.task_id, agent_name=agent.name, status="failed", answer="",
                                   error=f"{type(exc).__name__}: {exc}")
        result.latency_ms = result.latency_ms or int((time.perf_counter() - t0) * 1000)
        if self._logger:
            try:
                self._logger(task, result)
            except Exception as exc:  # pragma: no cover
                print(f"[registry] no se pudo registrar la llamada: {exc}")
        return result


def to_json(model: BaseModel) -> str:
    return json.dumps(model.model_dump(), ensure_ascii=False, default=str)
