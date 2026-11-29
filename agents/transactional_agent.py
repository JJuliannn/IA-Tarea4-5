"""Agente Transaccional (modelo medio). Consulta la BD ficticia ÚNICAMENTE a través del MCP Server.

No importa psycopg ni conoce credenciales de la BD transaccional: lanza `python -m mcp_server.server`
por stdio, descubre sus herramientas (list_tools) y deja que Claude decida cuáles invocar.
Los campos de contexto (agent_name, session_id, trace_id) los inyecta el agente, no el modelo,
para que la auditoría del MCP no pueda ser falseada por el LLM.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import date

from mcp import Client, StdioServerParameters

from common.config import MODELS, ROOT_DIR
from common.contracts import A2AResult, A2ATask, AgentCard, BaseAgent, Skill, Source
from common.llm import chat, text_of
from common.tracing import current_trace_id, observe, update_span

AGENT_NAME = "TransactionalAgent"
_INJECTED = {"agent_name", "session_id", "trace_id"}
MAX_STEPS = 6

CARD = AgentCard(
    agent_name=AGENT_NAME,
    description="Agente especializado en consultar transacciones financieras FICTICIAS mediante el MCP Server "
                "fintrack-mcp, detectar actividad sospechosa y abrir casos de revisión de fraude.",
    role="Especialista transaccional / antifraude. Única puerta de acceso a datos transaccionales.",
    model=MODELS.medium,
    skills=[
        Skill(name="query_transactions", description="Responder preguntas sobre transacciones, clientes y alertas."),
        Skill(name="create_fraud_case", description="Abrir un caso de revisión de fraude para una transacción."),
    ],
    allowed_tools=["mcp:get_transaction_by_id", "mcp:search_transactions", "mcp:get_customer_risk_summary",
                   "mcp:get_recent_flagged_transactions", "mcp:create_fraud_case", "mcp:list_fraud_cases",
                   "mcp:get_tool_usage_rules"],
    input_schema={"type": "object", "required": ["query"],
                  "properties": {"query": {"type": "string", "description": "Pregunta del usuario en lenguaje natural"},
                                 "context": {"type": "string", "description": "Contexto de la conversación (opcional)"}}},
    output_schema={"type": "object", "description": "A2AResult: answer + data_used (herramientas, tablas, filtros, "
                   "reglas aplicadas) + tool_calls + sources(kind='mcp')"},
    restrictions=[
        "No accede directamente a la base de datos; sólo vía MCP Server.",
        "Toda llamada al MCP incluye una justificación.",
        "Nunca muestra números de cuenta completos (sólo ****1234) ni datos personales.",
        "No modifica transacciones; sólo puede crear casos de fraude.",
        "No realiza consultas masivas sin filtros; las búsquedas históricas llevan rango de fechas.",
        "Explica qué datos usó para llegar a cada conclusión.",
        "No usa búsqueda web ni los apuntes del curso.",
    ],
    example_call={
        "receiver": AGENT_NAME, "skill": "query_transactions",
        "justification": "El usuario pregunta por transacciones sospechosas recientes.",
        "input": {"query": "¿Qué transacciones sospechosas hubo en los últimos 7 días?"},
    },
)

SYSTEM = """Eres TransactionalAgent, analista antifraude de una organización FICTICIA. Hoy es {today}.
Sólo puedes obtener datos llamando a las herramientas MCP disponibles. Reglas obligatorias:
1. Cada llamada lleva `justification`: explica en una oración concreta para qué necesitas los datos y cita
   la pregunta del usuario (mínimo 20 caracteres).
2. Usa la herramienta más específica. Para búsquedas usa date_from/date_to (máx 90 días) y al menos un filtro.
   Si el usuario no da fechas, usa un rango razonable que termine hoy y dilo en la respuesta.
3. Nunca pidas ni muestres números de cuenta completos, cédulas, correos, teléfonos o nombres completos.
   Si el usuario los pide, explica que la política lo impide y ofrece la versión anonimizada.
4. Si una herramienta responde status="rejected", NO intentes evadir la regla: explica al usuario qué regla
   se aplicó y cómo reformular la consulta.
5. No inventes datos: todo número de tu respuesta debe salir de un resultado de herramienta.
6. Sólo usa create_fraud_case si el usuario lo pide explícitamente o el orquestador lo indica.
7. Responde en español, conciso, y termina con una sección "Datos utilizados:" que liste herramientas,
   tablas, filtros, cantidad de filas y reglas aplicadas.
"""


def _tool_schema(tool) -> dict:
    schema = json.loads(json.dumps(tool.inputSchema if hasattr(tool, "inputSchema") else tool.input_schema))
    for k in _INJECTED:
        schema.get("properties", {}).pop(k, None)
    if "required" in schema:
        schema["required"] = [r for r in schema["required"] if r not in _INJECTED]
    return {"name": tool.name, "description": tool.description or "", "input_schema": schema}


def _tool_payload(result) -> dict:
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    texts = [getattr(c, "text", "") for c in getattr(result, "content", []) or []]
    try:
        return json.loads("".join(texts))
    except json.JSONDecodeError:
        return {"status": "error" if getattr(result, "isError", False) else "ok", "message": "".join(texts)}


class TransactionalAgent(BaseAgent):
    card = CARD

    def __init__(self, server_cmd: list[str] | None = None):
        cmd = server_cmd or [sys.executable, "-m", "mcp_server.server"]
        self._server = StdioServerParameters(command=cmd[0], args=cmd[1:], cwd=str(ROOT_DIR))

    @observe(name="agent.TransactionalAgent", as_type="agent")
    def handle(self, task: A2ATask) -> A2AResult:
        update_span(input=task.model_dump())
        result = asyncio.run(self._run(task))
        update_span(output=result.model_dump())
        return result

    async def _run(self, task: A2ATask) -> A2AResult:
        t0 = time.perf_counter()
        trace_id = task.trace_id or current_trace_id()
        query = task.input.get("query", "")
        context = task.input.get("context")
        user_msg = query if not context else f"Contexto de la conversación:\n{context}\n\nSolicitud: {query}"
        if task.skill == "create_fraud_case":
            user_msg += "\n\n(El orquestador autoriza crear un caso de fraude si los datos lo justifican.)"
        messages: list[dict] = [{"role": "user", "content": user_msg}]
        tool_calls: list[dict] = []
        usage = {"model": MODELS.medium, "input_tokens": 0, "output_tokens": 0}
        rejected = False

        async with Client(self._server) as mcp:
            tools = [_tool_schema(t) for t in (await mcp.list_tools()).tools]
            resp = None
            for _ in range(MAX_STEPS):
                resp = chat(model=MODELS.medium, system=SYSTEM.format(today=date.today().isoformat()),
                            messages=messages, tools=tools, effort="medium", agent=AGENT_NAME)
                usage["input_tokens"] += resp.usage.input_tokens
                usage["output_tokens"] += resp.usage.output_tokens
                if resp.stop_reason != "tool_use":
                    break
                messages.append({"role": "assistant", "content": resp.content})
                results = []
                for block in [b for b in resp.content if b.type == "tool_use"]:
                    args = dict(block.input) | {"agent_name": AGENT_NAME, "session_id": task.session_id,
                                                "trace_id": trace_id}
                    payload = await self._call_mcp(mcp, block.name, args)
                    rejected |= payload.get("status") == "rejected"
                    tool_calls.append({"tool": f"mcp:{block.name}", "arguments": block.input,
                                       "status": payload.get("status"), "message": payload.get("message"),
                                       "row_count": payload.get("row_count"), "data_used": payload.get("data_used"),
                                       "rules_applied": payload.get("rules_applied")})
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                                    "is_error": payload.get("status") == "error"})
                messages.append({"role": "user", "content": results})

        answer = text_of(resp) if resp is not None else ""
        if resp is not None and resp.stop_reason == "refusal":
            answer = answer or "La solicitud fue rechazada por las políticas de seguridad del modelo."
        status = "completed"
        if rejected and not any(c["status"] == "ok" for c in tool_calls):
            status = "rejected"
        return A2AResult(
            task_id=task.task_id, agent_name=AGENT_NAME, status=status, answer=answer,
            sources=[Source(kind="mcp", title=c["tool"], reference=json.dumps(c["arguments"], ensure_ascii=False),
                            metadata={"status": c["status"], "row_count": c["row_count"]}) for c in tool_calls],
            data_used={"mcp_calls": [{k: c[k] for k in ("tool", "status", "row_count", "data_used", "rules_applied")}
                                     for c in tool_calls]},
            tool_calls=tool_calls, usage=usage, latency_ms=int((time.perf_counter() - t0) * 1000))

    @observe(name="mcp.call_tool", as_type="tool")
    async def _call_mcp(self, mcp: Client, name: str, args: dict) -> dict:
        update_span(name=f"mcp.{name}", input={k: v for k, v in args.items() if k not in _INJECTED})
        try:
            payload = _tool_payload(await mcp.call_tool(name, args))
        except Exception as exc:
            payload = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        update_span(output=payload, level="WARNING" if payload.get("status") == "rejected" else
                    "ERROR" if payload.get("status") == "error" else "DEFAULT",
                    status_message=payload.get("message"))
        return payload


if __name__ == "__main__":
    # Prueba rápida:  python -m agents.transactional_agent "¿Qué transacciones sospechosas hubo esta semana?"
    q = " ".join(sys.argv[1:]) or "¿Qué transacciones sospechosas hubo en los últimos 7 días?"
    res = TransactionalAgent().handle(
        A2ATask(receiver=AGENT_NAME, skill="query_transactions", session_id="cli-test",
                justification="Prueba manual desde la línea de comandos", input={"query": q}))
    print(res.answer)
    print(json.dumps(res.data_used, indent=2, ensure_ascii=False, default=str))
