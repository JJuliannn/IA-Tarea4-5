"""Wrapper ÚNICO para llamar al LLM (Google Gemini). Todos los agentes lo usan, así:
  - cada llamada queda como "generation" en Langfuse (modelo, tokens -> costo aprox., latencia),
  - si mañana se cambia de proveedor sólo se toca este archivo.

API (independiente del proveedor):

    from common.llm import chat, run_tools, arun_tools
    from common.config import MODELS

    # 1) Texto simple (con historial opcional en formato {"role": "user"|"assistant", "content": str})
    r = chat(model=MODELS.medium, system="...", messages=[{"role": "user", "content": "Hola"}])
    r.text, r.usage

    # 2) Ciclo con herramientas (function calling). tools = [{"name", "description", "input_schema"}]
    def ejecutar(nombre: str, args: dict) -> dict: ...
    r = run_tools(model=..., system=..., messages=[...], tools=tools, executor=ejecutar)
    r.text, r.tool_calls   # tool_calls = [{"name", "args", "result"}]

    # 3) Igual que 2) pero con executor async (lo usa el Agente Transaccional para el cliente MCP)
    r = await arun_tools(...)
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import errors, types

from common.tracing import observe, update_generation, update_span

_client: genai.Client | None = None
MAX_RETRIES = 4          # el plan gratuito devuelve 429 con frecuencia


def client() -> genai.Client:
    """Lee GEMINI_API_KEY (o GOOGLE_API_KEY) del entorno."""
    global _client
    if _client is None:
        _client = genai.Client()
    return _client


@dataclass
class LLMResult:
    text: str
    model: str
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: Any = None

    @property
    def blocked(self) -> bool:
        return (self.finish_reason or "") in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}


# ----------------------------------------------------------------------------- helpers
def _to_contents(messages: list[dict]) -> list[types.Content]:
    out = []
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        out.append(types.Content(role=role, parts=[types.Part.from_text(text=str(m["content"]))]))
    return out


def _config(system: str | None, tools: list[dict] | None, max_tokens: int, thinking: str | None,
            json_schema: dict | None) -> types.GenerateContentConfig:
    kw: dict[str, Any] = {"max_output_tokens": max_tokens}
    if system:
        kw["system_instruction"] = system
    if tools:
        kw["tools"] = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t["name"], description=t.get("description", ""),
                                      parameters_json_schema=t["input_schema"]) for t in tools])]
        # el ciclo de herramientas lo controlamos nosotros (para trazar y aplicar reglas)
        kw["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    if thinking:  # "minimal" | "low" | "medium" | "high"
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=thinking.upper())
    if json_schema:
        kw["response_mime_type"] = "application/json"
        kw["response_json_schema"] = json_schema
    return types.GenerateContentConfig(**kw)


def _result(resp, model: str) -> LLMResult:
    cand = resp.candidates[0] if resp.candidates else None
    finish = cand.finish_reason.name if cand is not None and cand.finish_reason else None
    um = resp.usage_metadata
    usage = {"input_tokens": (um.prompt_token_count or 0) if um else 0,
             "output_tokens": ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0}
    parts = (cand.content.parts or []) if cand is not None and cand.content else []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    return LLMResult(text=text.strip(), model=model, finish_reason=finish, usage=usage, raw=resp)


def _jsonable(obj: Any) -> dict:
    data = json.loads(json.dumps(obj, default=str, ensure_ascii=False))
    return data if isinstance(data, dict) else {"result": data}


def _trace(model, contents, res: LLMResult, agent):
    update_generation(model=model, input_tokens=res.usage["input_tokens"], output_tokens=res.usage["output_tokens"],
                      input=[c.model_dump(exclude_none=True) for c in contents][-6:],
                      output=res.text or [fc.model_dump(exclude_none=True) for fc in (res.raw.function_calls or [])],
                      metadata={"agent": agent, "finish_reason": res.finish_reason})
    if res.blocked:
        update_span(level="WARNING", status_message=f"bloqueado: {res.finish_reason}")


def _retry_delay(exc: Exception, attempt: int) -> float | None:
    if isinstance(exc, errors.APIError) and exc.code in (429, 500, 503) and attempt < MAX_RETRIES:
        return min(60.0, 5.0 * 2 ** attempt)
    return None


# ----------------------------------------------------------------------------- llamadas
@observe(name="llm.generate", as_type="generation")
def _generate(model: str, contents: list, config, agent: str | None) -> LLMResult:
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client().models.generate_content(model=model, contents=contents, config=config)
            break
        except Exception as exc:
            delay = _retry_delay(exc, attempt)
            if delay is None:
                update_span(level="ERROR", status_message=str(exc))
                raise
            time.sleep(delay)
    res = _result(resp, model)
    _trace(model, contents, res, agent)
    return res


@observe(name="llm.generate", as_type="generation")
async def _agenerate(model: str, contents: list, config, agent: str | None) -> LLMResult:
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = await client().aio.models.generate_content(model=model, contents=contents, config=config)
            break
        except Exception as exc:
            delay = _retry_delay(exc, attempt)
            if delay is None:
                update_span(level="ERROR", status_message=str(exc))
                raise
            await asyncio.sleep(delay)
    res = _result(resp, model)
    _trace(model, contents, res, agent)
    return res


def chat(*, model: str, messages: list[dict], system: str | None = None, max_tokens: int = 8192,
         thinking: str | None = None, json_schema: dict | None = None, agent: str | None = None) -> LLMResult:
    """Una llamada sin herramientas. `json_schema` fuerza salida JSON (útil para el router o un LLM-juez)."""
    return _generate(model, _to_contents(messages), _config(system, None, max_tokens, thinking, json_schema), agent)


def _add(total: dict, usage: dict) -> None:
    for k in total:
        total[k] += usage.get(k, 0)


def run_tools(*, model: str, messages: list[dict], tools: list[dict], executor: Callable[[str, dict], dict],
              system: str | None = None, max_steps: int = 6, max_tokens: int = 8192, thinking: str | None = None,
              agent: str | None = None) -> LLMResult:
    """Ciclo de function calling con executor síncrono."""
    contents = _to_contents(messages)
    config = _config(system, tools, max_tokens, thinking, None)
    total, log = {"input_tokens": 0, "output_tokens": 0}, []
    res = None
    for _ in range(max_steps):
        res = _generate(model, contents, config, agent)
        _add(total, res.usage)
        calls = res.raw.function_calls or []
        if not calls:
            break
        contents.append(res.raw.candidates[0].content)   # conserva thought signatures
        parts = []
        for fc in calls:
            args = dict(fc.args or {})
            out = _jsonable(executor(fc.name, args))
            log.append({"name": fc.name, "args": args, "result": out})
            parts.append(types.Part.from_function_response(name=fc.name, response=out))
        contents.append(types.Content(role="user", parts=parts))
    res.usage, res.tool_calls = total, log
    return res


async def arun_tools(*, model: str, messages: list[dict], tools: list[dict],
                     executor: Callable[[str, dict], Awaitable[dict]], system: str | None = None,
                     max_steps: int = 6, max_tokens: int = 8192, thinking: str | None = None,
                     agent: str | None = None) -> LLMResult:
    """Ciclo de function calling con executor async."""
    contents = _to_contents(messages)
    config = _config(system, tools, max_tokens, thinking, None)
    total, log = {"input_tokens": 0, "output_tokens": 0}, []
    res = None
    for _ in range(max_steps):
        res = await _agenerate(model, contents, config, agent)
        _add(total, res.usage)
        calls = res.raw.function_calls or []
        if not calls:
            break
        contents.append(res.raw.candidates[0].content)
        parts = []
        for fc in calls:
            args = dict(fc.args or {})
            out = _jsonable(await executor(fc.name, args))
            log.append({"name": fc.name, "args": args, "result": out})
            parts.append(types.Part.from_function_response(name=fc.name, response=out))
        contents.append(types.Content(role="user", parts=parts))
    res.usage, res.tool_calls = total, log
    return res
