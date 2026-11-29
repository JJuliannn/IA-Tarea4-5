"""Wrapper único para llamar a Claude. Todos los agentes lo usan => cada llamada al modelo
queda como "generation" en Langfuse con modelo, tokens (costo aproximado) y latencia.

    from common.llm import chat
    resp = chat(model=MODELS.medium, system="...", messages=[...], tools=[...])
    text = text_of(resp)
"""
from __future__ import annotations

from typing import Any

import anthropic

from common.tracing import observe, update_generation, update_span

_client: anthropic.Anthropic | None = None

# Modelos que aceptan fallback del lado del servidor si el clasificador de seguridad rechaza la solicitud.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@observe(name="llm.chat", as_type="generation")
def chat(*, model: str, messages: list[dict], system: str | None = None, tools: list[dict] | None = None,
         max_tokens: int = 16000, effort: str | None = None, agent: str | None = None) -> Any:
    """Una llamada a la Messages API. `effort`: low|medium|high (controla profundidad de razonamiento)."""
    kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if model in _FALLBACK_MODELS:
        resp = client().beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                             **kwargs)
    else:
        resp = client().beta.messages.create(**kwargs)
    update_generation(model=resp.model, input_tokens=resp.usage.input_tokens,
                      output_tokens=resp.usage.output_tokens,
                      input={"system": system, "messages": messages},
                      output=[b.model_dump() for b in resp.content if b.type in ("text", "tool_use")],
                      metadata={"agent": agent, "stop_reason": resp.stop_reason})
    if resp.stop_reason == "refusal":
        update_span(level="WARNING", status_message="refusal")
    return resp


def text_of(resp: Any) -> str:
    return "\n".join(b.text for b in resp.content if b.type == "text").strip()


def usage_of(resp: Any) -> dict:
    return {"model": resp.model, "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
