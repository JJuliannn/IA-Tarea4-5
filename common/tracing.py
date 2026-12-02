"""Capa delgada de observabilidad (Langfuse). DUEÑO: Persona 3 (puede ampliarla).

Todo el código usa SÓLO estas funciones; si Langfuse no está instalado o no hay llaves,
se convierten en no-ops y el sistema sigue funcionando.

    from common.tracing import observe, update_span, update_generation, current_trace_id

    @observe(name="mcp.search_transactions", as_type="tool")
    def ...
"""
from __future__ import annotations

from typing import Any, Callable

from common.config import LANGFUSE_ENABLED

_ENABLED = LANGFUSE_ENABLED
_client = None

if _ENABLED:
    try:
        from langfuse import get_client as _get_client
        from langfuse import observe as _lf_observe

        _client = _get_client()
    except Exception as exc:  # pragma: no cover
        print(f"[tracing] Langfuse deshabilitado: {exc}")
        _ENABLED = False


def observe(name: str | None = None, as_type: str | None = None) -> Callable:
    """Decorador: crea un span/generation de Langfuse alrededor de la función."""
    if not _ENABLED:
        return lambda fn: fn
    kwargs: dict[str, Any] = {"name": name}
    if as_type:
        kwargs["as_type"] = as_type
    return _lf_observe(**kwargs)


def update_span(**kwargs) -> None:
    """input=, output=, metadata=, level='ERROR', status_message=..."""
    if _client:
        try:
            _client.update_current_span(**kwargs)
        except Exception:
            pass


def update_generation(model: str, input_tokens: int, output_tokens: int, **kwargs) -> None:
    """Registra modelo + uso de tokens para que Langfuse calcule costo aproximado."""
    if _client:
        try:
            _client.update_current_generation(
                model=model, usage_details={"input": input_tokens, "output": output_tokens}, **kwargs)
        except Exception:
            pass


def trace_attributes(**kwargs):
    """Context manager: user_id=, session_id=, tags=, metadata=, trace_name=.
    Úsese en el punto de entrada (Orquestador / UI) envolviendo toda la consulta:

        with trace_attributes(user_id=u, session_id=s, tags=["demo"]):
            orchestrator.answer(...)
    """
    import contextlib

    if _ENABLED:
        try:
            from langfuse import propagate_attributes

            return propagate_attributes(**kwargs)
        except Exception:
            pass
    return contextlib.nullcontext()


def current_trace_id() -> str | None:
    if _client:
        try:
            return _client.get_current_trace_id()
        except Exception:
            return None
    return None


def trace_url(trace_id: str | None) -> str | None:
    if _client and trace_id:
        try:
            return _client.get_trace_url(trace_id=trace_id)
        except Exception:
            return None
    return None


def flush() -> None:
    if _client:
        _client.flush()
