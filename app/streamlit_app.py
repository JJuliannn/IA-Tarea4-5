"""Chat local para el asistente multiagente del curso."""

from __future__ import annotations

import os
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import streamlit as st

from agents.orchestrator import Orchestrator
from common.tracing import flush, trace_url
from memory.store import MemoryStore


DEMO_USER = "demo-cli"
AGENT_LABELS = {
    "OrchestratorAgent": "Orquestador",
    "NotesRAGAgent": "Apuntes del curso",
    "WebSearchAgent": "Búsqueda web",
    "SummarizerAgent": "Resumidor",
    "TransactionalAgent": "Agente transaccional",
}
SOURCE_LABELS = {"notes": "Apuntes", "web": "Web", "mcp": "MCP", "memory": "Memoria"}


def _session_label(session: dict) -> str:
    title = session["title"] or "Sesión sin título"
    if len(title) > 54:
        title = f"{title[:53].rstrip()}…"
    return f"{title} · {session['session_id'][-6:]}"


def _show_sources(sources: list[dict]) -> None:
    for kind, label in SOURCE_LABELS.items():
        group = [source for source in sources if source["kind"] == kind]
        if not group:
            continue
        with st.expander(f"{label} ({len(group)})", expanded=True):
            for source in group:
                st.text(source["title"])
                reference = source.get("reference")
                metadata = source.get("metadata") or {}
                if kind == "web" and reference:
                    url = urlsplit(reference)
                    if url.scheme in {"http", "https"} and url.hostname:
                        st.link_button("Abrir fuente web", reference, width="stretch")
                elif kind == "notes":
                    start, end = metadata.get("page_start"), metadata.get("page_end")
                    page = f"p. {start}" if start == end else f"pp. {start}–{end}"
                    parts = [part for part in (source.get("author"), page if start and end else None) if part]
                    if parts:
                        st.caption(" · ".join(parts))
                elif kind == "mcp" and metadata.get("row_count") is not None:
                    st.caption(f"Filas devueltas: {metadata['row_count']}")


def _show_details(messages: list[dict], session_id: str | None) -> None:
    st.subheader("Agentes y fuentes")
    answers = {message["id"]: message for message in messages if message["role"] == "assistant"}
    if not answers:
        st.caption("Los detalles aparecen al recibir una respuesta.")
        return

    labels = {message_id: f"Respuesta {number}" for number, message_id in enumerate(answers, 1)}
    selected = st.selectbox("Respuesta", list(reversed(answers)), format_func=labels.__getitem__,
                            key=f"detail-{session_id}-{next(reversed(answers))}")
    message = answers[selected]
    metadata = message["metadata"] or {}
    agents = metadata.get("agents") or ([message["agent"]] if message["agent"] else [])
    if agents:
        st.text(" · ".join(AGENT_LABELS.get(agent, agent) for agent in agents))
    if reason := metadata.get("justification"):
        st.caption(reason)

    if sources := metadata.get("sources"):
        _show_sources(sources)
    else:
        st.caption("Sin fuentes registradas para esta respuesta.")

    trace_id = metadata.get("trace_id")
    if url := trace_url(trace_id):
        st.link_button("Abrir traza en Langfuse", url, width="stretch")
    elif trace_id:
        st.caption(f"ID de traza: {trace_id}")


def main() -> None:
    st.set_page_config(page_title="Asistente de IA", layout="centered", initial_sidebar_state="auto")
    st.title("Asistente de IA", anchor=False)
    st.caption("Apuntes del curso, búsqueda web y consultas sobre transacciones ficticias.")

    store = MemoryStore()
    try:
        sessions = {session["session_id"]: session for session in store.list_sessions(DEMO_USER, limit=None)}
        next_session = st.session_state.pop("next_session", None)
        if next_session in sessions:
            st.session_state["session_picker"] = next_session
        elif st.session_state.get("session_picker") not in sessions:
            st.session_state["session_picker"] = next(iter(sessions), None)

        with st.sidebar:
            st.subheader("Sesiones")
            if st.button("Nueva sesión", type="primary", width="stretch"):
                new_id = uuid4().hex
                store.ensure_session(new_id, DEMO_USER)
                st.session_state["next_session"] = new_id
                st.rerun()
            session_id = st.selectbox("Conversación", list(sessions),
                                      format_func=lambda session: _session_label(sessions[session]),
                                      key="session_picker", placeholder="Todavía no hay sesiones")
            messages = store.session_messages(session_id, DEMO_USER) if session_id else []

            has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            summarize = st.button("Resumir sesión", disabled=not has_key or not messages, width="stretch")
            if session_id and (summary := sessions[session_id]["summary"]):
                with st.expander("Resumen guardado"):
                    st.markdown(summary)
            st.divider()
            _show_details(messages, session_id)

        if not messages:
            st.info("Escribí una pregunta para empezar. Por ejemplo, ¿qué es el descenso del gradiente?")
        for message in messages:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.text(message["content"])
                else:
                    st.markdown(message["content"])

        if not has_key:
            st.warning("Configurá GEMINI_API_KEY en el archivo .env para enviar preguntas.")
        question = st.chat_input("Consultá los apuntes, la web o tu historial", disabled=not has_key)
        if isinstance(question, str):
            question = question.strip()
        if summarize or question:
            active_session = session_id or uuid4().hex
            action = "Resumí esta sesión." if summarize else question
            with st.chat_message("user"):
                st.text(action)
            with st.spinner("Generando el resumen…" if summarize else "Consultando al asistente…"):
                assistant = Orchestrator(store)
                if summarize:
                    assistant.summarize_session(user_id=DEMO_USER, session_id=active_session)
                else:
                    assistant.answer(question, user_id=DEMO_USER, session_id=active_session)
                flush()
            st.session_state["next_session"] = active_session
            st.rerun()
    except psycopg.Error:
        st.error("No pude acceder a Postgres. Revisá que el servicio db esté activo y que la conexión en .env sea correcta.")
    except ValueError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
