"""Memoria conversacional.

- Memoria TEMPORAL de sesión: últimos N turnos de la sesión actual (session_window) -> se pasan
  al Orquestador en cada pregunta para mantener coherencia ("¿y la segunda?", "explícalo mejor").
- Memoria HISTÓRICA persistente (Postgres): todos los mensajes de todas las sesiones, resúmenes de
  sesión (los genera el Agente Resumidor) y la bitácora del MCP. Permite responder:
    * "¿Qué pregunté anteriormente sobre descenso del gradiente?"  -> search_history
    * "Resume las preguntas realizadas en esta sesión."             -> session_questions (+ Resumidor)
    * "Compara esta pregunta con una pregunta anterior."           -> search_history / session_questions
    * "¿Ya habíamos consultado transacciones sospechosas hoy?"      -> mcp_activity
- Además registra cada llamada entre agentes (log_agent_call) en agent_call_log.

Usa el rol `app_user`, que NO puede leer transacciones (sólo memoria y la bitácora del MCP).
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from typing import Any

import psycopg
from psycopg.rows import dict_row

from common.config import dsn
from common.tracing import observe, update_span


def _jsonable(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        out.append({k: (v.isoformat() if isinstance(v, (datetime, date)) else v) for k, v in r.items()})
    return out


class MemoryStore:
    def __init__(self, conninfo: str | None = None):
        self._dsn = conninfo or dsn("app")

    def _conn(self):
        return psycopg.connect(self._dsn, row_factory=dict_row, autocommit=True)

    # ------------------------------------------------------------------ sesiones / mensajes
    def ensure_session(self, session_id: str, user_id: str, title: str | None = None) -> None:
        with self._conn() as c:
            result = c.execute("INSERT INTO chat_sessions (session_id, user_id, title) VALUES (%s,%s,%s)"
                               " ON CONFLICT (session_id) DO UPDATE SET last_activity = now()"
                               " WHERE chat_sessions.user_id = EXCLUDED.user_id",
                               (session_id, user_id, title))
            if result.rowcount == 0:
                raise ValueError("La sesión pertenece a otro usuario.")

    def add_message(self, session_id: str, role: str, content: str, agent: str | None = None,
                    topics: list[str] | None = None, metadata: dict | None = None) -> int:
        with self._conn() as c:
            row = c.execute(
                "INSERT INTO chat_messages (session_id, role, content, agent, topics, metadata)"
                " VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
                (session_id, role, content, agent, topics or [], json.dumps(metadata or {}, default=str))).fetchone()
            c.execute("UPDATE chat_sessions SET last_activity = now(),"
                      " title = coalesce(title, left(%s, 80)) WHERE session_id = %s",
                      (content if role == "user" else None, session_id))
        return row["id"]

    def add_turn(self, session_id: str, question: str, answer: str, agent: str,
                 *, metadata: dict | None = None) -> None:
        """Guarda las dos partes del turno en una sola transacción."""
        with self._conn() as c, c.transaction():
            c.execute("UPDATE chat_sessions SET last_activity = now(),"
                      " title = coalesce(title, left(%s, 80)) WHERE session_id = %s",
                      (question, session_id))
            c.execute("INSERT INTO chat_messages (session_id, role, content, agent, metadata)"
                      " VALUES (%s, 'user', %s, NULL, DEFAULT), (%s, 'assistant', %s, %s, %s)",
                      (session_id, question, session_id, answer, agent, json.dumps(metadata or {}, ensure_ascii=False)))

    def session_messages(self, session_id: str, user_id: str) -> list[dict]:
        """Lee los mensajes de una sesión del usuario para mostrar la conversación."""
        with self._conn() as c:
            return c.execute(
                "SELECT m.id, m.role, m.content, m.agent, m.metadata FROM chat_messages m"
                " JOIN chat_sessions s USING (session_id) WHERE m.session_id = %s AND s.user_id = %s"
                " AND m.role IN ('user', 'assistant') ORDER BY m.id",
                (session_id, user_id),
            ).fetchall()

    def session_window(self, session_id: str, max_turns: int = 10) -> list[dict]:
        """Memoria temporal: últimos `max_turns` pares usuario/asistente, en formato Messages API."""
        with self._conn() as c:
            rows = c.execute("SELECT role, content FROM chat_messages WHERE session_id=%s AND role IN"
                             " ('user','assistant') ORDER BY id DESC LIMIT %s",
                             (session_id, max_turns * 2)).fetchall()
        rows.reverse()
        while rows and rows[0]["role"] != "user":   # la Messages API exige iniciar con 'user'
            rows.pop(0)
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    # ------------------------------------------------------------------ memoria histórica
    @observe(name="memory.search_history", as_type="retriever")
    def search_history(self, user_id: str, query: str, date_from: str | None = None, date_to: str | None = None,
                       exclude_session: str | None = None, role: str | None = "user", limit: int = 10) -> list[dict]:
        """Búsqueda de texto completo (español, sin tildes) sobre mensajes previos del usuario."""
        where = ["s.user_id = %s"]
        args: list[Any] = [user_id]
        if role:
            where.append("m.role = %s"); args.append(role)
        if exclude_session:
            where.append("m.session_id <> %s"); args.append(exclude_session)
        if date_from:
            where.append("m.created_at >= %s"); args.append(date_from)
        if date_to:
            where.append("m.created_at < %s::date + 1"); args.append(date_to)
        w = " AND ".join(where)
        sql = ("SELECT m.id, m.session_id, m.role, m.content, m.agent, m.created_at,"
               " ts_rank(m.search_tsv, q) AS score"
               " FROM chat_messages m JOIN chat_sessions s USING (session_id),"
               " websearch_to_tsquery('spanish', unaccent(lower(%s))) q"
               f" WHERE {w} AND m.search_tsv @@ q ORDER BY score DESC, m.created_at DESC LIMIT %s")
        with self._conn() as c:
            rows = c.execute(sql, [query, *args, limit]).fetchall()
            if not rows:  # respaldo: coincidencia parcial por palabras clave
                words = [x for x in query.split() if len(x) > 3][:5] or [query]
                like = " OR ".join(["unaccent(lower(m.content)) LIKE unaccent(lower(%s))"] * len(words))
                rows = c.execute(
                    "SELECT m.id, m.session_id, m.role, m.content, m.agent, m.created_at, 0.0 AS score"
                    f" FROM chat_messages m JOIN chat_sessions s USING (session_id) WHERE {w} AND ({like})"
                    " ORDER BY m.created_at DESC LIMIT %s", [*args, *[f"%{x}%" for x in words], limit]).fetchall()
            # adjunta la respuesta que se dio a cada pregunta encontrada
            for r in rows:
                if r["role"] == "user":
                    ans = c.execute("SELECT content, agent FROM chat_messages WHERE session_id=%s AND id>%s"
                                    " AND role='assistant' ORDER BY id LIMIT 1", (r["session_id"], r["id"])).fetchone()
                    r["answer"] = (ans or {}).get("content", "")[:600]
                    r["answered_by"] = (ans or {}).get("agent")
        result = _jsonable(rows)
        update_span(output={"hits": len(result)})
        return result

    def session_questions(self, session_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, content, created_at FROM chat_messages WHERE session_id=%s AND role='user'"
                             " ORDER BY id", (session_id,)).fetchall()
        return _jsonable(rows)

    def list_sessions(self, user_id: str, limit: int | None = 10) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT s.session_id, s.title, s.started_at, s.last_activity, s.summary,"
                " (SELECT count(*) FROM chat_messages m WHERE m.session_id=s.session_id AND m.role='user') AS questions"
                " FROM chat_sessions s WHERE s.user_id=%s ORDER BY s.last_activity DESC LIMIT %s",
                (user_id, limit)).fetchall()
        return _jsonable(rows)

    def save_session_summary(self, session_id: str, summary: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE chat_sessions SET summary=%s, summary_at=now() WHERE session_id=%s",
                      (summary, session_id))

    def get_session_summary(self, session_id: str) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT summary FROM chat_sessions WHERE session_id=%s", (session_id,)).fetchone()
        return row["summary"] if row else None

    def mcp_activity(self, user_id: str | None = None, session_id: str | None = None, since: str | None = None,
                     tool_name: str | None = None, limit: int = 20) -> list[dict]:
        """Consultas previas al MCP (p.ej. '¿ya consultamos transacciones sospechosas hoy?')."""
        since = since or date.today().isoformat()
        where, args = ["a.ts >= %s"], [since]
        if session_id:
            where.append("a.session_id = %s"); args.append(session_id)
        elif user_id:
            where.append("s.user_id = %s"); args.append(user_id)
        if tool_name:
            where.append("a.tool_name = %s"); args.append(tool_name)
        with self._conn() as c:
            rows = c.execute(
                "SELECT a.ts, a.tool_name, a.agent_name, a.decision, a.rows_returned, a.justification, a.params,"
                " a.session_id FROM mcp_audit_log a LEFT JOIN chat_sessions s USING (session_id)"
                f" WHERE {' AND '.join(where)} ORDER BY a.ts DESC LIMIT %s", [*args, limit]).fetchall()
        return _jsonable(rows)

    # ------------------------------------------------------------------ registro de llamadas A2A
    def log_agent_call(self, task, result) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO agent_call_log (task_id, session_id, trace_id, sender, receiver, skill, justification,"
                " input, output, status, latency_ms, error) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (task.task_id, task.session_id, task.trace_id, task.sender, task.receiver, task.skill,
                 task.justification, json.dumps(task.input, default=str, ensure_ascii=False),
                 json.dumps(result.model_dump(exclude={"task_id"}), default=str, ensure_ascii=False),
                 result.status, result.latency_ms, result.error))


# ====================================================================== Memory Tool
MEMORY_TOOL_SCHEMA = {
    "name": "memory_tool",
    "description": (
        "Consulta la memoria histórica persistente del usuario. Acciones: "
        "'search_history' (preguntas/respuestas anteriores sobre un tema; requiere query), "
        "'session_questions' (preguntas hechas en la sesión actual, para resumir o comparar), "
        "'list_sessions' (sesiones pasadas con su resumen), "
        "'mcp_activity' (consultas previas al MCP transaccional, p.ej. si ya se consultaron transacciones "
        "sospechosas hoy; since en YYYY-MM-DD, por defecto hoy). "
        "La memoria temporal de la sesión ya viene incluida en la conversación; no hace falta pedirla."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string",
                       "enum": ["search_history", "session_questions", "list_sessions", "mcp_activity"]},
            "query": {"type": "string", "description": "Tema a buscar (search_history)."},
            "date_from": {"type": "string", "description": "YYYY-MM-DD opcional"},
            "date_to": {"type": "string", "description": "YYYY-MM-DD opcional"},
            "since": {"type": "string", "description": "YYYY-MM-DD para mcp_activity"},
            "scope": {"type": "string", "enum": ["session", "user"],
                      "description": "mcp_activity: sólo esta sesión o todo el historial del usuario"},
        },
        "required": ["action"],
        "additionalProperties": False,
    },
}


@observe(name="tool.memory_tool", as_type="tool")
def memory_tool(store: MemoryStore, *, user_id: str, session_id: str, action: str, **params) -> dict:
    """Ejecuta la Memory Tool. La llama el Orquestador cuando el LLM pide `memory_tool`."""
    update_span(input={"action": action, **params})
    if action == "search_history":
        data = store.search_history(user_id, params.get("query") or "", params.get("date_from"),
                                    params.get("date_to"), exclude_session=None)
    elif action == "session_questions":
        data = store.session_questions(session_id)
    elif action == "list_sessions":
        data = store.list_sessions(user_id)
    elif action == "mcp_activity":
        scope_session = session_id if params.get("scope") == "session" else None
        data = store.mcp_activity(user_id=user_id, session_id=scope_session, since=params.get("since"))
    else:
        return {"status": "error", "message": f"Acción desconocida: {action}"}
    out = {"status": "ok", "action": action, "count": len(data), "data": data}
    update_span(output={"count": len(data)})
    return out
