"""MCP Server "fintrack-mcp": herramientas CONTROLADAS sobre la BD transaccional ficticia.

- NO existe execute_sql(query): cada herramienta tiene SQL fijo y parametrizado.
- Se conecta con el rol de mínimo privilegio `mcp_reader` (sólo SELECT + INSERT en casos/auditoría).
- Toda llamada pasa por `_guarded`, que aplica las reglas de security.py y escribe en mcp_audit_log.

Ejecutar:   python -m mcp_server.server            (transporte stdio, lo lanza el Agente Transaccional)
            python -m mcp_server.server --http     (streamable-http en :8765, útil para depurar)
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from typing import Any, Callable

import psycopg
from psycopg.rows import dict_row
from mcp.server.mcpserver import MCPServer

from common.config import dsn
from mcp_server import security as sec
from mcp_server.security import RuleViolation, Rules

mcp = MCPServer(
    name="fintrack-mcp",
    instructions=(
        "Servidor MCP de datos transaccionales FICTICIOS. Todas las herramientas exigen `justification`. "
        "Los números de cuenta salen enmascarados (****1234) y nunca se devuelven datos personales. "
        "Las búsquedas requieren rango de fechas y al menos un filtro selectivo."
    ),
)

_RULES: Rules | None = None


def _conn() -> psycopg.Connection:
    return psycopg.connect(dsn("mcp"), row_factory=dict_row, autocommit=True)


def rules() -> Rules:
    """Carga las reglas desde tool_usage_rules (una vez); si falla usa los defaults."""
    global _RULES
    if _RULES is None:
        r = Rules()
        try:
            with _conn() as c:
                rows = c.execute("SELECT rule_code, param_value, enabled FROM tool_usage_rules").fetchall()
            r.enabled = {x["rule_code"] for x in rows if x["enabled"]}
            r.params.update({x["rule_code"]: x["param_value"] for x in rows if x["param_value"]})
        except Exception as exc:  # pragma: no cover
            print(f"[fintrack-mcp] No se pudieron cargar reglas de la BD, uso defaults: {exc}", file=sys.stderr)
        _RULES = r
    return _RULES


def _audit(tool, agent_name, session_id, trace_id, justification, params, decision, rules_applied, rows, msg, ms):
    try:
        with _conn() as c:
            c.execute(
                "INSERT INTO mcp_audit_log (tool_name, agent_name, session_id, trace_id, justification, params,"
                " decision, rules_applied, rows_returned, message, latency_ms)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (tool, agent_name or "unknown", session_id, trace_id, justification,
                 json.dumps(params, default=str), decision, rules_applied, rows, msg, ms))
    except Exception as exc:  # la auditoría nunca debe tumbar la respuesta
        print(f"[fintrack-mcp] audit error: {exc}", file=sys.stderr)


def _guarded(tool: str, *, justification: str | None, agent_name: str | None, session_id: str | None,
             trace_id: str | None, params: dict, extra_texts: list[str | None] | None = None,
             requested_fields: list[str] | None = None,
             body: Callable[[psycopg.Connection, list[str]], tuple[Any, dict]]) -> dict:
    """Aplica reglas comunes, ejecuta `body`, enmascara y audita. Devuelve un dict uniforme."""
    t0 = time.perf_counter()
    r = rules()
    applied = ["AUDIT_ALL_CALLS", "JUSTIFICATION_REQUIRED", "SENSITIVE_REQUEST_REJECT"]
    decision, data, data_used, msg = "ALLOWED", None, {}, "ok"
    try:
        sec.check_justification(justification, r)
        sec.check_sensitive_request([justification, *(extra_texts or [])], requested_fields, r)
        with _conn() as c:
            data, data_used = body(c, applied)
        applied += ["NO_PII", "MASK_ACCOUNT_NUMBERS", "EXPLAIN_DATA_USED"]
        if isinstance(data, list):
            data = [sec.scrub_row(x, r) for x in data]
        elif isinstance(data, dict):
            data = sec.scrub_row(data, r)
    except RuleViolation as v:
        decision, msg = "REJECTED", v.message
        applied.append(v.rule)
    except Exception as exc:
        decision, msg = "ERROR", f"{type(exc).__name__}: {exc}"
    rows = len(data) if isinstance(data, list) else int(data is not None)
    ms = int((time.perf_counter() - t0) * 1000)
    applied = list(dict.fromkeys(applied))
    _audit(tool, agent_name, session_id, trace_id, justification, params, decision, applied, rows, msg, ms)
    return {
        "status": {"ALLOWED": "ok", "REJECTED": "rejected", "ERROR": "error"}[decision],
        "tool": tool,
        "message": msg,
        "row_count": rows,
        "data": data,
        "data_used": data_used,          # regla EXPLAIN_DATA_USED: qué tablas/filtros se usaron
        "rules_applied": applied,
        "latency_ms": ms,
    }


_TX_COLS = ("t.transaction_id, a.account_number, a.customer_id, t.ts, t.amount, t.currency, t.tx_type, t.channel,"
            " t.merchant, t.category, t.country, t.city, t.status, t.is_flagged, t.flag_reasons, t.risk_score")

# ----------------------------------------------------------------------------- herramientas


@mcp.tool()
def get_transaction_by_id(transaction_id: str, justification: str, agent_name: str = "unknown",
                          session_id: str | None = None, trace_id: str | None = None,
                          requested_fields: list[str] | None = None) -> dict:
    """Obtiene UNA transacción por su id (ej. TX-0000001234). Cuenta enmascarada, sin datos personales.

    justification: por qué se necesita esta transacción (obligatorio, >= 20 caracteres).
    requested_fields: opcional; si incluye campos sensibles la llamada se rechaza.
    """
    def body(c, applied):
        row = c.execute(f"SELECT {_TX_COLS} FROM transactions t JOIN accounts a USING (account_id)"
                        " WHERE t.transaction_id = %s", (transaction_id.strip().upper(),)).fetchone()
        cases = c.execute("SELECT case_id, severity, status, created_at FROM fraud_cases WHERE transaction_id=%s",
                          (transaction_id.strip().upper(),)).fetchall()
        if row:
            row["fraud_cases"] = [sec.scrub_row(x, rules()) for x in cases]
        return row, {"tables": ["transactions", "accounts", "fraud_cases"],
                     "filters": {"transaction_id": transaction_id}}

    return _guarded("get_transaction_by_id", justification=justification, agent_name=agent_name,
                    session_id=session_id, trace_id=trace_id, params={"transaction_id": transaction_id},
                    requested_fields=requested_fields, body=body)


@mcp.tool()
def search_transactions(justification: str, date_from: str, date_to: str, customer_id: str | None = None,
                        account_last4: str | None = None, min_amount: float | None = None,
                        max_amount: float | None = None, country: str | None = None, status: str | None = None,
                        flagged_only: bool = False, limit: int = 20, agent_name: str = "unknown",
                        session_id: str | None = None, trace_id: str | None = None) -> dict:
    """Busca transacciones con filtros. Reglas: date_from y date_to obligatorios (YYYY-MM-DD, máx 90 días),
    al menos un filtro selectivo (customer_id, account_last4, min_amount/max_amount, country, status
    APPROVED|FAILED|REVERSED, o flagged_only=true) y máximo 50 filas. Devuelve también agregados.
    """
    filters = {"customer_id": customer_id, "account_last4": account_last4, "min_amount": min_amount,
               "max_amount": max_amount, "country": country, "status": status, "flagged_only": flagged_only}

    def body(c, applied):
        r = rules()
        d1, d2 = sec.check_date_range(date_from, date_to, r)
        applied.append("DATE_RANGE_REQUIRED")
        sec.check_has_selective_filter(filters, r)
        applied.append("NO_UNFILTERED_QUERIES")
        lim = sec.clamp_limit(limit, r)
        applied.append("MAX_ROWS")
        where, args = ["t.ts >= %s", "t.ts < %s"], [d1, d2 + timedelta(days=1)]
        if customer_id:
            where.append("a.customer_id = %s"); args.append(customer_id.strip().upper())
        if account_last4:
            digits = "".join(ch for ch in account_last4 if ch.isdigit())[-4:]
            if len(digits) != 4:
                raise RuleViolation("MASK_ACCOUNT_NUMBERS", "account_last4 debe ser exactamente 4 dígitos.")
            where.append("right(a.account_number, 4) = %s"); args.append(digits)
        if min_amount is not None:
            where.append("t.amount >= %s"); args.append(min_amount)
        if max_amount is not None:
            where.append("t.amount <= %s"); args.append(max_amount)
        if country:
            where.append("t.country = %s"); args.append(country.strip().upper()[:2])
        if status:
            where.append("t.status = %s"); args.append(status.strip().upper())
        if flagged_only:
            where.append("t.is_flagged")
        w = " AND ".join(where)
        agg = c.execute(f"SELECT count(*) AS total_matches, coalesce(sum(t.amount),0) AS total_amount,"
                        f" count(*) FILTER (WHERE t.is_flagged) AS flagged FROM transactions t"
                        f" JOIN accounts a USING (account_id) WHERE {w}", args).fetchone()
        rows = c.execute(f"SELECT {_TX_COLS} FROM transactions t JOIN accounts a USING (account_id)"
                         f" WHERE {w} ORDER BY t.ts DESC LIMIT %s", [*args, lim]).fetchall()
        return rows, {"tables": ["transactions", "accounts"],
                      "filters": {"date_from": str(d1), "date_to": str(d2),
                                  **{k: v for k, v in filters.items() if v not in (None, "", False)}},
                      "aggregates": {k: v if isinstance(v, int) else float(v) for k, v in agg.items()},
                      "truncated": agg["total_matches"] > lim, "limit": lim}

    return _guarded("search_transactions", justification=justification, agent_name=agent_name,
                    session_id=session_id, trace_id=trace_id,
                    params={"date_from": date_from, "date_to": date_to, **filters, "limit": limit}, body=body)


@mcp.tool()
def get_customer_risk_summary(customer_id: str, justification: str, days: int = 90, agent_name: str = "unknown",
                              session_id: str | None = None, trace_id: str | None = None) -> dict:
    """Resumen de riesgo ANONIMIZADO de un cliente (ej. CUST-000012): nivel de riesgo, iniciales, cuentas
    enmascaradas, conteos/montos de los últimos `days` días (máx 90), motivos de alerta y casos de fraude."""
    def body(c, applied):
        r = rules()
        d = max(1, min(int(days), r.num("DATE_RANGE_REQUIRED")))
        applied.append("DATE_RANGE_REQUIRED")
        cid = customer_id.strip().upper()
        cust = c.execute("SELECT customer_id, full_name, segment, risk_level, country FROM customers"
                         " WHERE customer_id=%s", (cid,)).fetchone()
        if not cust:
            return None, {"tables": ["customers"], "filters": {"customer_id": cid}}
        since = date.today() - timedelta(days=d)
        stats = c.execute(
            "SELECT count(*) AS tx_count, coalesce(sum(t.amount),0) AS total_amount,"
            " coalesce(avg(t.amount),0)::numeric(14,2) AS avg_amount, coalesce(max(t.amount),0) AS max_amount,"
            " count(*) FILTER (WHERE t.is_flagged) AS flagged_count,"
            " count(*) FILTER (WHERE t.status='FAILED') AS failed_count,"
            " count(DISTINCT t.country) AS countries"
            " FROM transactions t JOIN accounts a USING(account_id) WHERE a.customer_id=%s AND t.ts >= %s",
            (cid, since)).fetchone()
        reasons = c.execute(
            "SELECT reason, count(*) AS n FROM transactions t JOIN accounts a USING(account_id),"
            " unnest(t.flag_reasons) AS reason WHERE a.customer_id=%s AND t.ts >= %s GROUP BY reason"
            " ORDER BY n DESC", (cid, since)).fetchall()
        accts = c.execute("SELECT account_number, account_type, currency, status FROM accounts"
                          " WHERE customer_id=%s", (cid,)).fetchall()
        cases = c.execute("SELECT f.case_id, f.transaction_id, f.severity, f.status FROM fraud_cases f"
                          " JOIN transactions t USING(transaction_id) JOIN accounts a USING(account_id)"
                          " WHERE a.customer_id=%s", (cid,)).fetchall()
        out = dict(cust)
        out.update({k: v if isinstance(v, int) else float(v) for k, v in stats.items()})
        out["window_days"] = d
        out["flag_reasons"] = {x["reason"]: x["n"] for x in reasons}
        out["accounts"] = [sec.scrub_row(a, r) for a in accts]
        out["fraud_cases"] = [dict(x) for x in cases]
        return out, {"tables": ["customers", "accounts", "transactions", "fraud_cases"],
                     "filters": {"customer_id": cid, "since": str(since)},
                     "anonymization": "nombre reducido a iniciales; cédula/correo/teléfono omitidos"}

    return _guarded("get_customer_risk_summary", justification=justification, agent_name=agent_name,
                    session_id=session_id, trace_id=trace_id, params={"customer_id": customer_id, "days": days},
                    body=body)


@mcp.tool()
def get_recent_flagged_transactions(justification: str, days: int = 7, min_risk_score: int = 0, limit: int = 20,
                                    agent_name: str = "unknown", session_id: str | None = None,
                                    trace_id: str | None = None) -> dict:
    """Transacciones marcadas como sospechosas en los últimos `days` días (máx 30), ordenadas por
    risk_score. Incluye conteo por motivo (HIGH_AMOUNT, VELOCITY_BURST, NIGHT_ACTIVITY,
    MULTI_COUNTRY_SAME_DAY, FAILED_THEN_APPROVED, RISK_PROFILE_MISMATCH)."""
    def body(c, applied):
        r = rules()
        max_days = r.num("FLAGGED_WINDOW_MAX")
        if int(days) > max_days or int(days) < 1:
            raise RuleViolation("FLAGGED_WINDOW_MAX", f"days debe estar entre 1 y {max_days}.")
        applied.append("FLAGGED_WINDOW_MAX")
        lim = sec.clamp_limit(limit, r)
        applied.append("MAX_ROWS")
        since = date.today() - timedelta(days=int(days))
        rows = c.execute(f"SELECT {_TX_COLS} FROM transactions t JOIN accounts a USING (account_id)"
                         " WHERE t.is_flagged AND t.ts >= %s AND t.risk_score >= %s"
                         " ORDER BY t.risk_score DESC, t.ts DESC LIMIT %s", (since, min_risk_score, lim)).fetchall()
        by_reason = c.execute("SELECT reason, count(*) AS n FROM transactions t, unnest(t.flag_reasons) reason"
                              " WHERE t.is_flagged AND t.ts >= %s GROUP BY reason ORDER BY n DESC",
                              (since,)).fetchall()
        return rows, {"tables": ["transactions", "accounts"],
                      "filters": {"since": str(since), "min_risk_score": min_risk_score, "is_flagged": True},
                      "count_by_reason": {x["reason"]: x["n"] for x in by_reason}, "limit": lim}

    return _guarded("get_recent_flagged_transactions", justification=justification, agent_name=agent_name,
                    session_id=session_id, trace_id=trace_id,
                    params={"days": days, "min_risk_score": min_risk_score, "limit": limit}, body=body)


@mcp.tool()
def create_fraud_case(transaction_id: str, reason: str, severity: str, justification: str,
                      agent_name: str = "unknown", session_id: str | None = None,
                      trace_id: str | None = None) -> dict:
    """Crea un caso de revisión de fraude (severity: LOW|MEDIUM|HIGH|CRITICAL). Sólo INSERTA:
    nunca modifica la transacción. Rechaza duplicados si ya hay un caso abierto para esa transacción."""
    def body(c, applied):
        applied += ["NO_TX_MODIFICATION", "FRAUD_CASE_INSERT_ONLY"]
        sev = severity.strip().upper()
        if sev not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
            raise RuleViolation("FRAUD_CASE_INSERT_ONLY", "severity debe ser LOW, MEDIUM, HIGH o CRITICAL.")
        if len((reason or "").strip()) < 10:
            raise RuleViolation("FRAUD_CASE_INSERT_ONLY", "reason debe describir el motivo (>= 10 caracteres).")
        tid = transaction_id.strip().upper()
        if not c.execute("SELECT 1 FROM transactions WHERE transaction_id=%s", (tid,)).fetchone():
            raise RuleViolation("FRAUD_CASE_INSERT_ONLY", f"La transacción {tid} no existe.")
        dup = c.execute("SELECT case_id FROM fraud_cases WHERE transaction_id=%s AND status IN ('OPEN','IN_REVIEW')",
                        (tid,)).fetchone()
        if dup:
            raise RuleViolation("FRAUD_CASE_INSERT_ONLY",
                                f"Ya existe el caso abierto {dup['case_id']} para {tid}; no se duplica.")
        row = c.execute("INSERT INTO fraud_cases (transaction_id, reason, severity, created_by, justification)"
                        " VALUES (%s,%s,%s,%s,%s) RETURNING case_id, transaction_id, severity, status, created_at",
                        (tid, reason.strip(), sev, agent_name or "unknown", justification)).fetchone()
        return row, {"tables": ["fraud_cases (INSERT)", "transactions (lectura)"], "filters": {"transaction_id": tid}}

    return _guarded("create_fraud_case", justification=justification, agent_name=agent_name, session_id=session_id,
                    trace_id=trace_id, extra_texts=[reason],
                    params={"transaction_id": transaction_id, "reason": reason, "severity": severity}, body=body)


@mcp.tool()
def list_fraud_cases(justification: str, status: str | None = None, days: int = 30, limit: int = 20,
                     agent_name: str = "unknown", session_id: str | None = None, trace_id: str | None = None) -> dict:
    """Lista casos de fraude creados en los últimos `days` días (máx 90), opcionalmente por estado
    (OPEN|IN_REVIEW|CLOSED_FRAUD|CLOSED_OK)."""
    def body(c, applied):
        r = rules()
        d = max(1, min(int(days), r.num("DATE_RANGE_REQUIRED")))
        lim = sec.clamp_limit(limit, r)
        applied += ["DATE_RANGE_REQUIRED", "MAX_ROWS"]
        q = ("SELECT f.case_id, f.transaction_id, f.reason, f.severity, f.status, f.created_by, f.created_at,"
             " t.amount, t.risk_score FROM fraud_cases f JOIN transactions t USING(transaction_id)"
             " WHERE f.created_at >= now() - make_interval(days => %s)")
        args: list = [d]
        if status:
            q += " AND f.status = %s"; args.append(status.strip().upper())
        rows = c.execute(q + " ORDER BY f.created_at DESC LIMIT %s", [*args, lim]).fetchall()
        return rows, {"tables": ["fraud_cases", "transactions"], "filters": {"days": d, "status": status}}

    return _guarded("list_fraud_cases", justification=justification, agent_name=agent_name, session_id=session_id,
                    trace_id=trace_id, params={"status": status, "days": days, "limit": limit}, body=body)


@mcp.tool()
def get_tool_usage_rules(justification: str, agent_name: str = "unknown", session_id: str | None = None,
                         trace_id: str | None = None) -> dict:
    """Devuelve las reglas de uso seguro vigentes del MCP Server (tabla tool_usage_rules)."""
    def body(c, applied):
        rows = c.execute("SELECT rule_code, applies_to, description, param_value, enabled FROM tool_usage_rules"
                         " ORDER BY rule_code").fetchall()
        return rows, {"tables": ["tool_usage_rules"], "filters": {}}

    return _guarded("get_tool_usage_rules", justification=justification, agent_name=agent_name,
                    session_id=session_id, trace_id=trace_id, params={}, body=body)


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run("streamable-http", port=8765)
    else:
        mcp.run("stdio")
