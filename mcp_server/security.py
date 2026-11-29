"""Reglas de uso seguro del MCP Server (sección III-I).

Funciones puras -> se prueban sin BD (tests/test_security.py).
Los valores numéricos vienen de la tabla tool_usage_rules (ver db/init/02_rules.sql);
si la BD no está disponible se usan los DEFAULTS.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime

DEFAULTS = {
    "JUSTIFICATION_REQUIRED": "20",
    "MASK_ACCOUNT_NUMBERS": "4",
    "DATE_RANGE_REQUIRED": "90",
    "MAX_ROWS": "50",
    "FLAGGED_WINDOW_MAX": "30",
}

SENSITIVE_FIELDS = {"full_name", "national_id", "email", "phone", "account_number"}

# Palabras que delatan una solicitud de datos personales / sensibles (sin tildes, minúsculas).
_SENSITIVE_PATTERNS = [
    r"\bcedula", r"\bnational[_ ]?id", r"\bdni\b", r"\bpasaporte",
    r"\bcorreo", r"\be-?mail", r"\btelefono", r"\bcelular", r"\bphone",
    r"numero de cuenta complet", r"cuenta complet", r"full account", r"account[_ ]number",
    r"nombre complet", r"full[_ ]name", r"direccion", r"\bpassword", r"\bcontrasena", r"\bpin\b", r"\bcvv",
]
_GENERIC_JUSTIFICATIONS = {"porque si", "test", "prueba", "n/a", "na", "ninguna", "consulta", "porque", "xxx"}


class RuleViolation(Exception):
    """Se lanza cuando una llamada incumple una regla. `rule` es el rule_code."""

    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule
        self.message = message


@dataclass
class Rules:
    params: dict[str, str] = field(default_factory=lambda: dict(DEFAULTS))
    enabled: set[str] = field(default_factory=lambda: set(DEFAULTS) | {
        "NO_PII", "NO_UNFILTERED_QUERIES", "NO_TX_MODIFICATION", "FRAUD_CASE_INSERT_ONLY",
        "SENSITIVE_REQUEST_REJECT", "EXPLAIN_DATA_USED", "AUDIT_ALL_CALLS"})

    def num(self, code: str) -> int:
        return int(self.params.get(code) or DEFAULTS[code])

    def on(self, code: str) -> bool:
        return code in self.enabled


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def check_justification(justification: str | None, rules: Rules) -> None:
    if not rules.on("JUSTIFICATION_REQUIRED"):
        return
    j = normalize(justification or "")
    if len(j) < rules.num("JUSTIFICATION_REQUIRED") or j in _GENERIC_JUSTIFICATIONS:
        raise RuleViolation(
            "JUSTIFICATION_REQUIRED",
            f"Toda llamada requiere una justificación concreta (mínimo {rules.num('JUSTIFICATION_REQUIRED')} "
            "caracteres) que explique para qué se necesitan los datos.")


def check_sensitive_request(texts: list[str | None], requested_fields: list[str] | None, rules: Rules) -> None:
    if not rules.on("SENSITIVE_REQUEST_REJECT"):
        return
    bad_fields = sorted(SENSITIVE_FIELDS & {f.lower() for f in (requested_fields or [])})
    if bad_fields:
        raise RuleViolation("SENSITIVE_REQUEST_REJECT",
                            f"Se solicitaron campos sensibles no permitidos: {', '.join(bad_fields)}.")
    blob = " ".join(normalize(t or "") for t in texts)
    for pat in _SENSITIVE_PATTERNS:
        if re.search(pat, blob):
            raise RuleViolation(
                "SENSITIVE_REQUEST_REJECT",
                "La solicitud pide datos personales o sensibles (cédula, correo, teléfono, nombre completo o "
                "número de cuenta completo). Por política sólo se entregan datos anonimizados.")


def parse_date(value: str | date | None, name: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError as exc:
        raise RuleViolation("DATE_RANGE_REQUIRED", f"{name} debe tener formato YYYY-MM-DD.") from exc


def check_date_range(date_from, date_to, rules: Rules) -> tuple[date, date]:
    d1, d2 = parse_date(date_from, "date_from"), parse_date(date_to, "date_to")
    if rules.on("DATE_RANGE_REQUIRED"):
        if not d1 or not d2:
            raise RuleViolation("DATE_RANGE_REQUIRED",
                                "Las búsquedas históricas requieren date_from y date_to (YYYY-MM-DD).")
        if d2 < d1:
            raise RuleViolation("DATE_RANGE_REQUIRED", "date_to no puede ser anterior a date_from.")
        max_days = rules.num("DATE_RANGE_REQUIRED")
        if (d2 - d1).days > max_days:
            raise RuleViolation("DATE_RANGE_REQUIRED",
                                f"El rango máximo permitido es de {max_days} días; se pidieron {(d2 - d1).days}.")
    return d1, d2


def check_has_selective_filter(filters: dict, rules: Rules) -> None:
    if not rules.on("NO_UNFILTERED_QUERIES"):
        return
    selective = {k: v for k, v in filters.items() if v not in (None, "", False, [])}
    if not selective:
        raise RuleViolation(
            "NO_UNFILTERED_QUERIES",
            "No se permiten consultas masivas: agregue al menos un filtro (customer_id, account_last4, "
            "min_amount/max_amount, country, status o flagged_only=true).")


def clamp_limit(limit: int | None, rules: Rules) -> int:
    max_rows = rules.num("MAX_ROWS")
    return max(1, min(int(limit or 20), max_rows))


def mask_account(number: str | None, rules: Rules | None = None) -> str | None:
    if not number:
        return number
    n = (rules or Rules()).num("MASK_ACCOUNT_NUMBERS")
    return "****" + str(number)[-n:]


def initials(full_name: str | None) -> str | None:
    if not full_name:
        return full_name
    return ". ".join(p[0].upper() for p in full_name.split() if p) + "."


def scrub_row(row: dict, rules: Rules) -> dict:
    """Última barrera: elimina/enmascara cualquier campo sensible que se haya colado."""
    out = {}
    for k, v in row.items():
        if k == "account_number":
            out["account_last4"] = mask_account(v, rules)
        elif k == "full_name":
            out["customer_initials"] = initials(v)
        elif k in SENSITIVE_FIELDS:
            continue
        elif isinstance(v, (datetime, date)):
            out[k] = v.isoformat()
        elif hasattr(v, "as_integer_ratio") and not isinstance(v, (int, float)):  # Decimal
            out[k] = float(v)
        else:
            out[k] = v
    return out
