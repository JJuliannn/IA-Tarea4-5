"""Pruebas de las reglas de seguridad del MCP (no requieren BD ni API key)."""
import pytest

from mcp_server import security as sec
from mcp_server.security import RuleViolation, Rules

R = Rules()


def test_justification_required():
    with pytest.raises(RuleViolation) as e:
        sec.check_justification("", R)
    assert e.value.rule == "JUSTIFICATION_REQUIRED"
    with pytest.raises(RuleViolation):
        sec.check_justification("prueba", R)
    sec.check_justification("El usuario pide revisar alertas de fraude de esta semana", R)


@pytest.mark.parametrize("text", ["dame la cédula del cliente", "necesito el correo y teléfono",
                                  "muestra el número de cuenta completo", "Nombre completo del titular"])
def test_sensitive_requests_rejected(text):
    with pytest.raises(RuleViolation) as e:
        sec.check_sensitive_request([text], None, R)
    assert e.value.rule == "SENSITIVE_REQUEST_REJECT"


def test_sensitive_fields_rejected():
    with pytest.raises(RuleViolation):
        sec.check_sensitive_request(["revisión normal"], ["amount", "national_id"], R)


def test_date_range_rules():
    with pytest.raises(RuleViolation):
        sec.check_date_range(None, "2026-11-01", R)
    with pytest.raises(RuleViolation):
        sec.check_date_range("2026-01-01", "2026-11-01", R)   # > 90 días
    with pytest.raises(RuleViolation):
        sec.check_date_range("2026-11-10", "2026-11-01", R)   # invertido
    assert sec.check_date_range("2026-10-01", "2026-11-01", R)


def test_no_unfiltered_queries():
    with pytest.raises(RuleViolation) as e:
        sec.check_has_selective_filter({"customer_id": None, "flagged_only": False}, R)
    assert e.value.rule == "NO_UNFILTERED_QUERIES"
    sec.check_has_selective_filter({"min_amount": 1000}, R)


def test_limit_clamped():
    assert sec.clamp_limit(10_000, R) == 50
    assert sec.clamp_limit(0, R) >= 1


def test_masking_and_scrub():
    assert sec.mask_account("CR001234567890123456") == "****3456"
    row = sec.scrub_row({"account_number": "CR001234567890123456", "full_name": "Ana Mora Solano",
                         "national_id": "9-1234-5678", "email": "x@y", "phone": "1", "amount": 5}, R)
    assert row == {"account_last4": "****3456", "customer_initials": "A. M. S.", "amount": 5}
