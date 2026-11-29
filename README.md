# Tarea 04-05 – Sistema Multi-Agente con RAG, A2A, MCP y Memoria

Curso de Inteligencia Artificial – TEC. Ver [PLAN_EQUIPO.md](PLAN_EQUIPO.md) para la división del trabajo.

## Estructura
```
common/        config, contratos A2A (AgentCard/A2ATask/A2AResult/AgentRegistry), wrapper LLM, tracing Langfuse
db/            init/*.sql (esquema + roles + reglas) y seed.py (datos ficticios)
mcp_server/    MCP Server "fintrack-mcp" (herramientas controladas) + security.py (reglas)
agents/        transactional_agent.py (+ rag_agent, web_search_agent, summarizer_agent, orchestrator)
memory/        MemoryStore (memoria de sesión + histórica) y memory_tool
agent_cards/   contratos A2A exportados en JSON
tests/         pruebas de reglas de seguridad
```

## Ejecución
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env               # completar ANTHROPIC_API_KEY y Langfuse
docker compose up -d db adminer      # Postgres en :5433, Adminer en http://localhost:8081
python -m db.seed                    # --reset para regenerar
pytest -q
python -m agents.transactional_agent "Dame un resumen de riesgo del cliente CUST-000012"
```

## MCP Server (fintrack-mcp)
Herramientas: `get_transaction_by_id`, `search_transactions`, `get_customer_risk_summary`,
`get_recent_flagged_transactions`, `create_fraud_case`, `list_fraud_cases`, `get_tool_usage_rules`.
No existe ejecución de SQL libre. Reglas (tabla `tool_usage_rules`): justificación obligatoria, cuentas
enmascaradas (****1234), sin datos personales, sin consultas masivas, rango de fechas ≤ 90 días, ≤ 50 filas,
ventana de alertas ≤ 30 días, transacciones inmutables (también por trigger), casos de fraude sólo INSERT y
sin duplicados, rechazo de solicitudes sensibles, `data_used` en cada respuesta y auditoría de toda llamada
en `mcp_audit_log`. El servidor usa el rol `mcp_reader` (mínimo privilegio); la app usa `app_user`, que no
puede leer transacciones.

Depuración manual: `python -m mcp_server.server --http` (streamable-http en :8765).

## Evidencia en la BD (para la demo)
```sql
SELECT ts, tool_name, agent_name, decision, rules_applied, rows_returned, message FROM mcp_audit_log ORDER BY ts DESC;
SELECT ts, sender, receiver, skill, status, latency_ms FROM agent_call_log ORDER BY ts DESC;
SELECT * FROM fraud_cases ORDER BY created_at DESC;
```
