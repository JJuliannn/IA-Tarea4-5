# Tarea 04-05 – Sistema Multi-Agente con RAG, A2A, MCP y Memoria

Curso de Inteligencia Artificial – TEC. Ver [PLAN_EQUIPO.md](PLAN_EQUIPO.md) para la división del trabajo.

## Estructura
```
common/        config, contratos A2A (AgentCard/A2ATask/A2AResult/AgentRegistry), wrapper LLM, tracing Langfuse
db/            init/*.sql (esquema + roles + reglas) y seed.py (datos ficticios)
mcp_server/    MCP Server "fintrack-mcp" (herramientas controladas) + security.py (reglas)
agents/        transactional_agent.py (+ rag_agent, web_search_agent, summarizer_agent, orchestrator)
memory/        MemoryStore (memoria de sesión + histórica) y memory_tool
rag/           ingesta, limpieza, segmentación A/B e indexación de apuntes
agent_cards/   contratos A2A exportados en JSON
tests/         pruebas de reglas de seguridad
```

## Ejecución
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env               # completar GEMINI_API_KEY y Langfuse
docker compose up -d db adminer      # Postgres en :5433, Adminer en http://localhost:8081
python -m db.seed                    # --reset para regenerar
pytest -q
python -m agents.transactional_agent "Dame un resumen de riesgo del cliente CUST-000012"
```

## Índices de apuntes

Con el entorno virtual activo y los apuntes PDF, DOCX o Markdown en `data/apuntes/`:

```powershell
python -m pip install -r requirements.txt
python -m rag.index --device cpu
python -m rag.index --check
```

`metadata.csv` asocia cada nombre de archivo con autor, fecha ISO, tema y semana.
Las fechas del catálogo tienen prioridad para que las discrepancias del corpus
se puedan corregir conservando los nombres de los PDF.

- `notes_A` usa ventanas de 500 tokens con 100 de solapamiento. Cada fragmento registra la sección donde empieza.
- `notes_B` usa secciones del documento. Las secciones largas se subdividen con el mismo presupuesto y solapamiento.

Ambas colecciones guardan el texto citable con su rango de páginas. Los PDF
usan las páginas originales y DOCX y Markdown se registran como una página lógica.
Las colecciones usan embeddings locales de [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base),
con 768 dimensiones y distancia coseno. La primera ejecución descarga aproximadamente
1,1 GB de pesos en `data/models/`. Chroma persiste las colecciones en `data/chroma/`.
Al reconstruir, el indexador reutiliza una compilación completa del mismo corpus
y elimina los fragmentos obsoletos si cambian los apuntes o sus metadatos.

### Consulta de los apuntes

La herramienta `rag_tool(query, k=5, config="B", filters=None)` recupera texto,
similitud coseno y metadatos de los fragmentos desde Chroma y E5 locales.
Los filtros exactos se combinan con AND, por ejemplo
`{"week": 15, "date": "2026-11-12"}`.

Registrá `RAGAgent()` en `AgentRegistry` y enviá un `A2ATask` a
`NotesRAGAgent` con `input={"query": "¿Qué es el descenso del gradiente?"}`.
`search_notes` devuelve los fragmentos de forma local. `answer_from_notes`
hace una llamada a `common.llm.chat` cuando hay fragmentos disponibles, con
hasta cinco fragmentos y 768 tokens de salida. El wrapper gestiona los
reintentos por errores transitorios. El agente arma las citas a partir de
los archivos, autores y páginas recuperados.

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
