# Plan de trabajo – Tarea 04 y 05 (Sistema Multi-Agente)

Entrega: **jueves 3 de diciembre de 2026**. Repo único, cada quien trabaja en su rama y hace PR a `main`.

## Decisiones técnicas comunes (no cambiar sin avisar al grupo)

| Tema | Decisión |
|---|---|
| Lenguaje | Python 3.11+ (venv en `.venv`, `pip install -r requirements.txt`) |
| LLM | **Google Gemini (plan gratuito)**, SDK `google-genai`. Llamar **siempre** a través de `common/llm.py` (`chat`, `run_tools`, `arun_tools`), nunca al SDK directo: así todo queda trazado en Langfuse y hay reintentos ante el error 429 |
| Modelos | Orquestador `gemini-3.8-flash` · RAG / Web / Transaccional `gemini-3.5-flash-lite` · Resumidor `gemini-3.1-flash-lite` (en `common/config.py::MODELS`, configurables por `.env`). Los modelos Pro no tienen cuota gratis |
| Llave | Cada integrante crea **su propia** `GEMINI_API_KEY` en https://aistudio.google.com/apikey (los límites gratuitos son por proyecto). Ver límites propios en https://aistudio.google.com/rate-limit |
| Contratos A2A | `common/contracts.py`: todo agente hereda `BaseAgent`, define una `CARD: AgentCard` y su `handle(A2ATask) -> A2AResult` |
| Comunicación | El orquestador **sólo** llama agentes con `AgentRegistry.dispatch(task)`, que registra cada llamada en `agent_call_log` |
| Observabilidad | Langfuse Cloud. Usar `common/tracing.py` (`@observe`, `update_span`, `trace_attributes`) |
| BD | Postgres 16 en Docker (`docker compose up -d db`, puerto 5433) + `python -m db.seed` |
| Memoria | `memory/store.py::MemoryStore` + `memory_tool` (ya implementados) |

Rúbrica aproximada por persona: P1 ≈ 33 pts · P2 ≈ 29 pts · P3 ≈ 38 pts (P3 tiene más puntos pero reutiliza piezas de P1).

---

## Persona 1 – Infraestructura, MCP, datos transaccionales y memoria ✅ (hecho)

- `docker-compose.yml`, `db/init/*.sql` (esquema, roles de mínimo privilegio, trigger que vuelve inmutables las transacciones, reglas de uso), `db/seed.py` (datos ficticios con los 6 patrones sospechosos)
- `mcp_server/` (7 herramientas controladas, sin `execute_sql`, reglas en `security.py`, auditoría en `mcp_audit_log`)
- `agents/transactional_agent.py` (cliente MCP + Gemini, card A2A)
- `memory/store.py` (memoria de sesión + histórica + Memory Tool + registro de llamadas entre agentes)
- `common/` (config, contratos A2A, wrapper del LLM, tracing)
- **Pendiente P1:** 5 preguntas de evaluación transaccionales + preguntas de memoria; secciones del informe *MCP*, *Seguridad*, *Memoria*; **consolidar el informe IEEE** y el README de reproducibilidad; armar el .zip final.

---

## Persona 2 – RAG sobre los apuntes + comparación de segmentación + evaluación

**Rúbrica:** RAG (9) + Comparación de segmentación (8) + Respuesta fundamentada (4) + Evaluación experimental (8)

### Qué construir
1. `rag/ingest.py` – leer los apuntes (PDF/DOCX/MD) de `data/apuntes/`, extraer texto y **metadatos** por fragmento:
   `file_name, authors, date, topic, week, section`. (Si los metadatos no vienen en el archivo, un `data/apuntes/metadata.csv` hecho a mano.)
2. `rag/preprocess.py` – limpieza: caracteres problemáticos, normalización de tildes/mayúsculas (guardar el texto original para citar), quitar encabezados/pies de página repetidos, números de página, ruido.
3. `rag/chunking.py` – **dos estrategias** como mínimo:
   - **Config A:** tamaño fijo por tokens con solapamiento (ej. 500 tokens, 100 de solape).
   - **Config B:** segmentación semántica/estructural por secciones (títulos markdown / encabezados), subdividiendo secciones largas.
4. `rag/index.py` – embeddings + base vectorial (sugerido: **ChromaDB** persistente en `data/chroma/`, una colección por config: `notes_A`, `notes_B`).
   Modelo de embeddings sugerido: `gemini-embedding-001` (gratis en el plan gratuito, multilingüe; `client.models.embed_content`) o uno local como `intfloat/multilingual-e5-base` / `BAAI/bge-m3` (sin límites de cuota). **Justificar** en el informe: costo, idioma español, dimensión, calidad. Recomendado el local si el plan gratuito empieza a dar errores 429 al indexar.
5. `rag/tool.py` – función **`rag_tool(query: str, k: int = 5, config: str = "B", filters: dict | None = None) -> list[dict]`**
   que devuelve fragmentos `{text, score, file_name, authors, date, topic, week, section}`. Decorar con `@observe(name="tool.rag", as_type="retriever")` para que Langfuse muestre los fragmentos.
6. `agents/rag_agent.py` – clase `RAGAgent(BaseAgent)` con `CARD` (nombre `NotesRAGAgent`, modelo `MODELS.medium`, skills `search_notes` y `answer_from_notes`).
   - `handle(task)`: llama `rag_tool(task.input["query"])`, arma un prompt con los fragmentos y responde **citando documento y autores**; si los fragmentos no alcanzan, decirlo (no inventar).
   - Devolver `A2AResult(sources=[Source(kind="notes", title=file_name, author=authors, snippet=..., score=..., metadata={...})])`.
7. `eval/questions.yaml` + `eval/run_eval.py` – set de pruebas completo (10 factuales, 5 comparación, 5 seguimiento, 5 fuera de alcance, 5 web, 5 transaccionales; las de memoria/web/transacciones las aportan P1 y P3).
   Métricas sugeridas: hit@k / MRR del documento esperado (A vs B), y una calificación 1–5 de la respuesta (manual o con LLM-juez con `MODELS.cheap`).
8. Informe: secciones *Diseño del RAG y comparación de segmentación*, *Evaluación experimental*, *Análisis de errores*.

### Interfaz que P3 va a usar (no cambiar firmas)
```python
from agents.rag_agent import RAGAgent, CARD as RAG_CARD
registry.register(RAGAgent())
registry.dispatch(A2ATask(receiver="NotesRAGAgent", skill="answer_from_notes",
                          justification="...", session_id=sid, input={"query": "¿Qué es el descenso del gradiente?"}))
```

---

## Persona 3 – Orquestador, Web Search, Resumidor, Langfuse y UI

**Rúbrica:** Orquestación y comunicación (14) + Arquitectura multi-agente (10) + Observabilidad (11) + Interfaz y demo (5)

### Qué construir
1. `agents/orchestrator.py` – `Orchestrator` con `MODELS.orchestrator` (`gemini-3.8-flash`, `thinking="high"`), usando `common.llm.run_tools(...)`.
   - Expone al modelo **una herramienta por agente** (`ask_notes_agent`, `ask_web_agent`, `ask_summarizer_agent`, `ask_transactional_agent`) + `memory_tool` (de `memory/store.py`, ya lista con su schema `MEMORY_TOOL_SCHEMA`). Cada herramienta exige un parámetro `justification`.
   - Cada llamada a un agente se convierte en `A2ATask` y va por `registry.dispatch(...)` (crear el registry con `AgentRegistry(call_logger=MemoryStore().log_agent_call)`).
   - Por pregunta: `store.ensure_session(...)`, `history = store.session_window(session_id)` (memoria temporal), guardar pregunta y respuesta con `store.add_message(...)` (indicando el `agent` que respondió).
   - Reglas en el system prompt: apuntes → RAG; web **sólo** si el usuario lo pide explícitamente o se justifica; transacciones → Transaccional; preguntas sobre "lo que pregunté antes" → `memory_tool`; nunca responder temas del curso sin evidencia del RAG.
   - Devuelve respuesta final + lista de agentes/herramientas usadas + fuentes (para mostrarlas en la UI).
2. `agents/web_search_agent.py` – `WebSearchAgent(BaseAgent)` (`MODELS.medium`). **Ojo:** la búsqueda integrada de Google en Gemini 3 *no* está en el plan gratuito, así que usar una API de búsqueda gratuita como herramienta propia (`web_search_tool(query)` decorada con `@observe(as_type="tool")`): `ddgs` (DuckDuckGo, sin llave) o Tavily (1000 búsquedas/mes gratis). El agente resume los resultados y devuelve las URLs como `Source(kind="web")`.
3. `agents/summarizer_agent.py` – `SummarizerAgent(BaseAgent)` con `MODELS.cheap` (`gemini-3.1-flash-lite`): resume conversaciones (`store.session_questions` / `session_window`), resultados de búsqueda o respuestas largas; al resumir una sesión guarda con `store.save_session_summary(...)`.
4. **Langfuse:** crear proyecto en Langfuse Cloud, poner llaves en `.env`. En el punto de entrada envolver cada pregunta con `with trace_attributes(user_id=..., session_id=..., tags=[...])` y decorar `Orchestrator.answer` con `@observe(name="assistant-question")`. Verificar que una traza muestre: entrada, agente, herramientas, fragmentos RAG, llamadas MCP, llamadas al LLM, latencia, errores y costo. **Capturas** para el informe.
5. `app/streamlit_app.py` – chat con: selector/creación de sesión (`user_id` fijo para la demo), panel lateral con agentes invocados, fuentes (apuntes/web/MCP) y enlace a la traza; botón "Resumir sesión".
6. `scripts/export_agent_cards.py` – agregar las cards de Orquestador, Web y Resumidor.
7. Informe: *Arquitectura general (diagrama)*, *Diseño de agentes*, *Observabilidad*, guion de la demo (sección V del enunciado).

---

## Cómo arrancar (todos)
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env            # poner GEMINI_API_KEY (y llaves de Langfuse)
docker compose up -d db           # requiere Docker Desktop
python -m db.seed
pytest -q
python -m agents.transactional_agent "¿Qué transacciones sospechosas hubo en los últimos 7 días?"
```
