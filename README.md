# Tarea 04-05 – Sistema Multi-Agente con RAG, A2A, MCP y Memoria

Curso de Inteligencia Artificial – TEC. Ver [PLAN_EQUIPO.md](PLAN_EQUIPO.md) para la división del trabajo.

## Estructura
```
common/        config, contratos A2A (AgentCard/A2ATask/A2AResult/AgentRegistry), wrapper LLM, tracing Langfuse
db/            init/*.sql (esquema + roles + reglas) y seed.py (datos ficticios)
mcp_server/    MCP Server "fintrack-mcp" (herramientas controladas) + security.py (reglas)
agents/        orquestador, RAG, búsqueda web, resumidor y transaccional
app/           chat en Streamlit y panel de sesiones, fuentes y trazas
memory/        MemoryStore (memoria de sesión + histórica) y memory_tool
rag/           ingesta, limpieza, segmentación A/B e indexación de apuntes
agent_cards/   contratos A2A exportados en JSON
eval/          preguntas, evaluación reproducible, resultados A/B y calificaciones
tests/         pruebas de seguridad, preparación, agente RAG y evaluación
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

## Interfaz web

Después de instalar las dependencias, iniciar Postgres y preparar el índice de
apuntes, abrí el chat desde la raíz del repositorio.

```powershell
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

La interfaz usa el mismo usuario de demostración que la terminal (`demo-cli`).
Podés crear una sesión, abrir una conversación guardada y resumirla. El panel
lateral muestra los agentes y las fuentes de la respuesta seleccionada. Con las
llaves de Langfuse configuradas en `.env`, también aparece el enlace a la traza.

## Observabilidad con Langfuse

Configurá `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` y `LANGFUSE_BASE_URL` en
`.env` con las llaves y la URL regional del proyecto. Reiniciá Streamlit después
de guardar esos cambios. Consultá la URL de tu proyecto en la [documentación de regiones de Langfuse](https://langfuse.com/security/data-regions).

Enviá una pregunta nueva y elegí **Abrir traza en Langfuse** en el panel de la
respuesta. Para la demo, podés usar estas preguntas.

- **Apuntes.** «En descenso del gradiente, ¿en qué dirección se actualizan los parámetros? Citá los apuntes del curso». En `tool.rag`, revisá los fragmentos, su archivo, página y puntaje de similitud.
- **MCP.** «Dame el resumen de riesgo del cliente ficticio CUST-000012». Revisá la llamada `mcp.get_customer_risk_summary` y su resultado dentro de `agent.TransactionalAgent`.

La observación `assistant-question` agrupa la pregunta, la respuesta y las
delegaciones. Las observaciones `llm.generate` muestran el modelo, el uso de
tokens y el costo estimado. Langfuse muestra la latencia de cada observación.

Para diagnosticar una abstención web, revisá `tool.web_search`. La observación
registra qué proveedores se intentaron y cuántos extractos útiles se obtuvieron.
La [evidencia de validación](informe/evidencias/langfuse-verificacion-2026-12-02.json)
incluye los enlaces a las trazas y las calificaciones diagnósticas `qa.resultado`.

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

### Preguntar desde la terminal

Con las dependencias instaladas, configurá `GEMINI_API_KEY` en `.env` y prepará
la base de memoria y el índice de apuntes. Podés conservar `apuntes-demo` como
ID de sesión para que la segunda pregunta use el contexto de la primera.

```powershell
docker compose up -d --wait db
python -m db.seed
python -m rag.index --device cpu
python -m agents.orchestrator --session-id apuntes-demo "¿Qué es el descenso del gradiente?"
python -m agents.orchestrator --session-id apuntes-demo "¿Y qué pasa si la tasa de aprendizaje es demasiado alta?"
python -m agents.orchestrator --session-id apuntes-demo "¿Qué te pregunté anteriormente sobre descenso del gradiente?"
python -m agents.orchestrator --session-id apuntes-demo "Resumí esta sesión."
python -m agents.orchestrator --session-id web-demo "Buscá en el sitio oficial de Python la página de Python 3.14.0. ¿En qué fecha se publicó?"
python -m agents.orchestrator --session-id mcp-demo "Dame un resumen de riesgo del cliente ficticio CUST-000012."
```

La terminal muestra la respuesta con citas, el agente consultado y la
justificación de la delegación. El turno y la llamada al agente quedan en
Postgres. Si configuraste Langfuse, también se muestra el ID de la traza.
La búsqueda pública usa [DDGS](https://github.com/deedy5/ddgs). Las fichas de
los agentes se regeneran con `python -m scripts.export_agent_cards`.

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

## Evaluación del RAG

El conjunto de Persona 2 contiene 10 preguntas factuales, 5 comparaciones,
5 seguimientos y 5 preguntas fuera de alcance. Las preguntas con respuesta
tienen anclas cotejadas con el nombre del PDF y la página en
[eval/questions.yaml](eval/questions.yaml). Un grupo de evidencia representa
un aspecto que debe cubrirse y puede tener varios pasajes válidos.

```powershell
# Recalcula la recuperación local y aplica las notas a las respuestas guardadas.
python -m eval.run_eval --validate-evidence --grades eval/grades.yaml

# Genera hasta dos respuestas nuevas en un archivo de trabajo separado.
python -m eval.run_eval --generate --max-calls 2 --results data/chroma/eval-local.json
```

El evaluador guarda cada respuesta en el archivo de resultados y retoma
los casos pendientes al volver a ejecutar el mismo comando. La opción
`--generate` usa la clave Gemini del proyecto local. La calificación de una
nueva corrida requiere revisar sus propias respuestas.

### Método y resultados

Se usó el mismo corpus de 62 PDF, E5, Gemini 3.5 Flash-Lite y `k=5`
para A y B. Los seguimientos usaron una consulta resuelta y el turno previo
como contexto, de modo que la comparación midiera el RAG con la referencia
conversacional ya resuelta. En [eval/results/rag.json](eval/results/rag.json)
quedaron los rankings, las 50 respuestas reales, sus citas y los tokens.

| Métrica | A | B |
|---|---:|---:|
| Hit@1 de documento en 20 preguntas | 45 % | 35 % |
| Hit@5 de documento | 90 % | 85 % |
| MRR@5 de documento | 0,613 | 0,518 |
| Hit@5 de fragmento con ancla | 80 % | 75 % |
| MRR@5 de fragmento con ancla | 0,539 | 0,470 |
| Preguntas con todos los grupos de evidencia | 15/20 | 14/20 |
| Nota media de respuesta sobre 5 | 4,68 | 4,72 |
| Abstenciones correctas fuera de alcance | 5/5 | 5/5 |
| Tokens de entrada | 59.202 | 22.371 |
| Tokens de salida | 3.111 | 3.319 |

Hit@k cuenta si aparece al menos un documento o fragmento esperado en las
primeras k posiciones. MRR@k promedia el inverso de la primera posición
pertinente y asigna cero cuando falta. Los casos fuera de alcance se miden por
abstención y quedan fuera de las métricas de recuperación.

La nota combina corrección, cobertura y respaldo de las citas. **5** indica
respuesta completa y fundamentada. **4** indica una omisión o imprecisión
menor. **3** indica una respuesta esencialmente correcta con una carencia
importante. **2** indica un acierto parcial. **1** indica error o ausencia de
respuesta cuando la pregunta está cubierta. Una abstención correcta sin
fuentes recibe 5 en los casos fuera de alcance. Cada motivo figura en
[eval/grades.yaml](eval/grades.yaml), ligado a las respuestas revisadas.

La configuración A recuperó más evidencia anotada en el conjunto completo.
B cubrió más seguimientos y usó **62 % menos tokens de entrada**. El costo
estimado de la corrida fue **USD 0,041** a las tarifas estándar del modelo,
calculado con los tokens reportados por Gemini. [Tarifas de Gemini](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)

- **S02.** A se abstuvo ante la pregunta sobre la probabilidad exactamente igual al umbral. B recuperó la regla de igualdad y asignó la clase 1.
- **C05.** Ambas configuraciones citaron apuntes alternativos que explican la segmentación fija y recursiva. Las anclas anotadas quedaron fuera de los cinco primeros lugares.
- **C02.** Ambas respuestas generalizaron la afirmación de que ReLU elimina el desvanecimiento del gradiente. La revisión penalizó esa imprecisión.

La muestra es pequeña y las anclas cubren una selección de pasajes posibles.
La validación de los cinco seguimientos como conversaciones completas corresponde
a la integración con el orquestador y la memoria. Las preguntas del sistema
pueden agregarse al YAML con el mismo esquema de `id`, `category`, `query` y
`expected_answer`, usando las categorías `web`, `transaccional` y `memoria`.
El evaluador RAG deja sus IDs en `pending_system_cases` para la evaluación integrada.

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
