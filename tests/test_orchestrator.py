"""Verifica el enrutamiento y la conservación de citas y contexto."""

import json
from unittest.mock import Mock

from google.genai import types

from agents import orchestrator, rag_agent, summarizer_agent, web_search_agent
from common import llm
from common.contracts import A2ATask, Source
from memory.store import MemoryStore


def test_mcp_subprocess_receives_database_settings_without_gemini_key(monkeypatch):
    monkeypatch.setenv("DB_PORT", "15432")
    monkeypatch.setenv("DB_NAME", "fintrack_test")
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")

    env = orchestrator.TransactionalAgent()._server.env

    assert env["DB_PORT"] == "15432"
    assert env["DB_NAME"] == "fintrack_test"
    assert "GEMINI_API_KEY" not in env


def _gemini_response(part):
    return types.GenerateContentResponse(candidates=[
        types.Candidate(content=types.Content(role="model", parts=[part]), finish_reason="STOP"),
    ])


def test_follow_up_uses_session_context_and_preserves_rag_citations(monkeypatch):
    monkeypatch.setattr(orchestrator, "current_trace_id", lambda: None)
    previous = [
        {"role": "user", "content": "¿Qué es el descenso del gradiente?"},
        {"role": "assistant", "content": "Es un método de optimización."},
    ]
    store = Mock(spec=MemoryStore)
    store.session_window.return_value = previous
    question = "¿Y qué pasa si la tasa es demasiado alta?"
    standalone = "¿Qué pasa si la tasa de aprendizaje del descenso del gradiente es demasiado alta?"
    reason = "El seguimiento se refiere al descenso del gradiente."

    def search(query, **options):
        assert query == standalone
        return [{
            "file_name": "gradiente.pdf", "authors": "Ana", "text": "Una tasa alta puede causar oscilaciones.",
            "score": 0.9, "page_start": 3, "page_end": 3, "date": "2026-08-27", "week": 4,
            "topic": "Descenso del gradiente", "section": "Tasa de aprendizaje",
        }]

    def generate(*, model, contents, config):
        if config.tools:
            assert model == orchestrator.MODELS.orchestrator
            assert config.thinking_config.thinking_level == "HIGH"
            assert [content.parts[0].text for content in contents] == [
                *[message["content"] for message in previous], question,
            ]
            return _gemini_response(types.Part.from_function_call(
                name="ask_notes_agent", args={"query": standalone, "justification": reason},
            ))

        assert model == rag_agent.MODELS.medium
        draft = {"sufficient": True, "paragraphs": [{"text": "Puede causar oscilaciones.", "fragment_ids": [1]}]}
        return _gemini_response(types.Part.from_text(text=json.dumps(draft)))

    monkeypatch.setattr(rag_agent, "rag_tool", search)
    monkeypatch.setattr(llm, "client", lambda: Mock(models=Mock(generate_content=generate)))
    reply = orchestrator.Orchestrator(store).answer(question, user_id="demo", session_id="apuntes")

    store.ensure_session.assert_called_once_with("apuntes", "demo")
    store.session_window.assert_called_once_with("apuntes")
    store.log_agent_call.assert_called_once()
    task, result = store.log_agent_call.call_args.args
    assert (task.sender, task.receiver, task.skill) == ("OrchestratorAgent", "NotesRAGAgent", "answer_from_notes")
    assert (task.user_id, task.session_id, task.justification) == ("demo", "apuntes", reason)
    assert reply.status == "completed"
    assert reply.answer == result.answer
    assert "[1] gradiente.pdf (Ana, p. 3)" in reply.answer
    assert reply.sources[0].reference == "gradiente.pdf#page=3"
    store.add_turn.assert_called_once_with(
        "apuntes", question, reply.answer, "NotesRAGAgent",
        metadata={"agents": ["NotesRAGAgent"], "sources": [reply.sources[0].model_dump(mode="json")],
                  "justification": reason, "trace_id": None},
    )


def test_model_text_without_a_delegation_is_not_used(monkeypatch):
    store = Mock(spec=MemoryStore)
    store.session_window.return_value = []
    response = _gemini_response(types.Part.from_text(text="Texto sin evidencia."))
    monkeypatch.setattr(llm, "client", lambda: Mock(models=Mock(generate_content=Mock(return_value=response))))

    reply = orchestrator.Orchestrator(store).answer("Buscá una noticia en internet", user_id="demo", session_id="apuntes")

    assert reply.status == "rejected"
    assert reply.sources == []
    assert "Texto sin evidencia" not in reply.answer
    store.log_agent_call.assert_not_called()


def test_mixed_request_limits_the_transactional_task_to_its_part(monkeypatch):
    store = Mock(spec=MemoryStore)
    store.session_window.return_value = []
    assistant = orchestrator.Orchestrator(store)
    question = "Explicá el descenso del gradiente y dame el riesgo de CUST-000012."
    academic = "¿Qué es el descenso del gradiente?"
    transactional = "Dame el resumen de riesgo de CUST-000012."
    tasks = []

    def delegate(task):
        tasks.append(task)
        return orchestrator.OrchestratorAnswer(answer=task.input["query"], status="completed", agent=task.receiver)

    def run_tools(**options):
        execute = options["executor"]
        execute("ask_notes_agent", {"query": academic, "justification": "Consultar los apuntes."})
        execute("ask_transactional_agent", {"query": transactional, "justification": "Consultar el riesgo."})
        return llm.LLMResult(text="", model=options["model"])

    monkeypatch.setattr(assistant, "_delegate", delegate)
    monkeypatch.setattr(llm, "run_tools", run_tools)
    reply = assistant.answer(question, user_id="demo", session_id="mixta")

    assert reply.agents == ["NotesRAGAgent", "TransactionalAgent"]
    assert tasks[0].input == {"query": academic}
    assert tasks[1].input == {"query": transactional, "context": question}


def test_historical_memory_uses_the_request_user_and_omits_sensitive_mcp_arguments(monkeypatch):
    store = Mock(spec=MemoryStore)
    store.session_window.return_value = []
    store.mcp_activity.return_value = [{
        "ts": "2026-12-01T14:00:00", "tool_name": "get_customer_risk_summary", "decision": "ALLOWED",
        "params": {"customer_id": "CUST-000012"},
    }]

    def run_tools(**options):
        payload = options["executor"]("memory_tool", {
            "action": "mcp_activity", "scope": "user", "justification": "Revisa actividad de consultas anteriores.",
        })
        assert payload["status"] == "completed"
        return llm.LLMResult(text="", model=options["model"])

    def chat(**options):
        record = json.loads(options["messages"][0]["content"])["registros"][0]
        assert "params" not in record
        return llm.LLMResult(text="Ya hubo una consulta al MCP.", model=options["model"])

    monkeypatch.setattr(llm, "run_tools", run_tools)
    monkeypatch.setattr(llm, "chat", chat)
    reply = orchestrator.Orchestrator(store).answer("¿Ya consulté el MCP hoy?", user_id="demo", session_id="nueva")

    assert reply.sources[0].kind == "memory"
    assert reply.tool_calls[0]["tool"] == "memory_tool"
    store.mcp_activity.assert_called_once_with(user_id="demo", session_id=None, since=None)
    store.log_agent_call.assert_not_called()


def test_summary_is_persisted_only_for_a_valid_session_summary(monkeypatch):
    store = Mock(spec=MemoryStore)
    store.session_questions.return_value = [{"content": "¿Qué es la regresión lineal?"}]
    store.session_window.return_value = []
    monkeypatch.setattr(llm, "chat", lambda **options: llm.LLMResult(text="Se consultó sobre regresión lineal.", model=options["model"]))
    agent = summarizer_agent.SummarizerAgent(store)
    task = A2ATask(receiver=agent.name, skill=summarizer_agent.SESSION_SKILL, user_id="demo", session_id="apuntes",
                   justification="Se pidió resumir la sesión.", input={})

    reply = agent.handle(task)
    assert reply.status == "completed"
    store.ensure_session.assert_called_once_with("apuntes", "demo")
    store.save_session_summary.assert_called_once_with("apuntes", reply.answer)
    store.save_session_summary.reset_mock()

    reply = agent.handle(task.model_copy(update={"skill": summarizer_agent.TEXT_SKILL, "input": {"text": "Texto de prueba"}}))
    assert reply.status == "completed"
    store.save_session_summary.assert_not_called()


def test_web_tool_traces_each_backend_and_warns_when_there_are_no_sources(monkeypatch):
    search = Mock()
    search.text.side_effect = [web_search_agent.DDGSException("No results found."), []]
    trace = Mock()
    monkeypatch.setattr(web_search_agent, "DDGS", Mock(return_value=search))
    monkeypatch.setattr(web_search_agent, "update_span", trace)

    assert web_search_agent.web_search_tool("RFC 6585 429") == []
    attempts = trace.call_args_list[0].kwargs["metadata"]["attempts"]
    assert attempts == [{"backend": call.kwargs["backend"], "returned": 0} for call in search.text.call_args_list]
    assert len(attempts) == 2
    assert trace.call_args.kwargs["level"] == "WARNING"


def test_web_citations_come_from_the_results(monkeypatch):
    source = Source(kind="web", title="RFC 6585", reference="https://www.rfc-editor.org/rfc/rfc6585.html",
                    snippet="429 Too Many Requests.")
    monkeypatch.setattr(web_search_agent, "web_search_tool", lambda query: [source])
    draft = {"text": "Se superó el límite de solicitudes.", "source_ids": [1]}
    monkeypatch.setattr(llm, "chat", lambda **options: llm.LLMResult(text=json.dumps(draft), model=options["model"]))
    agent = web_search_agent.WebSearchAgent()
    task = A2ATask(receiver=agent.name, skill=web_search_agent.SKILL, justification="El usuario pidió buscar en internet.",
                   input={"query": "RFC 6585 HTTP 429"})

    reply = agent.handle(task)
    assert reply.sources == [source]
    assert source.reference in reply.answer

    draft["source_ids"] = [2]
    reply = agent.handle(task)
    assert reply.status == "failed"
    assert reply.sources == []
