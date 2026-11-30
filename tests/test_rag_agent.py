"""Pruebas del contrato RAG y sus citas con Gemini simulado."""

import json

import pytest

from agents import rag_agent
from common import llm
from common.contracts import A2ATask, AgentRegistry


def _hit(file_name, author, text, page):
    return {
        "file_name": file_name,
        "authors": author,
        "text": text,
        "score": 0.9,
        "date": "2026-08-27",
        "topic": "Descenso del gradiente",
        "week": 4,
        "section": "Descenso del gradiente",
        "page_start": page,
        "page_end": page,
    }


def _dispatch(skill="answer_from_notes", **overrides):
    registry = AgentRegistry()
    registry.register(rag_agent.RAGAgent())
    return registry.dispatch(A2ATask(
        receiver="NotesRAGAgent",
        skill=skill,
        justification="Consultar los apuntes del curso.",
        session_id="prueba",
        input={"query": "¿Qué es el descenso del gradiente?", **overrides},
    ))


def _forbid_chat(**kwargs):
    pytest.fail("Este caso debe resolverse sin una llamada a Gemini.")


def test_search_notes_returns_sources_without_gemini(monkeypatch):
    def search(query, **options):
        assert options == {"config": "A", "k": 3, "filters": {"week": 4}}
        return [_hit("apunte.pdf", "Ana", "Texto recuperado.", 2)]

    monkeypatch.setattr(rag_agent, "rag_tool", search)
    monkeypatch.setattr(llm, "chat", _forbid_chat)
    result = _dispatch("search_notes", config="A", k=3, filters={"week": 4})

    assert result.status == "completed"
    assert result.sources[0].reference == "apunte.pdf#page=2"
    assert result.sources[0].snippet == "Texto recuperado."
    assert result.usage == {}


def test_empty_retrieval_abstains_without_gemini(monkeypatch):
    monkeypatch.setattr(rag_agent, "rag_tool", lambda *args, **kwargs: [])
    monkeypatch.setattr(llm, "chat", _forbid_chat)
    result = _dispatch()

    assert result.status == "completed"
    assert result.answer == rag_agent.INSUFFICIENT_EVIDENCE
    assert result.sources == []
    assert result.data_used["evidence_sufficient"] is False


def test_answer_builds_citations_from_retrieved_metadata(monkeypatch):
    hits = [
        _hit("uno.pdf", "Ana", "Apunte no citado.", 1),
        _hit("dos.pdf", "Daniel", "Se modifica el parámetro en dirección contraria al gradiente.", 3),
    ]
    monkeypatch.setattr(rag_agent, "rag_tool", lambda *args, **kwargs: hits)
    calls = []

    def generate(**options):
        calls.append(options)
        return llm.LLMResult(
            text=json.dumps({
                "sufficient": True,
                "paragraphs": [{"text": "Se actualizan los parámetros contra el gradiente.", "fragment_ids": [2]}],
            }),
            model=options["model"],
            usage={"input_tokens": 100, "output_tokens": 30},
        )

    monkeypatch.setattr(llm, "chat", generate)
    result = _dispatch()

    assert result.status == "completed"
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 768
    assert "uno.pdf" not in result.answer
    assert "[1] dos.pdf (Daniel, p. 3)" in result.answer
    assert result.sources[0].kind == "notes"
    assert result.sources[0].author == "Daniel"
    assert result.usage["output_tokens"] == 30


@pytest.mark.parametrize("payload, expected", [
    ({"sufficient": False, "paragraphs": []}, "completed"),
    ({"sufficient": True, "paragraphs": [{"text": "Cita inventada.", "fragment_ids": [9]}]}, "failed"),
    ({"sufficient": True, "paragraphs": [{"text": "Párrafo sin cita.", "fragment_ids": []}]}, "failed"),
])
def test_abstention_and_unverifiable_citations(monkeypatch, payload, expected):
    hits = [_hit("apunte.pdf", "Ana", "Texto insuficiente o ajeno a la pregunta.", 1)]
    monkeypatch.setattr(rag_agent, "rag_tool", lambda *args, **kwargs: hits)
    monkeypatch.setattr(llm, "chat", lambda **options: llm.LLMResult(
        text=json.dumps(payload),
        model=options["model"],
    ))
    result = _dispatch()

    assert result.status == expected
    assert result.sources == []
    if expected == "completed":
        assert result.answer == rag_agent.INSUFFICIENT_EVIDENCE
    else:
        assert "citas verificables" in result.error
        assert "Cita inventada" not in result.answer


def test_invalid_request_is_rejected_before_generation(monkeypatch):
    monkeypatch.setattr(llm, "chat", _forbid_chat)
    result = _dispatch(filters={"week": "4"})

    assert result.status == "rejected"
    assert "entero positivo" in result.error


def test_budget_and_quota_error_keep_the_configured_model(monkeypatch):
    hits = [_hit(f"nota-{i}.pdf", "Ana", f"Texto {i} " * 357, 1) for i in range(8)]
    monkeypatch.setattr(rag_agent, "rag_tool", lambda *args, **kwargs: hits)
    calls = []

    class QuotaError(RuntimeError):
        code = 429

    def generate(**options):
        calls.append(options)
        raise QuotaError

    monkeypatch.setattr(llm, "chat", generate)
    result = _dispatch(k=8, context="c" * 5_000)

    assert result.status == "failed"
    assert "cuota" in result.error
    assert len(calls) == 1
    assert calls[0]["model"] == rag_agent.MODELS.medium
    prompt = json.loads(calls[0]["messages"][0]["content"])
    assert len(prompt["contexto"]) == rag_agent.MAX_HISTORY_CHARACTERS
    assert len(prompt["fragmentos"]) == 3
    assert sum(len(fragment["text"]) for fragment in prompt["fragmentos"]) <= rag_agent.MAX_EVIDENCE_CHARACTERS
