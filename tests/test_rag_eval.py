"""Regresiones de relevancia, cobertura y reanudación sin repetir llamadas."""

from contextlib import nullcontext
from types import SimpleNamespace

from common.contracts import A2AResult
from eval import run_eval


def _comparison():
    return run_eval.Question(
        id="C01",
        category="comparacion",
        query="¿En qué se diferencian máximo y promedio?",
        expected_answer="Uno conserva el máximo y otro el promedio.",
        evidence=[
            {"group": "máximo", "passages": [
                {"file_name": "a.pdf", "page": 2, "anchor": "conserva el máximo"}
            ]},
            {"group": "promedio", "passages": [
                {"file_name": "b.pdf", "page": 3, "anchor": "calcula el promedio"}
            ]},
        ],
    )


def _hit(file_name, page, text):
    return {
        "file_name": file_name,
        "text": text,
        "page_start": page,
        "page_end": page,
        "section": "Pooling",
        "score": 0.9,
    }


def test_document_hit_is_distinct_from_evidence_and_full_coverage():
    case = _comparison()
    hits = [
        _hit("a.pdf", 1, "El máximo se discute en otra página."),
        _hit("a.pdf", 2, "Conserva el má-\nximo."),
    ]
    _, metrics = run_eval.measure(case, hits)
    assert metrics["document_rank"] == 1
    assert metrics["evidence_rank"] == 2
    assert metrics["coverage"] == 0.5
    assert metrics["groups_missing"] == ["promedio"]

    _, complete = run_eval.measure(case, [*hits, _hit("b.pdf", 3, "Calcula el promedio.")])
    assert complete["coverage"] == 1
    assert complete["groups_missing"] == []


def test_eval_resumes_without_repeating_completed_dispatches(tmp_path, monkeypatch):
    collection = SimpleNamespace(metadata={"snapshot": "test"}, count=lambda: 1)
    monkeypatch.setattr(run_eval, "open_index", lambda: nullcontext({"notes_A": collection, "notes_B": collection}))
    monkeypatch.setattr(run_eval, "rag_tool", lambda *args, **kwargs: [_hit("a.pdf", 2, "Conserva el máximo.")])
    configs = []

    class Registry:
        def register(self, agent):
            pass

        def dispatch(self, task):
            configs.append(task.input["config"])
            return A2AResult(
                task_id=task.task_id,
                agent_name=task.receiver,
                status="completed",
                answer="Respuesta de prueba.",
            )

    monkeypatch.setattr(run_eval, "AgentRegistry", Registry)
    args = SimpleNamespace(k=5, results=tmp_path / "rag.json", grades=None,
                           generate=True, max_calls=1)
    first = run_eval.evaluate([_comparison()], args)
    assert first["summary"]["B"]["generation"]["attempted"] == 0
    run_eval.evaluate([_comparison()], args)
    last = run_eval.evaluate([_comparison()], args)
    assert configs == ["A", "B"]
    assert last["summary"]["A"]["generation"]["completed"] == 1
    assert last["summary"]["B"]["generation"]["completed"] == 1
