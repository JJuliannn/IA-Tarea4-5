"""Compara la recuperación A/B y permite evaluar las respuestas del agente RAG."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from unicodedata import normalize

import yaml
from filelock import FileLock
from pydantic import BaseModel, Field

from agents.rag_agent import AGENT_NAME, RAGAgent
from common.config import MODELS, ROOT_DIR
from common.contracts import A2ATask, AgentRegistry
from rag.index import COLLECTIONS, EMBEDDING_MODEL, open_index
from rag.ingest import load_documents
from rag.preprocess import normalize_text
from rag.tool import rag_tool

EVAL_DIR = ROOT_DIR / "eval"
QUESTIONS = EVAL_DIR / "questions.yaml"
RESULTS = EVAL_DIR / "results" / "rag.json"
RAG_CATEGORIES = ("factual", "comparacion", "seguimiento", "fuera_alcance")


class Passage(BaseModel):
    file_name: str
    page: int = Field(ge=1)
    anchor: str = Field(min_length=12)


class Evidence(BaseModel):
    group: str
    passages: list[Passage] = Field(min_length=1)


class Question(BaseModel):
    id: str
    category: str
    query: str
    context: str | None = None
    retrieval_query: str | None = None
    expected_answer: str
    evidence: list[Evidence] = Field(default_factory=list)

    @property
    def search_query(self) -> str:
        return self.retrieval_query or self.query


class Grade(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1)


def load_questions(path: Path) -> list[Question]:
    cases = [Question.model_validate(entry) for entry in yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Los identificadores de preguntas deben ser únicos.")
    for case in cases:
        if case.category in RAG_CATEGORIES:
            if bool(case.evidence) != (case.category != "fuera_alcance"):
                raise ValueError(f"{case.id}: la evidencia debe corresponder al alcance de la pregunta.")
            if len({item.group for item in case.evidence}) != len(case.evidence):
                raise ValueError(f"{case.id}: hay grupos de evidencia repetidos.")
        if case.category == "seguimiento" and not (case.context and case.retrieval_query):
            raise ValueError(f"{case.id}: falta el contexto o la consulta resuelta del seguimiento.")
    return cases


def _canonical(text: str) -> str:
    """Ignora diacríticos, puntuación y espacios de la extracción de PDF."""
    return "".join(c for c in normalize("NFKD", normalize_text(text).casefold()) if c.isalnum())


def validate_evidence(questions: list[Question]) -> int:
    pages = {
        (doc.file_name, page.number): _canonical(page.text)
        for doc in load_documents()
        for page in doc.pages
    }
    count = 0
    for case in questions:
        for group in case.evidence:
            for passage in group.passages:
                anchor = _canonical(passage.anchor)
                if not anchor or anchor not in pages.get((passage.file_name, passage.page), ""):
                    raise ValueError(f"{case.id}: ancla ausente en {passage.file_name}, p. {passage.page}.")
                count += 1
    return count


def measure(case: Question, hits: list[dict]) -> tuple[list[dict], dict | None]:
    expected_files = {p.file_name for group in case.evidence for p in group.passages}
    evidence_rank = document_rank = None
    covered = set()
    ranked = []
    for rank, hit in enumerate(hits, 1):
        normalized = _canonical(hit["text"]) if case.evidence else ""
        groups = [
            group.group
            for group in case.evidence
            if any(
                hit["file_name"] == p.file_name
                and hit["page_start"] <= p.page <= hit["page_end"]
                and _canonical(p.anchor) in normalized
                for p in group.passages
            )
        ]
        if hit["file_name"] in expected_files and document_rank is None:
            document_rank = rank
        if groups and evidence_rank is None:
            evidence_rank = rank
        covered.update(groups)
        ranked.append({
            "rank": rank,
            "file_name": hit["file_name"],
            "section": hit["section"],
            "page_start": hit["page_start"],
            "page_end": hit["page_end"],
            "score": round(hit["score"], 6),
            "evidence_groups": groups,
        })
    if not case.evidence:
        return ranked, None
    return ranked, {
        "document_rank": document_rank,
        "evidence_rank": evidence_rank,
        "groups_found": [item.group for item in case.evidence if item.group in covered],
        "groups_missing": [item.group for item in case.evidence if item.group not in covered],
        "coverage": len(covered) / len(case.evidence),
    }


def _retrieval_summary(rows: list[dict], k: int) -> dict:
    rates = {}
    for name in ("document", "evidence"):
        ranks = [row["retrieval"][f"{name}_rank"] for row in rows]
        rates[name] = {
            "hit@1": round(mean(rank == 1 for rank in ranks), 4),
            f"hit@{k}": round(mean(rank is not None for rank in ranks), 4),
            f"mrr@{k}": round(mean(1 / rank if rank else 0 for rank in ranks), 4),
        }
    return {
        "n": len(rows),
        **rates,
        "mean_coverage": round(mean(row["retrieval"]["coverage"] for row in rows), 4),
        "all_groups": sum(not row["retrieval"]["groups_missing"] for row in rows),
    }


def summarize(rows: list[dict], k: int) -> dict:
    report = {}
    for config in COLLECTIONS:
        subset = [row for row in rows if row["config"] == config]
        on_topic = [row for row in subset if row["retrieval"] is not None]
        outside = [row for row in subset if row["category"] == "fuera_alcance"]
        attempted = [row["generation"] for row in subset if "generation" in row]
        outside_attempted = [row["generation"] for row in outside if "generation" in row]
        grades = [row["grade"]["score"] for row in subset if "grade" in row]
        report[config] = {
            "retrieval": _retrieval_summary(on_topic, k) if on_topic else None,
            "by_category": {
                category: _retrieval_summary(group, k)
                for category in RAG_CATEGORIES[:-1]
                if (group := [row for row in on_topic if row["category"] == category])
            },
            "outside_scope": {
                "total": len(outside),
                "attempted": len(outside_attempted),
                "correct_abstentions": sum(
                    item["status"] == "completed"
                    and item["data_used"].get("evidence_sufficient") is False
                    and not item["sources"]
                    for item in outside_attempted
                ),
            },
            "generation": {
                "attempted": len(attempted),
                "completed": sum(item["status"] == "completed" for item in attempted),
                "graded": len(grades),
                "mean_score": round(mean(grades), 4) if grades else None,
                "input_tokens": sum(item["usage"].get("input_tokens", 0) for item in attempted),
                "output_tokens": sum(item["usage"].get("output_tokens", 0) for item in attempted),
            },
        }
    return report


def _write_report(path: Path, report: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def response_digest(saved: dict[tuple[str, str], dict]) -> str:
    return _digest([(case_id, config, response) for (case_id, config), response in sorted(saved.items())])


def _load_grades(path: Path, run_id: str, saved: dict[tuple[str, str], dict]) -> dict[tuple[str, str], dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data["run_id"] != run_id or data["responses_sha256"] != response_digest(saved):
        raise ValueError("Las notas corresponden a otra ejecución. Elegí el archivo de calificaciones correspondiente.")
    return {
        (case_id, config): Grade.model_validate(grade).model_dump()
        for case_id, configs in data["scores"].items()
        for config, grade in configs.items()
    }


def evaluate(questions: list[Question], args: argparse.Namespace) -> dict:
    cases = [case for case in questions if case.category in RAG_CATEGORIES]
    if not cases:
        raise ValueError("El archivo no contiene preguntas RAG.")
    with open_index() as collections:
        snapshot = next(iter(collections.values())).metadata["snapshot"]
        collection_sizes = {name: collection.count() for name, collection in collections.items()}
    spec = {
        "index_snapshot": snapshot,
        "k": args.k,
        "model": MODELS.medium,
        "cases": [case.model_dump() for case in cases],
    }
    run_id = _digest(spec)
    prior = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    if prior and prior["run_id"] != run_id:
        raise ValueError("El resultado existente usa otro índice, conjunto, modelo o k. Elegí otro --results.")
    saved = {(row["id"], row["config"]): row["generation"] for row in prior.get("cases", []) if "generation" in row}
    grades = _load_grades(args.grades, run_id, saved) if args.grades else {
        (row["id"], row["config"]): row["grade"] for row in prior.get("cases", []) if "grade" in row
    }
    by_id = {case.id: case for case in cases}
    rows = []
    for case in cases:
        for config in COLLECTIONS:
            hits, stats = measure(case, rag_tool(case.search_query, k=args.k, config=config))
            row = {"id": case.id, "category": case.category, "config": config, "hits": hits, "retrieval": stats}
            key = (case.id, config)
            if key in saved:
                row["generation"] = saved[key]
            if key in grades:
                if saved.get(key, {}).get("status") != "completed":
                    raise ValueError(f"{case.id}/{config}: la nota requiere una respuesta completada.")
                row["grade"] = grades.pop(key)
            rows.append(row)
    if grades:
        raise ValueError("El archivo de calificaciones contiene preguntas o configuraciones desconocidas.")

    report = {
        "run_id": run_id,
        "k": args.k,
        "embedding_model": EMBEDDING_MODEL,
        "generation_model": MODELS.medium,
        "collection_sizes": collection_sizes,
        "index_snapshot": snapshot,
        "category_counts": dict(Counter(case.category for case in cases)),
        "pending_system_cases": [case.id for case in questions if case.category not in RAG_CATEGORIES],
        "cases": rows,
    }

    def save() -> None:
        with open_index() as current:
            if next(iter(current.values())).metadata["snapshot"] != snapshot:
                raise ValueError("El índice cambió durante la evaluación.")
        report["summary"] = summarize(rows, args.k)
        _write_report(args.results, report)

    save()
    if not args.generate:
        return report

    registry = AgentRegistry()
    registry.register(RAGAgent())
    calls = 0
    for row in rows:
        if "generation" in row:
            continue
        if calls == args.max_calls:
            break
        case = by_id[row["id"]]
        result = registry.dispatch(A2ATask(
            receiver=AGENT_NAME,
            skill="answer_from_notes",
            session_id=f"eval-{row['config']}-{case.id}",
            justification="Evaluar la respuesta fundamentada sobre los apuntes.",
            input={"query": case.search_query, "context": case.context, "config": row["config"], "k": args.k},
        ))
        calls += 1
        if result.error == "Gemini alcanzó el límite de cuota.":
            print(f"{case.id} {row['config']}: cuota agotada. Se guardaron las respuestas anteriores.", flush=True)
            break
        row["generation"] = result.model_dump(include={"status", "answer", "sources", "usage", "data_used", "error"})
        save()
        print(f"{case.id} {row['config']}: {result.status}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--generate", action="store_true", help="Genera respuestas reales con el modelo de Gemini configurado.")
    parser.add_argument("--max-calls", type=int, default=50, help="Máximo de nuevos despachos al agente RAG.")
    parser.add_argument("--validate-evidence", action="store_true", help="Coteja las anclas con las páginas de los apuntes.")
    args = parser.parse_args()
    if args.k < 1 or args.max_calls < 1:
        parser.error("k y max-calls deben ser positivos.")
    try:
        questions = load_questions(args.questions)
        if args.validate_evidence:
            print(f"Anclas verificadas: {validate_evidence(questions)}", flush=True)
        args.results.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.results) + ".lock", timeout=0):
            report = evaluate(questions, args)
    except (ValueError, OSError, KeyError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")
    for config, summary in report["summary"].items():
        print(f"Config {config}: {json.dumps(summary['retrieval'], ensure_ascii=False)}")
        print(f"  Respuestas: {json.dumps(summary['generation'], ensure_ascii=False)}")
    print(f"Resultados: {args.results}")


if __name__ == "__main__":
    main()
