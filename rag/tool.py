"""Recuperación vectorial de fragmentos citables del corpus de apuntes."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

from chromadb.api.types import Where

from rag.index import COLLECTIONS, E5Embeddings, open_index
from common.tracing import observe

FILTER_FIELDS = ("file_name", "authors", "date", "topic", "week", "section")


class InvalidRAGQuery(ValueError):
    """La solicitud de recuperación contiene argumentos inválidos."""


@lru_cache(maxsize=1)
def _embedder() -> E5Embeddings:
    return E5Embeddings()


def _where(filters: dict | None) -> Where | None:
    if filters is None:
        return None
    if not isinstance(filters, dict):
        raise InvalidRAGQuery("filters debe ser un diccionario.")

    conditions = []
    for field, value in filters.items():
        if field not in FILTER_FIELDS:
            raise InvalidRAGQuery("Los filtros permitidos son archivo, autores, fecha, tema, semana y sección.")
        if field == "week":
            if type(value) is not int or value < 1:
                raise InvalidRAGQuery("El filtro week debe ser un entero positivo.")
        elif not isinstance(value, str) or not value.strip():
            raise InvalidRAGQuery(f"El filtro {field} debe ser texto no vacío.")
        else:
            value = value.strip()
            if field == "date":
                try:
                    value = date.fromisoformat(value).isoformat()
                except ValueError as exc:
                    raise InvalidRAGQuery("El filtro date debe contener una fecha ISO válida.") from exc
        conditions.append({field: value})
    if len(conditions) > 1:
        return {"$and": conditions}
    return conditions[0] if conditions else None


@observe(name="tool.rag", as_type="retriever")
def rag_tool(query: str, k: int = 5, config: str = "B", filters: dict | None = None) -> list[dict]:
    """Recupera hasta k fragmentos por similitud coseno y filtros de igualdad."""
    if not isinstance(query, str) or not query.strip():
        raise InvalidRAGQuery("query debe contener una pregunta.")
    if type(k) is not int or k < 1:
        raise InvalidRAGQuery("k debe ser un entero positivo.")
    if not isinstance(config, str) or config not in COLLECTIONS:
        raise InvalidRAGQuery("config debe ser A o B.")
    where = _where(filters)

    model = _embedder()
    try:
        vector = model.query(query)
    except ValueError as exc:
        raise InvalidRAGQuery(str(exc)) from exc
    with open_index() as collections:
        collection = collections[COLLECTIONS[config]]
        count = collection.count()
        if not count:
            return []
        results = collection.query(
            query_embeddings=[vector],
            n_results=min(k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    return [
        {
            "text": text,
            "score": 1.0 - float(distance),
            **{field: metadata.get(field) for field in (*FILTER_FIELDS, "page_start", "page_end")},
        }
        for text, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0], strict=True
        )
    ]
