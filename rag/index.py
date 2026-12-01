"""Construye las colecciones persistentes notes_A y notes_B en Chroma."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from filelock import FileLock

from common.config import ROOT_DIR
from rag.chunking import chunk_sections
from rag.ingest import NOTES_DIR, Document, load_documents
from rag.preprocess import normalize_text, preprocess

INDEX_DIR = ROOT_DIR / "data" / "chroma"
MODEL_CACHE_DIR = ROOT_DIR / "data" / "models"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
EMBEDDING_REVISION = "d13f1b27baf31030b7fd040960d60d909913633f"
COLLECTIONS = {"A": "notes_A", "B": "notes_B"}
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

Metadata = dict[str, str | int]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    id: str
    text: str
    embedding_text: str
    metadata: Metadata


class E5Embeddings:
    """El mismo modelo y tokenizador para documentos y consultas."""

    def __init__(self, *, device: str | None = None, batch_size: int = 16):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            EMBEDDING_MODEL,
            revision=EMBEDDING_REVISION,
            cache_folder=str(MODEL_CACHE_DIR),
            device=device,
            model_kwargs={"use_safetensors": True},
        )
        self._batch_size = batch_size
        self._tokenizer = self._model.tokenizer
        if not self._tokenizer.is_fast:
            raise RuntimeError("La segmentación necesita el tokenizador rápido de E5.")

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return self._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
        )["offset_mapping"]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        lengths = self._tokenizer(texts, truncation=False, verbose=False, return_length=True)["length"]
        if max(lengths) > self._model.max_seq_length:
            raise ValueError("El texto con su prefijo y tokens especiales excede el límite de E5.")
        return self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"passage: {text}" for text in texts])

    def query(self, text: str) -> list[float]:
        normalized = normalize_text(text)
        if not normalized:
            raise ValueError("La consulta está vacía.")
        return self._encode([f"query: {normalized}"])[0]


def _digest(value: object) -> str:
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def _batches(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _prepare(documents: list[Document], embeddings: E5Embeddings) -> dict[str, list[IndexedChunk]]:
    by_config: dict[str, list[IndexedChunk]] = {config: [] for config in COLLECTIONS}
    for doc in documents:
        sections = preprocess(doc)
        info: Metadata = {
            "file_name": doc.file_name,
            "authors": doc.authors,
            "date": doc.date,
            "topic": doc.topic,
        }
        if doc.week is not None:
            info["week"] = doc.week
        if doc.date_note:
            info["date_note"] = doc.date_note
        for config, entries in by_config.items():
            chunks = chunk_sections(
                sections, config=config, token_offsets=embeddings.token_offsets,
                size=CHUNK_SIZE, overlap=CHUNK_OVERLAP,
            )
            if not chunks:
                raise ValueError(f"{doc.file_name}: no quedó texto para indexar.")
            for position, chunk in enumerate(chunks):
                metadata = info | {
                    "section": chunk.section,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                }
                chunk_id = _digest((config, position, metadata, chunk.text, chunk.embedding_text))
                entries.append(IndexedChunk(chunk_id, chunk.text, chunk.embedding_text, metadata))
    return by_config


def _snapshot(prepared: dict[str, list[IndexedChunk]]) -> str:
    return _digest({
        "model": EMBEDDING_MODEL,
        "revision": EMBEDDING_REVISION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "ids": {config: [chunk.id for chunk in chunks] for config, chunks in prepared.items()},
    })


def _write_collection(
    collection: Collection, chunks: list[IndexedChunk], vectors: dict[str, list[float]], batch_size: int
) -> None:
    expected = {chunk.id for chunk in chunks}
    for batch in _batches(chunks, batch_size):
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=[vectors[chunk.embedding_text] for chunk in batch],
        )
    stale = sorted(set(collection.get(include=[])["ids"]) - expected)
    for batch in _batches(stale, batch_size):
        collection.delete(ids=list(batch))
    if collection.count() != len(expected):
        raise RuntimeError(f"La colección {collection.name} no contiene todos los fragmentos esperados.")


def _ready(collection: Collection, snapshot: str, count: int) -> bool:
    metadata = collection.metadata or {}
    return (
        metadata.get("ready") is True
        and metadata.get("snapshot") == snapshot
        and collection.count() == count
    )


def build_index(
    notes_dir: Path = NOTES_DIR,
    index_dir: Path = INDEX_DIR,
    *,
    device: str | None = None,
    batch_size: int = 16,
) -> dict[str, int]:
    """Indexa el corpus completo y elimina los fragmentos que quedaron obsoletos."""
    if batch_size < 1:
        raise ValueError("batch_size debe ser positivo.")
    documents = load_documents(notes_dir)
    if not documents:
        raise ValueError(f"No hay apuntes en {notes_dir}.")
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    with FileLock(index_dir / ".build.lock", timeout=0):
        embeddings = E5Embeddings(device=device, batch_size=batch_size)
        prepared = _prepare(documents, embeddings)
        snapshot = _snapshot(prepared)
        counts = {name: len(prepared[config]) for config, name in COLLECTIONS.items()}
        client = chromadb.PersistentClient(path=str(index_dir))
        existing = {}
        for name in COLLECTIONS.values():
            try:
                existing[name] = client.get_collection(name, embedding_function=None)
            except NotFoundError:
                continue
        if len(existing) == len(COLLECTIONS) and all(
            _ready(collection, snapshot, counts[name]) for name, collection in existing.items()
        ):
            return counts

        print(f"Generando embeddings para {len(documents)} documentos...", flush=True)
        unique_texts = sorted(
            {chunk.embedding_text for chunks in prepared.values() for chunk in chunks},
            key=lambda text: (len(text), text),
        )
        vectors = {}
        for batch in _batches(unique_texts, batch_size):
            vectors.update(zip(batch, embeddings.passages(list(batch)), strict=True))

        # Primero se preparan todos los vectores. Una escritura interrumpida queda
        # marcada como incompleta y se puede repetir con los mismos identificadores.
        metadata = {
            "embedding_model": EMBEDDING_MODEL,
            "embedding_revision": EMBEDDING_REVISION,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "document_count": len(documents),
            "snapshot": snapshot,
            "ready": False,
        }
        collections = {
            name: existing[name] if name in existing else client.create_collection(
                name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}, metadata=metadata
            )
            for name in COLLECTIONS.values()
        }
        for collection in collections.values():
            collection.modify(metadata=metadata)
        for config, name in COLLECTIONS.items():
            _write_collection(collections[name], prepared[config], vectors, batch_size)
        for name, collection in collections.items():
            collection.modify(metadata=metadata | {"ready": True, "chunk_count": counts[name]})
        return counts


class IndexUnavailableError(ValueError):
    """El índice necesita una construcción completa antes de poder consultarlo."""


@contextmanager
def open_index(index_dir: Path = INDEX_DIR) -> Iterator[dict[str, Collection]]:
    """Abre ambas colecciones de una compilación completa mientras protege su lectura."""
    index_dir = Path(index_dir)
    if not index_dir.is_dir():
        raise IndexUnavailableError(f"No existe el índice en {index_dir}. Ejecutá python -m rag.index.")
    with FileLock(index_dir / ".build.lock", timeout=5):
        client = chromadb.PersistentClient(path=str(index_dir))
        collections = {}
        snapshots = set()
        for name in COLLECTIONS.values():
            try:
                collection = client.get_collection(name, embedding_function=None)
            except NotFoundError as exc:
                raise IndexUnavailableError(f"Falta {name}. Ejecutá python -m rag.index.") from exc
            metadata = collection.metadata or {}
            if (
                metadata.get("ready") is not True
                or metadata.get("chunk_count") != collection.count()
                or not metadata.get("snapshot")
                or metadata.get("embedding_revision") != EMBEDDING_REVISION
            ):
                raise IndexUnavailableError(
                    f"{name} está incompleta o desactualizada. Ejecutá python -m rag.index."
                )
            collections[name] = collection
            snapshots.add(metadata["snapshot"])
        if len(snapshots) != 1:
            raise IndexUnavailableError(
                "Las colecciones corresponden a compilaciones distintas. Ejecutá python -m rag.index."
            )
        yield collections


def check_index(index_dir: Path = INDEX_DIR) -> dict[str, int]:
    """Comprueba que ambas colecciones estén completas y sean de la misma compilación."""
    with open_index(index_dir) as collections:
        return {name: collection.count() for name, collection in collections.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-dir", type=Path, default=NOTES_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--device", help="Dispositivo de PyTorch, por ejemplo cpu.")
    parser.add_argument("--batch-size", type=int, default=16, help="Fragmentos por lote de embeddings.")
    parser.add_argument("--check", action="store_true", help="Verifica ambos índices persistidos.")
    args = parser.parse_args()
    try:
        counts = check_index(args.index_dir) if args.check else build_index(
            args.notes_dir, args.index_dir, device=args.device, batch_size=args.batch_size
        )
    except (ValueError, OSError, NotFoundError) as exc:
        parser.exit(1, f"{exc}\n")
    for name, count in counts.items():
        print(f"{name}: {count} fragmentos")


if __name__ == "__main__":
    main()
