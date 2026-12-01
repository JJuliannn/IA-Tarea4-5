"""Lectura del corpus y asociación de metadatos de cada documento."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from docx import Document as open_docx
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from common.config import ROOT_DIR

NOTES_DIR = ROOT_DIR / "data" / "apuntes"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md"}
_NOTE_NAME = re.compile(r"(\d+)_semana_ai_(\d{8})(?:_\d+)?", re.IGNORECASE)
_CLASS_DATE = re.compile(
    r"\bclase(?:\s+del?)?\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2}|\d{4})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True, slots=True)
class Document:
    file_name: str
    pages: tuple[Page, ...]
    authors: str = ""
    date: str = ""
    topic: str = ""
    week: int | None = None
    section: str = ""
    date_note: str = ""


def _catalog(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}

    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "file_name" not in reader.fieldnames:
            raise ValueError(f"{path}: falta la columna file_name.")
        for row in reader:
            if None in row:
                raise ValueError(f"{path}:{reader.line_num}: sobran columnas.")
            fields = {key: (value or "").strip() for key, value in row.items()}
            name = fields["file_name"].casefold()
            if not name or name in records:
                raise ValueError(f"{path}:{reader.line_num}: file_name vacío o repetido.")
            records[name] = fields
    return records


def _read_pdf(path: Path) -> tuple[tuple[Page, ...], str, str]:
    with path.open("rb") as stream:
        reader = PdfReader(stream)
        pages = tuple(Page(number, page.extract_text() or "") for number, page in enumerate(reader.pages, 1))
        metadata = reader.metadata
        if metadata is None:
            return pages, "", ""
        return pages, (metadata.author or "").strip(), (metadata.subject or metadata.title or "").strip()


def _read_docx(path: Path) -> tuple[tuple[Page, ...], str, str]:
    doc = open_docx(path)
    blocks = []
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            heading = re.fullmatch(r"Heading ([1-6])", item.style.name)
            blocks.append(f"{'#' * int(heading[1])} {item.text}" if heading else item.text)
        else:
            blocks.extend(" | ".join(cell.text for cell in row.cells) for row in item.rows)
    metadata = doc.core_properties
    return (Page(1, "\n".join(blocks)),), metadata.author.strip(), (metadata.subject or metadata.title).strip()


def _read_markdown(path: Path) -> tuple[tuple[Page, ...], str, str]:
    text = path.read_text(encoding="utf-8-sig")
    title = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return (Page(1, text),), "", title[1].strip() if title else ""


def _date_parts(year: int, month: int, day: int) -> str:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return ""


def _inferred_date(pages: tuple[Page, ...], file_date: str) -> str:
    if pages and (match := _CLASS_DATE.search(pages[0].text[:600])):
        day, month, year = map(int, match.groups())
        if class_date := _date_parts(year + 2000 if year < 100 else year, month, day):
            return class_date
    if file_date:
        year, month, day = int(file_date[:4]), int(file_date[4:6]), int(file_date[6:])
        return _date_parts(year, month, day) or _date_parts(year, day, month)
    return ""


def _read_document(path: Path, metadata: dict[str, str]) -> Document:
    readers = {".pdf": _read_pdf, ".docx": _read_docx, ".md": _read_markdown}
    pages, authors, topic = readers[path.suffix.lower()](path)
    file_match = _NOTE_NAME.fullmatch(path.stem)
    week_text = metadata.get("week") or (file_match[1] if file_match else "")
    week = int(week_text) if week_text else None
    if week is not None and week < 1:
        raise ValueError("La semana debe ser un entero positivo.")
    document_date = metadata.get("date") or _inferred_date(pages, file_match[2] if file_match else "")
    if document_date:
        document_date = date.fromisoformat(document_date).isoformat()
    return Document(
        file_name=path.name,
        pages=pages,
        authors=metadata.get("authors") or authors,
        date=document_date,
        topic=metadata.get("topic") or topic,
        week=week,
        section=metadata.get("section", ""),
        date_note=metadata.get("date_note", ""),
    )


def load_documents(folder: Path = NOTES_DIR) -> list[Document]:
    """Lee PDF, DOCX y Markdown. El catálogo prevalece sobre los metadatos inferidos."""
    folder = Path(folder)
    metadata = _catalog(folder / "metadata.csv")
    documents = []
    for path in sorted(folder.iterdir(), key=lambda entry: entry.name.casefold()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            documents.append(_read_document(path, metadata.get(path.name.casefold(), {})))
        except Exception as exc:
            raise ValueError(f"No se pudo leer {path.name}: {exc}") from exc
    return documents
