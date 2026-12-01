"""Regresiones de fechas, evidencia original y fronteras de segmentación."""

import re

from docx import Document as open_docx

from rag.chunking import chunk_sections
from rag.ingest import Document, Page, load_documents
from rag.preprocess import Section, preprocess


def test_catalog_date_takes_precedence_over_swapped_filename(tmp_path):
    filename = "15_SEMANA_AI_20261211_3.md"
    (tmp_path / filename).write_text("# Agentes\nContenido.", encoding="utf-8")
    (tmp_path / "metadata.csv").write_text(
        f"file_name,authors,date,topic,week\n{filename},Ana,2026-11-12,RAG,15\n",
        encoding="utf-8",
    )

    document, = load_documents(tmp_path)
    assert (document.file_name, document.date, document.week) == (filename, "2026-11-12", 15)
    assert (document.authors, document.topic) == ("Ana", "RAG")


def test_docx_preserves_headings_and_author(tmp_path):
    doc = open_docx()
    doc.core_properties.author = "Ana"
    doc.add_heading("Redes neuronales", level=1)
    doc.add_paragraph("Texto del apunte.")
    doc.save(tmp_path / "clase.docx")

    document, = load_documents(tmp_path)
    section, = preprocess(document)
    assert document.authors == "Ana"
    assert section.title == "Redes neuronales"
    assert section.pages == (Page(1, "# Redes neuronales\nTexto del apunte."),)


def test_page_noise_is_removed_and_the_quote_stays_unchanged():
    text = "I. REGRESI ´ON\nLa regresi\u006f\u0301n usa el si\ufb01jo.\n"
    document = Document("apunte.pdf", (
        Page(1, "IC6200\n" + text + "1"),
        Page(2, "IC6200\nII. REDES\nTexto de la segunda página.\n2"),
    ))
    sections = preprocess(document)
    assert [section.title for section in sections] == ["I. REGRESIÓN", "II. REDES"]
    assert sections[0].pages == (Page(1, text.rstrip()),)
    assert sections[1].pages == (Page(2, "II. REDES\nTexto de la segunda página."),)


def _word_offsets(text):
    return [match.span() for match in re.finditer(r"\S+", text)]


def test_fixed_windows_cross_sections_but_structural_windows_do_not():
    sections = [
        Section("A", (Page(1, "uno dos tres"),)),
        Section("B", (Page(2, "cuatro cinco seis"),)),
    ]
    fixed = chunk_sections(sections, config="A", token_offsets=_word_offsets, size=4, overlap=1)
    structural = chunk_sections(sections, config="B", token_offsets=_word_offsets, size=4, overlap=1)

    assert [chunk.embedding_text for chunk in fixed] == ["uno dos tres cuatro", "cuatro cinco seis"]
    assert (fixed[0].page_start, fixed[0].page_end) == (1, 2)
    assert [chunk.embedding_text for chunk in structural] == ["uno dos tres", "cuatro cinco seis"]
    assert [(chunk.section, chunk.page_start, chunk.page_end) for chunk in structural] == [
        ("A", 1, 1), ("B", 2, 2),
    ]
