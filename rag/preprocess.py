"""Limpieza estructural de los apuntes y normalización para la búsqueda."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rag.ingest import Document, Page


@dataclass(frozen=True, slots=True)
class Section:
    title: str
    pages: tuple[Page, ...]


_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)(?:\s+#+)?$")
_SUMMARY_HEADING = re.compile(r"^(Resumen|Abstract)(?:\s*[—–:.-].*)?$", re.I)
_IEEE_HEADING = re.compile(r"^[IVXLCDM]+(?:[-–—][A-Z])?\.\s+(.+)$")
_LETTER_HEADING = re.compile(r"^[A-Z]\.\s+(.+)$")
_NUMBERED_HEADING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})+\.?|\d{1,2}[.)])\s+(.+)$")
_NAMED_HEADING = re.compile(
    r"^(?:introducción|conclusiones?|referencias|bibliografía|agradecimientos|anexos?)\.?$",
    re.I,
)
_PAGE_LABEL = re.compile(r"^(?:página|pagina|page)\s*:?\s*\d+(?:\s*(?:de|of|/)\s*\d+)?$", re.I)
_EMAIL = r"[\w.+-]+@[\w.-]+\.[a-z]{2,}"
_CONTACT = re.compile(
    rf"^(?:(?:correo(?:\s+electrónico)?|e-?mail|contacto)\s*[:：]?\s*)?<?{_EMAIL}>?$"
    rf"|^(?:carn[eé](?:t)?|identificación estudiantil|student\s+id)\s*[:#-]?\s*\d[\d-]{{3,}}$",
    re.I,
)
_FRONT_MATTER = re.compile(
    r"^(?:apuntes?\b|resumen de clase\b|(?:instituto\s+)?tecnol[oó]gico de costa rica\b|"
    r"(?:universidad|escuela de|facultad de|profesor[a]?|estudiantes?|autores?)\s|"
    r"(?:clase(?: del?)?\s+)?\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|IC[- ]?\d{4}\b)",
    re.I,
)
_BODY_START = re.compile(
    r"^(?:fig(?:ura)?\.?|tabla|cuadro)\s+[\dIVXLCDM]+[.:\s]|^[•▪●]\s*|^[-*+]\s+|"
    r"^(?:en (?:la|el|los|las|esta|este)|la pregunta|se (?:puede|debe|explica|observa))\b",
    re.I,
)
_NAME_PARTICLE = frozenset({"de", "del", "la", "las", "los", "y"})
_TEX_ACCENT = re.compile(r"(?:(?P<word>[^\W\d_]+)(?P<space>[^\S\r\n]+))?´(?P<vowel>[aeiouıAEIOU])")
_SPANISH_WORDS = frozenset(
    "a al ante bajo con contra de del desde el ella en entre es esta este fue ha hasta la las "
    "le lo los más o para pero por que se sin sobre su sus tras un una y".split()
)
_LIGATURES = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
    "\u00ad": None, "\u200b": " ", "\ufeff": None,
})


def _restore_accent(match: re.Match[str]) -> str:
    word = match["word"] or ""
    space = match["space"] or ""
    vowel = match["vowel"].replace("ı", "i")
    if word.casefold() not in _SPANISH_WORDS and (vowel.islower() or word.isupper()):
        space = ""
    return word + space + vowel + "\u0301"


def normalize_text(text: str) -> str:
    """Prepara texto para buscar sin alterar la cita ni los símbolos matemáticos."""
    text = _TEX_ACCENT.sub(_restore_accent, text.translate(_LIGATURES))
    text = "".join(c for c in text if c.isspace() or unicodedata.category(c) != "Cc")
    return " ".join(unicodedata.normalize("NFC", text).split())


def _heading(line: str, markdown: bool) -> str | None:
    text = normalize_text(line)
    if match := _MARKDOWN_HEADING.fullmatch(text):
        return match[1]
    if match := _SUMMARY_HEADING.fullmatch(text):
        return match[1]
    if _NAMED_HEADING.fullmatch(text) or _IEEE_HEADING.fullmatch(text):
        return text
    if not markdown and (match := _LETTER_HEADING.fullmatch(text) or _NUMBERED_HEADING.fullmatch(text)):
        title = match[1]
        if len(title) <= 100 and (title[0].isupper() or title.startswith(("¿", "¡"))) and not title.endswith("."):
            return text
    return None


def _margin_indexes(lines: list[str]) -> tuple[list[int], list[int]]:
    visible = [index for index, line in enumerate(lines) if line.strip()]
    width = min(2, (len(visible) - 1) // 2)
    return (visible[:width], visible[-width:]) if width > 0 else ([], [])


def _clean_margins(document: Document, markdown: bool) -> list[tuple[int, list[str]]]:
    pages = [(page.number, page.text.splitlines(keepends=True)) for page in document.pages]
    observations: Counter[tuple[str, str]] = Counter()
    body_lines: set[str] = set()
    margins = []
    for _, lines in pages:
        top, bottom = _margin_indexes(lines)
        margins.append((top, bottom))
        for side, indexes in (("top", top), ("bottom", bottom)):
            observations.update({(side, normalize_text(lines[index])) for index in indexes})
        margin_indexes = set(top + bottom)
        body_lines.update(normalize_text(line) for index, line in enumerate(lines) if index not in margin_indexes)

    cleaned = []
    for (number, lines), (top, bottom) in zip(pages, margins):
        remove = set()
        for side, indexes in (("top", top), ("bottom", bottom)):
            for index in indexes:
                key = normalize_text(lines[index])
                if observations[side, key] >= 2 and key not in body_lines and not key.isdecimal():
                    if _heading(lines[index], markdown) is None:
                        remove.add(index)
        visible = [index for index, line in enumerate(lines) if index not in remove and line.strip()]
        if visible:
            for index in {visible[0], visible[-1]}:
                label = normalize_text(lines[index])
                if _PAGE_LABEL.fullmatch(label) or (len(visible) > 1 and label == str(number)):
                    remove.add(index)
        cleaned.append((number, [line for index, line in enumerate(lines) if index not in remove]))
    return cleaned


def _without_front_matter(
    lines: list[str], authors: str, markdown: bool, has_later_heading: bool
) -> list[str]:
    heading = next((i for i, line in enumerate(lines) if _heading(line, markdown)), len(lines))
    leading = lines[:heading]
    heading_on_page = heading < len(lines) and not _MARKDOWN_HEADING.fullmatch(normalize_text(lines[heading]))
    if leading and not markdown and (heading_on_page or has_later_heading):
        first_content = next(
            (
                i for i, line in enumerate(leading)
                if _BODY_START.match(normalize_text(line))
                or (len(line.split()) >= 7 and line.rstrip().endswith((".", "?", "!")))
            ),
            heading,
        )
        authors = normalize_text(authors).casefold()
        title_block = [normalize_text(line) for line in leading[:first_content] if line.strip()]
        has_metadata = any(
            _FRONT_MATTER.match(line)
            or _CONTACT.fullmatch(line)
            or (authors and len(line) > 4 and line.casefold() in authors)
            for line in title_block
        )
        short_cover = 1 < len(title_block) <= 3 and any(
            2 <= len(words) <= 6
            and all(word in _NAME_PARTICLE or (word.isalpha() and word.istitle()) for word in words)
            for words in map(str.split, title_block[1:])
        )
        if has_metadata or (heading_on_page and short_cover):
            leading = lines[first_content:heading]
    return [line for line in leading if not _CONTACT.fullmatch(normalize_text(line))] + lines[heading:]


def preprocess(document: Document) -> list[Section]:
    """Detecta secciones y conserva cada pasaje con su página original."""
    markdown = document.file_name.lower().endswith((".md", ".markdown"))
    pages = _clean_margins(document, markdown)
    for index, (number, lines) in enumerate(pages):
        if any(line.strip() for line in lines):
            has_later_heading = not markdown and not any(_heading(line, markdown) for line in lines) and any(
                _heading(line, markdown) for _, later_lines in pages[index + 1:] for line in later_lines
            )
            pages[index] = number, _without_front_matter(lines, document.authors, markdown, has_later_heading)
            break

    sections: list[Section] = []
    title = document.section or "Sin sección"
    section_pages: list[Page] = []
    for number, lines in pages:
        start = 0
        for index, line in enumerate(lines):
            heading = _heading(line, markdown)
            if heading is None or heading == title:
                continue
            fragment = "".join(lines[start:index]).strip("\r\n")
            if fragment.strip():
                section_pages.append(Page(number, fragment))
            if section_pages:
                sections.append(Section(title, tuple(section_pages)))
            title, section_pages = heading, []
            start = index
        fragment = "".join(lines[start:]).strip("\r\n")
        if fragment.strip():
            section_pages.append(Page(number, fragment))
    if section_pages:
        sections.append(Section(title, tuple(section_pages)))
    return sections
