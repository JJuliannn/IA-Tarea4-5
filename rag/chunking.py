"""Token windows with source page ranges and separate embedding text."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from rag.preprocess import Section, normalize_text


@dataclass(frozen=True, slots=True)
class Chunk:
    section: str
    page_start: int
    page_end: int
    text: str
    embedding_text: str


@dataclass(frozen=True, slots=True)
class _PageSpan:
    section: str
    number: int
    start: int
    end: int


def _join_pages(sections: Sequence[Section]) -> tuple[str, list[_PageSpan]]:
    parts = []
    spans = []
    position = 0
    for section in sections:
        for page in section.pages:
            content = page.text.strip()
            if not content:
                continue
            if parts:
                position += 2
            start = position + page.text.index(content)
            spans.append(_PageSpan(section.title, page.number, start, start + len(content)))
            parts.append(page.text)
            position += len(page.text)
    return "\n\n".join(parts), spans


def _token_boundaries(
    text: str, offsets: Sequence[tuple[int, int]]
) -> tuple[list[int], list[int]]:
    token_starts = [0]
    char_starts = [0]
    group_end = 0
    for token, (start, end) in enumerate(offsets):
        if start == end:
            continue
        # Unicode characters can account for several tokens with overlapping offsets.
        if group_end and start >= group_end:
            token_starts.append(token)
            char_starts.append(start)
        group_end = max(group_end, end)
    token_starts.append(len(offsets))
    char_starts.append(len(text))
    return token_starts, char_starts


def _chunk_unit(
    sections: Sequence[Section],
    token_offsets: Callable[[str], Sequence[tuple[int, int]]],
    size: int,
    overlap: int,
) -> Iterator[Chunk]:
    text, spans = _join_pages(sections)
    if not spans:
        return

    token_starts, char_starts = _token_boundaries(text, token_offsets(text))
    last = len(token_starts) - 1
    start = 0
    covered = 0
    while start < last:
        end = bisect_right(token_starts, token_starts[start] + size, lo=start + 1) - 1
        end = max(end, start + 1)
        char_start = char_starts[start]
        while end > covered:
            char_end = char_starts[end]
            raw = text[char_start:char_end]
            normalized = normalize_text(raw)
            if not normalized or len(token_offsets(normalized)) <= size:
                break
            end -= 1
        if end <= covered:
            if start == covered:
                raise ValueError("La unidad mínima del tokenizador excede el tamaño del fragmento.")
            start += 1
            continue

        if normalized:
            first_page = spans[bisect_right(spans, char_start, key=lambda span: span.end)]
            last_page = spans[bisect_left(spans, char_end, key=lambda span: span.start) - 1]
            yield Chunk(first_page.section, first_page.number, last_page.number, raw, normalized)

        if end == last:
            break
        covered = end
        start = bisect_left(
            token_starts, token_starts[end] - overlap, lo=start + 1, hi=end + 1
        )


def chunk_sections(
    sections: Sequence[Section],
    *,
    config: str,
    token_offsets: Callable[[str], Sequence[tuple[int, int]]],
    size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """Make windows over a document (A) or within each of its sections (B)."""
    if config not in ("A", "B"):
        raise ValueError("La configuración debe ser A o B.")
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Se requieren enteros con 0 <= overlap < size.")

    if config == "A":
        return list(_chunk_unit(sections, token_offsets, size, overlap))
    return [
        chunk
        for section in sections
        for chunk in _chunk_unit((section,), token_offsets, size, overlap)
    ]
