# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading a prose PDF into one normalised text — the reference for every chunk offset.

Each line is normalised (NFKC: ligatures expanded, no-break spaces as spaces; runs of whitespace
collapsed); a word hyphenated at a line end is joined — without the hyphen when the joined word
occurs elsewhere in the document or neither form does, with it when the hyphenated word occurs
elsewhere or the continuation is capitalised; a dash (double hyphen) or a hyphen after a space or a
digit is never joined. Lines are joined by newlines. Every character keeps its page, also across a page break
inside a joined word; every line keeps its font weight and size for the chunker. Images are
counted, logged per page and skipped. The checksum is taken over the bytes that are parsed.

Running headers and page-number lines are removed before the text is assembled (owner, 2026-09-30);
the page of every remaining character is kept.

Deliberately not here: chunking, masking, anything written. Nothing from the document is logged
but page numbers and counts.
"""

import bisect
import hashlib
import io
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from landrelease_llm.database import ConfigError

logger = logging.getLogger(__name__)

DOCUMENTS_DIR_KEY = "DOCUMENTS_DIR"
_HYPHEN_END = re.compile(r"([A-Za-z]+)-$")
_WORD_START = re.compile(r"^([a-z]+)")
_CAPITAL_START = re.compile(r"^[A-Z]")
_PAGE_NUMBER = re.compile(r"^\d{1,3}$")


@dataclass(frozen=True)
class TextLine:
    start: int
    end: int
    page: int
    bold: bool
    size: float

    def text(self, document_text: str) -> str:
        return document_text[self.start : self.end]


@dataclass(frozen=True)
class ExtractedDocument:
    file_name: str
    sha256: str
    text: str
    lines: list[TextLine]
    page_starts: list[int]
    images: int

    def page_of(self, offset: int) -> int:
        """The 1-based page of the character at `offset`."""
        return bisect.bisect_right(self.page_starts, offset)


@dataclass
class _RawLine:
    text: str
    page: int
    bold: bool
    size: float


def documents_dir(env: Mapping[str, str]) -> Path:
    """The directory of the prose documents, from `.env`; refused if the key is absent."""
    value = env.get(DOCUMENTS_DIR_KEY)
    if not value:
        raise ConfigError(f"{DOCUMENTS_DIR_KEY} is not set in .env; name the directory of the prose documents")
    return Path(value).expanduser()


def normalise_line(text: str) -> str:
    """NFKC (ligatures, no-break spaces), whitespace runs collapsed, ends stripped; quotes kept."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _raw_lines(pdf: pdfplumber.PDF, file_name: str) -> tuple[list[_RawLine], int]:
    lines, images = [], 0
    for number, page in enumerate(pdf.pages, start=1):
        if page.images:
            images += len(page.images)
            logger.info(
                "%s page %d: %d image%s skipped",
                file_name,
                number,
                len(page.images),
                "" if len(page.images) == 1 else "s",
            )
        for line in page.extract_text_lines(return_chars=True):
            text = normalise_line(line["text"])
            chars = [c for c in line["chars"] if c["text"].strip()]
            if text and chars:
                first = chars[0]
                lines.append(_RawLine(text, number, "Bold" in first["fontname"], round(float(first["size"]), 1)))
    return lines, images


def _drop_running_lines(lines: list[_RawLine], file_name: str) -> list[_RawLine]:
    """Without running headers and page numbers (owner, 2026-09-30).

    A running header is a line at the very top of a page — every line above it on that page a header
    too — whose text starts at least two pages and at least half of them. A page number is a bare
    number of up to three digits as a page's last line. Each removed line is counted, not logged.
    """
    pages: dict[int, list[int]] = {}
    for index, line in enumerate(lines):
        pages.setdefault(line.page, []).append(index)
    tops = Counter(text for idx in pages.values() for text in {lines[i].text for i in idx[:3]})
    repeated = {text for text, n in tops.items() if n >= 2 and n >= len(pages) / 2}
    drop = set()
    for idx in pages.values():
        for i in idx:
            if lines[i].text not in repeated:
                break
            drop.add(i)
        if _PAGE_NUMBER.match(lines[idx[-1]].text):
            drop.add(idx[-1])
    if drop:
        logger.info("%s: %d running-header and page-number lines removed", file_name, len(drop))
    return [line for i, line in enumerate(lines) if i not in drop]


def _vocabulary(lines: list[_RawLine]) -> set[str]:
    return {word.casefold() for line in lines for word in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", line.text)}


def _joined(before: str, after: str, vocabulary: set[str]) -> str:
    """The word a line-end hyphen splits, joined with or without its hyphen."""
    plain, hyphenated = f"{before}{after}", f"{before}-{after}"
    if plain.casefold() not in vocabulary and hyphenated.casefold() in vocabulary:
        return hyphenated
    return plain


def _hyphen_join(text: str, next_line: str, vocabulary: set[str]) -> str | None:
    """`text` with its line-end hyphen resolved for `next_line`, or None when there is none to resolve.

    The result ends where `next_line`'s first word starts, so `next_line` is appended unchanged. Only
    a line ending in exactly one hyphen directly after a letter is joined: a double hyphen (a dash)
    or a hyphen after a space or a digit never is. A capitalised continuation keeps the hyphen
    (`Iran-` + `PLACE` → `Iran-PLACE`, owner, 2026-09-30).
    """
    hyphen, start = _HYPHEN_END.search(text), _WORD_START.match(next_line)
    if hyphen and _CAPITAL_START.match(next_line):
        return text
    if not (hyphen and start):
        return None
    joined = _joined(hyphen.group(1), start.group(1), vocabulary)
    return text[: hyphen.start()] + joined[: len(joined) - len(start.group(1))]


def _page_starts(first_offsets: Mapping[int, int], pages: int, end: int) -> list[int]:
    """The offset where each page starts; a page without text starts where the next one does."""
    starts, following = [0] * pages, end
    for page in range(pages, 0, -1):
        following = first_offsets.get(page, following)
        starts[page - 1] = following
    return starts


def _assemble(lines: list[_RawLine], pages: int) -> tuple[str, list[TextLine], list[int]]:
    """Join the lines into one text, repairing line-end hyphenation; record lines and page starts."""
    vocabulary = _vocabulary(lines)
    text, out, first_offsets = "", [], {}
    for line in lines:
        joined = _hyphen_join(text, line.text, vocabulary) if out else None
        text = joined if joined is not None else (text + "\n" if out else text)
        first_offsets.setdefault(line.page, len(text))
        text += line.text
        if joined is None:
            out.append(TextLine(len(text) - len(line.text), len(text), line.page, line.bold, line.size))
        else:
            last = out[-1]
            out[-1] = TextLine(last.start, len(text), last.page, last.bold, last.size)
    return text, out, _page_starts(first_offsets, pages, len(text))


def read_pdf(path: Path) -> ExtractedDocument:
    """The PDF at `path` as one normalised text with its lines, page starts and image count."""
    data = path.read_bytes()
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        lines, images = _raw_lines(pdf, path.name)
        pages = len(pdf.pages)
    lines = _drop_running_lines(lines, path.name)
    text, text_lines, page_starts = _assemble(lines, pages)
    return ExtractedDocument(path.name, hashlib.sha256(data).hexdigest(), text, text_lines, page_starts, images)
