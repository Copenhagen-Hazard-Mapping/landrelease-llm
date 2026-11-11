# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading a prose PDF into one normalised text — the reference for every chunk offset.

Each line is normalised (NFKC: ligatures expanded, no-break spaces as spaces; runs of whitespace
collapsed). A word hyphenated at a line end is joined (owner, 2026-10-06): without the hyphen when the
owner's list of words joined without a hyphen names it (`rules/joined_words.json`) or the joined word occurs
elsewhere in the document; with it otherwise, and always when the continuation is capitalised. An apostrophe
belongs to the word before the hyphen (`no-man's-` + `land`). A word followed by a digit is a designation and
joins with its hyphen and no space (`VS-` + `50` → `VS-50`). A dash (double hyphen) or a hyphen after a space
or a digit is never joined. Every decision is kept with its page, for a report. Lines are joined by newlines.
Every character keeps its page, also across a page break inside a joined word; every line keeps its size and
whether it is bold — every visible character bold (owner, 2026-10-06) — for the chunker. Images are counted,
logged per page and skipped. The checksum is taken over the bytes that are parsed.

Running headers and page-number lines are removed before the text is assembled (owner, 2026-09-30);
the page of every remaining character is kept.

Deliberately not here: chunking, masking, anything written. Nothing from the document is logged
but page numbers and counts.
"""

import bisect
import hashlib
import io
import json
import logging
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import pdfplumber

from landrelease_llm import limits
from landrelease_llm.database import ConfigError

logger = logging.getLogger(__name__)

DOCUMENTS_DIR_KEY = "DOCUMENTS_DIR"
#: The characters of the word before a line-end hyphen: it starts with an ASCII letter and goes on with letters and
#: apostrophes (`'`, U+2019), as `[A-Za-z][A-Za-z'\u2019]*` (M-25).
_HYPHEN_LETTERS = frozenset(string.ascii_letters)
_HYPHEN_WORD = _HYPHEN_LETTERS | {"'", "\u2019"}
_WORD = r"[A-Za-z][A-Za-z'’]*"
_WORD_START = re.compile(r"^([a-z]+)")
_CAPITAL_START = re.compile(r"^([A-Z][A-Za-z]*)")
_DIGIT_START = re.compile(r"^(\d[\d.]*\d|\d)")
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
class HyphenDecision:
    page: int
    before: str
    after: str
    rule: str
    result: str


def hyphen_decision(before: str, after: str, vocabulary: set[str], joined_words: set[str]) -> tuple[str, str]:
    """The word a line-end hyphen splits, and the rule that decided it: the owner's list first, then the joined
    word found elsewhere in the document; otherwise the hyphen stays. Both sets hold case-folded words."""
    plain = f"{before}{after}"
    if plain.casefold() in joined_words:
        return plain, "joined-words list"
    if plain.casefold() in vocabulary:
        return plain, "joined word elsewhere"
    return f"{before}-{after}", "hyphen kept"


def load_joined_words() -> list[str]:
    """The owner's list of words joined without a hyphen (Q2, 2026-10-06; its source in `PROVENANCE.md`)."""
    raw = resources.files("landrelease_llm.prose").joinpath("rules", "joined_words.json").read_text(encoding="utf-8")
    return json.loads(raw)


@dataclass(frozen=True)
class ExtractedDocument:
    file_name: str
    sha256: str
    text: str
    lines: list[TextLine]
    page_starts: list[int]
    images: int
    hyphenation: tuple[HyphenDecision, ...] = ()
    note_markers: int = 0  # set by `prose.markers.mark_notes`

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
                bold = all("Bold" in c["fontname"] for c in chars)  # every visible character, A2
                lines.append(_RawLine(text, number, bold, round(float(first["size"]), 1)))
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
    words = rf"{_WORD}(?:-{_WORD})*"
    return {word.casefold() for line in lines for word in re.findall(words, line.text)}


Join = tuple[str, str, str, str]  # before, after, rule, result


def _hyphen_word(text: str, start: int) -> tuple[int, int] | None:
    """Where the word before `text`'s line-end hyphen starts and ends, looked for in `text[start:]`, the last line;
    None when there is none.

    The same as searching `([A-Za-z][A-Za-z'\u2019]*)-$`, `$` matching before a final newline too, but in time
    linear in the last line: the hyphen must be the last character, so the word is scanned backwards from it (M-25).
    """
    hyphen = len(text) - 2 if text.endswith("\n") else len(text) - 1
    if hyphen < start or text[hyphen] != "-":
        return None
    first = hyphen
    while first > start and text[first - 1] in _HYPHEN_WORD:
        first -= 1
    letter = next((i for i in range(first, hyphen) if text[i] in _HYPHEN_LETTERS), None)
    return None if letter is None else (letter, hyphen)


def _hyphen_join(
    text: str, start: int, next_line: str, vocabulary: set[str], joined_words: set[str]
) -> tuple[str, Join] | None:
    """`text` with its line-end hyphen resolved for `next_line`, and the decision; None when there is none. `start`:
    where `text`'s last line starts, the only line the word before the hyphen is looked for in.

    The result ends where `next_line`'s first word starts, so `next_line` is appended unchanged. Only
    a line ending in exactly one hyphen directly after a letter or an apostrophe word is joined: a double
    hyphen (a dash) or a hyphen after a space or a digit never is. A capitalised continuation keeps the
    hyphen (`Yedland-` + `Zedland` → `Yedland-Zedland`, owner, 2026-09-30).
    """
    found = _hyphen_word(text, start)
    if found is None:
        return None
    before = text[found[0] : found[1]]
    capital, word = _CAPITAL_START.match(next_line), _WORD_START.match(next_line)
    if capital:
        return text, (before, capital.group(1), "capitalised continuation", f"{before}-{capital.group(1)}")
    digits = _DIGIT_START.match(next_line)
    if digits:  # a designation such as VS-50 (owner, 2026-10-06)
        return text, (before, digits.group(1), "digit continuation", f"{before}-{digits.group(1)}")
    if not word:
        return None
    joined, rule = hyphen_decision(before, word.group(1), vocabulary, joined_words)
    return text[: found[0]] + joined[: len(joined) - len(word.group(1))], (before, word.group(1), rule, joined)


def _page_starts(first_offsets: Mapping[int, int], pages: int, end: int) -> list[int]:
    """The offset where each page starts; a page without text starts where the next one does."""
    starts, following = [0] * pages, end
    for page in range(pages, 0, -1):
        following = first_offsets.get(page, following)
        starts[page - 1] = following
    return starts


def _assemble(
    lines: list[_RawLine], pages: int, joined_words: set[str]
) -> tuple[str, list[TextLine], list[int], list[HyphenDecision]]:
    """Join the lines into one text, repairing line-end hyphenation; record lines, page starts and decisions."""
    vocabulary = _vocabulary(lines)
    text, out, first_offsets, decisions = "", [], {}, []
    for line in lines:
        resolved = _hyphen_join(text, out[-1].start, line.text, vocabulary, joined_words) if out else None
        joined = None
        if resolved is not None:
            joined, (before, after, rule, result) = resolved
            decisions.append(HyphenDecision(out[-1].page, before, after, rule, result))
        text = joined if joined is not None else (text + "\n" if out else text)
        first_offsets.setdefault(line.page, len(text))
        text += line.text
        if joined is None:
            out.append(TextLine(len(text) - len(line.text), len(text), line.page, line.bold, line.size))
        else:
            last = out[-1]
            out[-1] = TextLine(last.start, len(text), last.page, last.bold, last.size)
    return text, out, _page_starts(first_offsets, pages, len(text)), decisions


def read_pdf(path: Path, joined_words: Collection[str] = ()) -> ExtractedDocument:
    """The PDF at `path` as one normalised text with its lines, page starts, image count and hyphen decisions;
    `joined_words` is the owner's list of words joined without a hyphen."""
    limits.refuse_large(path, limits.PDF_MAX_BYTES)
    data = path.read_bytes()
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        lines, images = _raw_lines(pdf, path.name)
        pages = len(pdf.pages)
    lines = _drop_running_lines(lines, path.name)
    text, text_lines, page_starts, decisions = _assemble(lines, pages, {w.casefold() for w in joined_words})
    checksum = hashlib.sha256(data).hexdigest()
    return ExtractedDocument(path.name, checksum, text, text_lines, page_starts, images, tuple(decisions))
