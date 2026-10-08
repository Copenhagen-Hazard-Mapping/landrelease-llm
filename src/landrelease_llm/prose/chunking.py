# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Chunking an extracted document into units along its structure, and units into chunks under a limit.

Three kinds of structure, chosen by the document's rule (owner, 2026-09-29/30):
- `numbered` (IMAS 07.11): a unit per numbered clause; `heading_path` is the chain of clauses.
- `glossary` (IMAS 04.10): a unit per term, from a headword — a run of bold lines at a headword size — to the
  next run or letter heading (`[ W ]`, a marker in no unit); an abbreviation line in the run stays in
  the term's text, not in its headword. Then Annex A, numbered, `heading_path` starting with its heading;
  then the amendment record as one unit, cut at its amendment numbers in sequence.
- `report` (REMOVED): chapters found by numbering sequence — a bold line at the chapter size starting with the next
  expected number, any characters after it, a title wrapped onto one bold line in capitals — and the numbered
  items of one chapter the same way, under it (owner, 2026-10-07); a report whose chapters or items do not count
  1 … the expected number is refused (`StructureError`), naming the missing number. Governorate sections as
  headings; a minefield entry from its name — the line before its marker (`Ref:`), with the bold lines at that
  size above it when the name wraps (owner, 2026-10-06), never a heading line — to the next entry or heading. An
  entry's chunks carry its header in `context` (name, section, the `Area` line) and its name last in
  `heading_path`, so P5 can reassemble it. The notes follow the last heading: one unit per note, a note starting
  only at the next expected number (`note <n>` last in `heading_path`); missing numbers are logged, never guessed.

A unit whose text is only its heading is no chunk of its own: its text goes to the start of the next unit when that
unit lies under it and is no entry, and the next unit keeps its own heading path (owner, 2026-10-07).

A unit over the limit is split — an entry at its field labels first — then at sentence boundaries, then
at whitespace; the pieces are packed back together up to the limit. Every chunk is a span of the
extracted text (`char_start`, `char_end`), trimmed of whitespace, so its offsets recover it. Tokens are
counted by the function passed in (the BGE-M3 tokenizer in real runs), on the text as stored — masked
where masking spans are given.

Deliberately not here: linking note markers to notes (P3 does not), masking, storing.
"""

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

from landrelease_llm.prose.masking import masked_content
from landrelease_llm.prose.reader import ExtractedDocument, TextLine

logger = logging.getLogger(__name__)

Counter = Callable[[str], int]
Measure = Callable[[int, int], int]  # tokens of the text between two offsets, as stored
Span = tuple[int, int]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_WORD = re.compile(r"\S+\s*")


@dataclass(frozen=True)
class Chunk:
    seq: int
    char_start: int
    char_end: int
    heading_path: tuple[str, ...]
    page_from: int
    page_to: int
    context: str | None
    token_count: int

    def content(self, text: str) -> str:
        return text[self.char_start : self.char_end]


@dataclass
class _Unit:
    start: int
    end: int
    heading_path: tuple[str, ...]
    context: str | None = None
    cuts: list[int] = field(default_factory=list)


def _trim(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _pieces(text: str, span: Span, pattern: re.Pattern[str]) -> list[Span]:
    """`span` cut after every match of `pattern` (sentence ends) or at every match (words)."""
    start, end = span
    if pattern is _WORD:
        return [(start + m.start(), start + m.end()) for m in pattern.finditer(text[start:end])]
    cuts = [start + m.start() for m in pattern.finditer(text[start:end])]
    edges = [start, *cuts, end]
    return [(a, b) for a, b in pairwise(edges) if a < b]


def _fine(text: str, span: Span, measure: Measure, limit: int) -> list[Span]:
    """`span` itself if it fits; otherwise its sentences, each further cut into words if it does not."""
    if measure(*span) <= limit:
        return [span]
    sentences = _pieces(text, span, _SENTENCE_END)
    if len(sentences) > 1:
        return [piece for sentence in sentences for piece in _fine(text, sentence, measure, limit)]
    return _pieces(text, span, _WORD)


def _pack(spans: list[Span], measure: Measure, limit: int) -> list[Span]:
    """Consecutive spans merged while the merged text stays within the limit."""
    packed: list[Span] = []
    for span in spans:
        if packed and measure(packed[-1][0], span[1]) <= limit:
            packed[-1] = (packed[-1][0], span[1])
        else:
            packed.append(span)
    return packed


def _split(text: str, unit: _Unit, measure: Measure, limit: int) -> list[Span]:
    whole = _trim(text, unit.start, unit.end)
    if whole[0] == whole[1]:
        return []
    if measure(*whole) <= limit:
        return [whole]
    edges = [unit.start, *[c for c in unit.cuts if unit.start < c < unit.end], unit.end]
    spans = [piece for a, b in pairwise(edges) for piece in _fine(text, (a, b), measure, limit)]
    trimmed = [_trim(text, a, b) for a, b in _pack(spans, measure, limit)]
    return [span for span in trimmed if span[0] < span[1]]


def _line_texts(document: ExtractedDocument) -> list[str]:
    return [line.text(document.text) for line in document.lines]


def _offset(document: ExtractedDocument, index: int) -> int:
    """Where line `index` starts; the end of the text past the last line."""
    return document.lines[index].start if index < len(document.lines) else len(document.text)


def _sequence(texts: list[str], first: int, end: int, number: int = 1) -> list[tuple[int, int]]:
    """(line index, number) of lines `first`..`end` starting "<n> <text>", n counting up from `number`.

    Only the next expected number starts an item, so lines inside an item that begin with other
    digits (dates, a log) never do.
    """
    found = []
    for i in range(first, end):
        if re.match(rf"^{number}\s+\S", texts[i]):
            found.append((i, number))
            number += 1
    return found


def _clause_starts(
    document: ExtractedDocument, rule: Mapping[str, Any], first: int, end: int
) -> list[tuple[int, str, str]]:
    """(line index, clause number, heading) of every clause line among lines `first`..`end`.

    A top-level number below `top_level_min_size` (a table-of-contents line, a page number) is no
    clause, and no subclause counts before the first top-level clause (a table of contents lists
    subclauses too). A number alone on its line takes the next line as its heading.
    """
    pattern, lines, texts = re.compile(rule["clause_pattern"]), document.lines, _line_texts(document)
    starts = []
    for i in range(first, end):
        m = pattern.match(texts[i])
        top_level = m is not None and "." not in m.group(1)
        if not m or (top_level and lines[i].size < rule.get("top_level_min_size", 0)) or (not top_level and not starts):
            continue
        alone = texts[i].rstrip(".") == m.group(1)
        starts.append((i, m.group(1), f"{m.group(1)} {texts[i + 1]}" if alone and i + 1 < end else texts[i]))
    return starts


def _numbered_range(
    document: ExtractedDocument, rule: Mapping[str, Any], span: tuple[int, int], prefix: tuple[str, ...]
) -> list[_Unit]:
    """Units for lines `span` (first, past-last): what precedes the first clause, then one per clause,
    each `heading_path` the prefix and the chain of clauses."""
    first, end = span
    starts = _clause_starts(document, rule, first, end)
    units = [_Unit(_offset(document, first), _offset(document, starts[0][0] if starts else end), prefix)]
    chain: list[tuple[str, str]] = []
    for n, (index, number, heading) in enumerate(starts):
        while chain and not number.startswith(chain[-1][0] + "."):
            chain.pop()
        chain.append((number, heading))
        following = starts[n + 1][0] if n + 1 < len(starts) else end
        units.append(_Unit(_offset(document, index), _offset(document, following), (*prefix, *(h for _, h in chain))))
    return units


def _numbered_units(document: ExtractedDocument, rule: Mapping[str, Any]) -> list[_Unit]:
    units = _numbered_range(document, rule, (0, len(document.lines)), ())
    units[0].heading_path = (rule["front_matter"],)
    return units


def _is_headword(line: TextLine, text: str, rule: Mapping[str, Any]) -> bool:
    """Bold at a headword size, and not ending in a full stop: IMAS 04.10 Annex A, 5.2 sets terms without
    punctuation, so a bold line ending in a full stop is a definition's end (owner, 2026-10-06)."""
    return line.bold and line.size in rule["headword_sizes"] and not text.rstrip().endswith(".")


def _heading_index(document: ExtractedDocument, spec: Mapping[str, Any] | None) -> int | None:
    """The first line matching `spec`'s pattern at `spec`'s minimum size, if any."""
    if not spec:
        return None
    pattern, texts = re.compile(spec["pattern"]), _line_texts(document)
    return next(
        (i for i, line in enumerate(document.lines) if pattern.match(texts[i]) and line.size >= spec["min_size"]),
        None,
    )


def _term_units(document: ExtractedDocument, rule: Mapping[str, Any], end: int) -> list[_Unit]:
    """Front matter and one unit per term among lines 0..`end`: a term from its headword run to the next
    run or letter heading. Letter headings are markers, in no unit; abbreviation lines in a run stay in
    the term's text but not in its headword. When the rule has letter headings, everything before the first
    is front matter (owner, 2026-10-06: `Foreword` is no term)."""
    lines, texts = document.lines, _line_texts(document)
    letter = re.compile(rule.get("letter_pattern", r"(?!)"))
    abbreviation = re.compile(rule.get("abbreviation_pattern", r"(?!)"))

    def _headword_at(i: int) -> bool:
        return _is_headword(lines[i], texts[i], rule)

    first_letter = next((i for i in range(end) if letter.match(texts[i])), 0)
    marks = [
        i
        for i in range(first_letter, end)
        if letter.match(texts[i]) or (_headword_at(i) and not (i and _headword_at(i - 1)))
    ]
    units = [_Unit(0, _offset(document, marks[0] if marks else end), (rule["front_matter"],))]
    for n, first in enumerate(marks):
        if letter.match(texts[first]):
            continue
        last = first
        while last + 1 < end and _headword_at(last + 1):
            last += 1
        words = [texts[first], *(t for t in texts[first + 1 : last + 1] if not abbreviation.match(t))]
        following = marks[n + 1] if n + 1 < len(marks) else end
        units.append(_Unit(lines[first].start, _offset(document, following), (rule["section"], " ".join(words))))
    return units


def _record_unit(document: ExtractedDocument, first: int) -> _Unit:
    """The amendment record from line `first` to the end, cut at its amendment numbers in sequence."""
    texts = _line_texts(document)
    cuts = [_offset(document, i) for i, _ in _sequence(texts, first + 1, len(texts))]
    return _Unit(_offset(document, first), len(document.text), (texts[first],), None, cuts)


def _glossary_units(document: ExtractedDocument, rule: Mapping[str, Any]) -> list[_Unit]:
    """Terms; then Annex A, numbered, `heading_path` starting with its heading; then the amendment record."""
    lines, texts = document.lines, _line_texts(document)
    annex, record = _heading_index(document, rule.get("annex")), _heading_index(document, rule.get("record"))
    terms_end = min(i for i in (annex, record, len(lines)) if i is not None)
    units = _term_units(document, rule, terms_end)
    if annex is not None:
        span = (annex, record if record is not None else len(lines))
        units += _numbered_range(document, rule["annex"], span, (texts[annex],))
    if record is not None:
        units.append(_record_unit(document, record))
    return units


def _notes_start(texts: list[str], after: int, rule: Mapping[str, Any]) -> int | None:
    """The line where the notes begin: the first line from line `after` (past the last heading) matching the notes'
    first pattern."""
    notes = rule.get("notes")
    if not notes:
        return None
    pattern = re.compile(notes["first_pattern"])
    return next((i for i in range(after, len(texts)) if pattern.match(texts[i])), None)


def _note_units(document: ExtractedDocument, rule: Mapping[str, Any], first: int) -> list[_Unit]:
    """One unit per note, notes counted 1, 2, 3 … from line `first`; missing numbers are logged."""
    texts = _line_texts(document)
    notes = _sequence(texts, first, len(texts))
    expected = rule["notes"]["expected"]
    if len(notes) < expected:
        logger.warning(
            "notes: %d of %d found; missing %s", len(notes), expected, list(range(len(notes) + 1, expected + 1))
        )
    return [
        _Unit(
            _offset(document, i),
            _offset(document, notes[k + 1][0] if k + 1 < len(notes) else len(texts)),
            ("notes", f"note {n}"),
        )
        for k, (i, n) in enumerate(notes)
    ]


class StructureError(ValueError):
    """A report whose sections or items do not count 1, 2, 3 … up to the expected number: refused before anything
    is stored, so no later section is left merged into an earlier one (owner, 2026-10-07)."""


Heading = tuple[int, int, str]  # first line, past-last line, title
_NUMBERED = re.compile(r"^(\d{1,2})\.\s+\S")


def _wraps(line: TextLine, text: str, size: float) -> bool:
    """A1 (owner, 2026-10-07): the line after a heading continues its title when it is bold at the heading size, in
    capitals (no lower-case letter) and not itself numbered."""
    return line.bold and line.size == size and text.upper() == text and not re.match(r"^\d+\.\s", text)


def _headings(
    document: ExtractedDocument, span: tuple[int, int], size: float, kind: str, expected: int
) -> list[Heading]:
    """The `expected` headings among lines `span`, numbered 1, 2, 3 …: a bold line at `size` starting "<n>. ", its
    title wrapped onto at most one more line. Only the next number starts one; a lower number (a list inside a
    section that restarts at 1) is body text. The search ends with the `expected`-th heading, so the items after
    the last chapter are no chapters. A higher number, or fewer than `expected`, refuses the document, naming the
    numbers the sequence did not find — never guessed (owner, 2026-10-07)."""
    lines, texts = document.lines, _line_texts(document)
    found: list[Heading] = []
    i, end = span
    while i < end and len(found) < expected:
        m = _NUMBERED.match(texts[i])
        if not (m and lines[i].bold and lines[i].size == size) or int(m.group(1)) <= len(found):
            i += 1
            continue
        if int(m.group(1)) > len(found) + 1:
            missing = list(range(len(found) + 1, int(m.group(1))))
            raise StructureError(f"{kind}: {len(found)} of {expected} found in sequence; missing {missing}")
        past = i + 2 if i + 1 < end and _wraps(lines[i + 1], texts[i + 1], size) else i + 1
        found.append((i, past, " ".join(texts[i:past])))
        i = past
    if len(found) < expected:
        missing = list(range(len(found) + 1, expected + 1))
        raise StructureError(f"{kind}: {len(found)} of {expected} found in sequence; missing {missing}")
    return found


def _refuse_surplus(
    document: ExtractedDocument, found: list[Heading], size: float, kind: str, expected: int, taken: set[int]
) -> None:
    """After the last of the `expected` headings in `found`, a bold line at `size` numbered `expected` + 1 refuses
    the document, like a missing number — stored as body text, it would pass the comparison with the reviewed list,
    or end up silently inside the last item. A line in `taken` (an item's heading) is never one (owner,
    2026-10-07)."""
    lines, texts = document.lines, _line_texts(document)
    surplus = re.compile(rf"^{expected + 1}\.\s+\S")
    for i in range(found[-1][1], len(lines)):
        if i not in taken and lines[i].bold and lines[i].size == size and surplus.match(texts[i]):
            raise StructureError(f"{kind}: {expected + 1} found, {expected} expected")


def _report_headings(document: ExtractedDocument, rule: Mapping[str, Any]) -> tuple[list[Heading], list[Heading]]:
    """The report's chapters, and the items of the chapter `items_under` — the same rule again, from 1, from that
    chapter's heading to the end (owner, 2026-10-07); a surplus chapter or item refuses the document."""
    size, count = rule["chapter_size"], len(document.lines)
    chapters = _headings(document, (0, count), size, "chapters", rule["chapters"])
    items: list[Heading] = []
    if "items_under" in rule:
        after = chapters[rule["items_under"] - 1][1]
        items = _headings(document, (after, count), size, "items", rule["items"])
        _refuse_surplus(document, items, size, "items", rule["items"], set())
    _refuse_surplus(document, chapters, size, "chapters", rule["chapters"], {first for first, _, _ in items})
    return chapters, items


def _name_start(lines: list[TextLine], last: int, stops: set[int]) -> int:
    """The first line of an entry name ending at line `last`: a bold name extends upwards over the bold lines at
    its size, never over a heading line (`stops`)."""
    first = last
    while (
        first > 0
        and lines[first].bold
        and lines[first - 1].bold
        and lines[first - 1].size == lines[last].size
        and first - 1 not in stops
    ):
        first -= 1
    return first


Mark = tuple[int, str, str]  # line index, kind, title


def _report_marks(
    document: ExtractedDocument, rule: Mapping[str, Any], headings: tuple[list[Heading], list[Heading]], end: int
) -> list[Mark]:
    """(line index, kind, title) for every chapter, item, section and entry start among lines 0..`end`, in order."""
    texts, section = _line_texts(document), re.compile(rule["section_pattern"])
    starts = {first: (kind, title) for kind, found in zip(("chapter", "item"), headings) for first, _, title in found}
    inside = {i for found in headings for first, past, _ in found for i in range(first + 1, past)}
    sections = {i for i in range(end) if section.match(texts[i])}
    stops = set(starts) | inside | sections
    marks = []
    for i in (i for i in range(end) if i not in inside):
        if i + 1 < end and texts[i + 1].startswith(rule["entry_marker"]):
            marks.append((_name_start(document.lines, i, stops), "entry", ""))
        elif i in starts:
            marks.append((i, *starts[i]))
        elif i in sections:
            marks.append((i, "section", texts[i]))
    return marks


def _entry(
    document: ExtractedDocument,
    span: tuple[int, int],
    path: tuple[str, ...],
    section: str | None,
    rule: Mapping[str, Any],
) -> _Unit:
    """An entry unit over lines `span` (first, past-last): field-label cuts, and its header as context —
    the entry's name (its lines up to the marker, joined by a space), its section if any, and its first
    `context_field` line."""
    lines, texts = document.lines[span[0] : span[1]], _line_texts(document)[span[0] : span[1]]
    cuts = [line.start for line, text in zip(lines, texts, strict=True) if text.startswith(tuple(rule["field_labels"]))]
    area = [text for text in texts if text.startswith(rule["context_field"])][:1]
    marker = next(k for k, text in enumerate(texts) if text.startswith(rule["entry_marker"]))
    name = " ".join(texts[:marker])
    header = [name, *([section] if section else []), *area]
    return _Unit(lines[0].start, _offset(document, span[1]), (*path, name), "\n".join(header), cuts)


def _report_notes(document: ExtractedDocument, rule: Mapping[str, Any]) -> tuple[Any, int | None]:
    """The report's headings, and the line where its notes begin — after the last heading of either kind."""
    headings = _report_headings(document, rule)
    last = max((past for found in headings for _, past, _ in found), default=0)
    return headings, _notes_start(_line_texts(document), last, rule)


def _report_units(document: ExtractedDocument, rule: Mapping[str, Any]) -> list[_Unit]:
    """Front matter, chapters, items, sections and entries up to the notes; then one unit per note."""
    lines = document.lines
    headings, notes = _report_notes(document, rule)
    end = notes if notes is not None else len(lines)
    marks = _report_marks(document, rule, headings, end)
    units = [_Unit(0, _offset(document, marks[0][0] if marks else end), (rule["front_matter"],))]
    chapter = section = item = None
    for n, (index, kind, title) in enumerate(marks):
        following = marks[n + 1][0] if n + 1 < len(marks) else end
        if kind == "chapter":
            chapter, section, item = title, None, None
        elif kind == "item":
            item = title
        elif kind == "section":
            section = title
        path = tuple(p for p in (chapter, item, section) if p)
        if kind == "entry":
            units.append(_entry(document, (index, following), path, section, rule))
        else:
            units.append(_Unit(lines[index].start, _offset(document, following), path))
    return units + (_note_units(document, rule, notes) if notes is not None else [])


def notes_offset(document: ExtractedDocument, rule: Mapping[str, Any]) -> int | None:
    """Where a report's notes begin, as a text offset; None without notes. A report whose numbering is broken is
    refused here too (`StructureError`), since the reading step asks this first."""
    first = _report_notes(document, rule)[1]
    return None if first is None else document.lines[first].start


_UNITS = {"numbered": _numbered_units, "glossary": _glossary_units, "report": _report_units}


def _heading_only(text: str, unit: _Unit) -> bool:
    """Whether the unit's text is its heading and nothing else (whitespace aside)."""
    return " ".join(text[unit.start : unit.end].split()) == " ".join(unit.heading_path[-1].split())


def _joins_next(text: str, unit: _Unit, following: _Unit | None) -> bool:
    """A heading-only unit joins the next unit when that unit lies under it (its first child) and is no entry — an
    entry starts at its name, and its section travels in its context (owner, 2026-10-07)."""
    depth = len(unit.heading_path)
    return (
        following is not None
        and following.context is None
        and len(following.heading_path) > depth
        and following.heading_path[:depth] == unit.heading_path
        and _heading_only(text, unit)
    )


def _without_heading_only(text: str, units: list[_Unit]) -> list[_Unit]:
    """The units with every heading-only unit's text moved to the start of the next unit, which keeps its own
    heading path; a heading-only unit with no child next, or before an entry, stays as it is (owner, 2026-10-07).
    Each unit is judged on its own text, so a chain of headings (`5`, `5.2`) carries through to the first unit with
    text of its own (`5.2.1`)."""
    kept: list[_Unit] = []
    start: int | None = None
    for k, unit in enumerate(units):
        joins = _joins_next(text, unit, units[k + 1] if k + 1 < len(units) else None)
        if start is not None:
            unit = replace(unit, start=start)
        if joins:
            start = unit.start
            continue
        kept.append(unit)
        start = None
    return kept


def chunk_document(
    document: ExtractedDocument,
    rule: Mapping[str, Any],
    count: Counter,
    limit: int,
    masking: Sequence[tuple[int, int, str]] = (),
) -> list[Chunk]:
    """The document's chunks, numbered from 1 in text order.

    With `masking` spans, every piece is measured — and `token_count` set — on its masked text, as it
    is stored, so no stored chunk exceeds the limit because of a token (owner, 2026-09-30).
    """
    text = document.text

    def measure(start: int, end: int) -> int:
        return count(masked_content(text, masking, start, end))

    chunks: list[Chunk] = []
    for unit in _without_heading_only(text, _UNITS[rule["kind"]](document, rule)):
        for start, end in _split(text, unit, measure, limit):
            chunks.append(
                Chunk(
                    len(chunks) + 1,
                    start,
                    end,
                    unit.heading_path,
                    document.page_of(start),
                    document.page_of(end - 1),
                    unit.context,
                    measure(start, end),
                )
            )
    return chunks
