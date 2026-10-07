# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Note markers (P3 follow-up, F4; owner, 2026-10-06), in the reading step, before masking and chunking.

Only for a document whose rule has notes. Such a document is refused if it already holds a bracketed number, so every
` [n]` in it is a marker set here. A candidate is a run of 1–3 digits glued to a preceding letter or to closing
punctuation; the markers are the longest increasing chain of candidates within 1..*notes expected*, in text order, in
the body before the notes. The owner's exceptions, matched by content — a note and a short text that occurs once —
add markers the rule misses and refuse numbers it must not take; an entry that matches nothing is reported, not
applied. A marker becomes ` [n]`, the space set off unless one is already there (`Kon43` → `Kon [43]`,
`concentrations.47` → `concentrations. [47]`), and a space after it when a letter follows directly; lines and
page starts move with the text, so every offset stays
consistent. `without_markers` drops exactly ` [n]` again, for the BM25 text, the embedded text and the context (A5,
Q5); it never touches `[PERSON-n]`.
"""

import bisect
import dataclasses
import json
import re
from collections.abc import Collection, Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from landrelease_llm.prose.chunking import notes_offset
from landrelease_llm.prose.reader import ExtractedDocument, read_pdf

MARKER = re.compile(r" \[\d{1,3}\]")
_BRACKETED = re.compile(r"\[\s*\d{1,3}\s*\]")
_CANDIDATE = re.compile(r"(?<=[A-Za-z.,;:)\"”’'])(\d{1,3})(?=[\s.,;:)A-Za-z]|$)")
Marker = tuple[int, int, int]  # start, end, note number


def without_markers(text: str) -> str:
    """The text without the markers set here: each ` [n]`, the space and the marker."""
    return MARKER.sub("", text)


def load_marker_exceptions() -> dict[str, list[dict[str, Any]]]:
    """The owner's marker exceptions per document file (Q1, 2026-10-06): `note`, `context`, `action` add or refuse."""
    rules = resources.files("landrelease_llm.prose").joinpath("rules")
    raw = rules.joinpath("marker_exceptions.json").read_text(encoding="utf-8")
    return json.loads(raw)


def read_source(
    path: Path, rule: Mapping[str, Any], joined_words: Collection[str], exceptions: Sequence[Mapping[str, Any]]
) -> tuple[ExtractedDocument, list[str]]:
    """The document as every step reads it: the reader's text, with note markers when the rule has notes."""
    document = read_pdf(path, joined_words)
    if "notes" not in rule:
        return document, []
    return mark_notes(document, rule, exceptions)


def mark_notes(
    document: ExtractedDocument, rule: Mapping[str, Any], exceptions: Sequence[Mapping[str, Any]]
) -> tuple[ExtractedDocument, list[str]]:
    """The document with its note markers set off as ` [n]`, and the exceptions that could not be applied."""
    _refuse_bracketed(document)
    start = notes_offset(document, rule)
    body = document.text[: start if start is not None else len(document.text)]
    expected = rule["notes"]["expected"]
    candidates = [(m.start(), m.end(), int(m.group(1))) for m in _CANDIDATE.finditer(body)]
    candidates = [c for c in candidates if 1 <= c[2] <= expected]
    added, refused, issues = _exceptions(body, candidates, exceptions)
    chain = _increasing_chain([c for c in candidates if c[0] not in refused])
    markers = sorted({m[0]: m for m in [*chain, *added]}.values())
    return _insert(document, markers), issues


def _refuse_bracketed(document: ExtractedDocument) -> None:
    found = _BRACKETED.search(document.text)
    if found:
        around = " ".join(document.text[max(0, found.start() - 30) : found.end() + 30].split())
        raise ValueError(
            f"{document.file_name} page {document.page_of(found.start())}: a bracketed number before note markers "
            f"are set — {around!r}; markers could not be told from it"
        )


def _exceptions(
    body: str, candidates: Sequence[Marker], exceptions: Sequence[Mapping[str, Any]]
) -> tuple[list[Marker], set[int], list[str]]:
    """Markers to add, candidate starts to refuse, and the entries that matched nothing."""
    added, refused, issues = [], set(), []
    starts = {c[0] for c in candidates}
    for entry in exceptions:
        note, context = int(entry["note"]), entry["context"]
        label = f"marker exception for note {note} ({context!r})"
        occurrences = body.count(context)
        number = re.search(rf"{note}(?!\d)", context)  # a marker ends its digit run: 39777 is 397 and note 77
        if occurrences != 1 or number is None:
            issues.append(f"{label}: the context occurs {occurrences} times; not applied")
            continue
        position = body.index(context) + number.start()
        if entry["action"] == "add":
            added.append((position, position + len(str(note)), note))
        elif position in starts:
            refused.add(position)
        else:
            issues.append(f"{label}: no candidate number there to refuse; not applied")
    return added, refused, issues


def _increasing_chain(candidates: Sequence[Marker]) -> list[Marker]:
    """The longest chain of candidates whose numbers increase strictly in text order."""
    tails: list[int] = []
    tail_index: list[int] = []
    parent: list[int | None] = []
    for i, (_, _, number) in enumerate(candidates):
        k = bisect.bisect_left(tails, number)
        parent.append(tail_index[k - 1] if k else None)
        if k == len(tails):
            tails.append(number)
            tail_index.append(i)
        else:
            tails[k], tail_index[k] = number, i
    chain, i = [], tail_index[-1] if tail_index else None
    while i is not None:
        chain.append(candidates[i])
        i = parent[i]
    return chain[::-1]


def _insert(document: ExtractedDocument, markers: Sequence[Marker]) -> ExtractedDocument:
    """Each marker replaced by ` [n]`; every line and page start moved by what was inserted before it."""
    text, pieces, position, ends, shifts, shift = document.text, [], 0, [], [], 0
    for start, end, number in markers:
        replacement = f"[{number}]" if text[start - 1 : start] == " " else f" [{number}]"
        if text[end : end + 1].isalpha():  # `guards.14It`: a space after it, so dropping it glues no words
            replacement += " "
        pieces += [text[position:start], replacement]
        position, shift = end, shift + len(replacement) - (end - start)
        ends.append(end)
        shifts.append(shift)
    pieces.append(text[position:])

    def moved(offset: int) -> int:
        k = bisect.bisect_right(ends, offset)
        return offset + (shifts[k - 1] if k else 0)

    lines = [dataclasses.replace(line, start=moved(line.start), end=moved(line.end)) for line in document.lines]
    return dataclasses.replace(
        document,
        text="".join(pieces),
        lines=lines,
        page_starts=[moved(s) for s in document.page_starts],
        note_markers=len(markers),
    )
