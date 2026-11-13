# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The P3 checks VP.2, VP.5, VP.5b, VP.5c, VP.6 and A4 on the development database — read-only, run by the owner.

    (cd landrelease-llm && .venv/bin/python scripts/check_prose_ingestion.py)

Reads `DEV_DATABASE_URL` (guarded: loopback, port 5433), `DOCUMENTS_DIR` and `MASK_NAMES_FILE` from `.env`;
the database in a read-only transaction that is rolled back. Prints counts only — never chunk text, a
heading or a name. Exit 0 only when all six hold (VP.5 and VP.5b as amended by the owner, 2026-10-01, and
reopened in the P3 follow-up, 2026-10-06). Each document is read as the ingestion reads it (`read_source`).

- VP.2: each document of `documents.json` (private rules) is read again; its SHA-256 must find its row; the masking
  spans found again must equal those stored in `attrs`; every chunk's content must equal the source at its
  offsets, masked by those spans (masking per document, so `[PERSON-n]` numbers are stable).
- VP.5: the stored glossary headwords, in order, equal the owner's reviewed list (follow-up, owner, 2026-10-07):
  their fingerprint is compared with `rules/reviewed_headwords.json`, and a mismatch names the first differing
  position. Terms found as runs of bold lines at a headword size (the chunker's own rule, so information only)
  check that every term chunk lies inside one term and all chunks of a term share its `heading_path`; no headword
  contains a sentence end (no longer independent of the chunker, which applies the same rule), and every term has
  text beyond its headword. Split terms are reported.
- VP.5b: 15 minefield entries, found from their marker line (`Ref:`); a name is the line before it, or the two
  lines before it when only the first of them matches the name pattern `PLACE[ MINEFIELD(S)]: Title` (markers
  removed) — without the bold flag; the stored unit before an entry does not end with a line that matches the
  pattern or equals the first line of the entry's name. No chunk spans two entries; every chunk of an entry
  carries the entry's name last in `heading_path` and its header in `context`; taken in `seq` order the chunks
  start at the entry's start, leave only whitespace between them, never overlap, and end where only whitespace
  precedes the next structural unit. Where later chunks start — field label, sentence, word — is reported, as
  information. The chapter boundaries come from the owner's reviewed list, not from the chunker's rule (F9, owner,
  2026-10-07): each reviewed heading is found in the source by its hash (one line, or a line joined with the next),
  all fifteen exactly once and in order; no entry may run past the next reviewed heading.
- VP.5c (F9): the stored section headings of the report — each chapter, first in a heading path, and each item, second
  when numbered, in order of first appearance, normalised — equal the owner's reviewed list: their fingerprint is
  compared with `rules/reviewed_sections.json`, and a mismatch names the first differing position.
- VP.6: documents without `data_terms`.
- A4: no reviewed name variant occurs, as a substring, in any chunk's content, context or heading path.
"""

import hashlib
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.prose.headwords import (
    first_difference,
    load_reviewed_headwords,
    load_reviewed_sections,
    normalise_heading,
)
from landrelease_llm.prose.markers import load_marker_exceptions, read_source, without_markers
from landrelease_llm.prose.masking import Span, load_names, mask, masked_content, names_file
from landrelease_llm.prose.reader import ExtractedDocument, documents_dir, load_joined_words
from landrelease_llm.prose.store import load_document_rules

NAME = re.compile(r"^[A-Z0-9][A-Z0-9 '’/\-.]*[A-Z0-9]:\s")  # PLACE[ MINEFIELD(S)]: Title
ITEM = re.compile(r"^\d+\.\s")  # a numbered title second in a stored heading path: an item (F9)
SENTENCE_IN_HEADWORD = re.compile(r"\.(\s|$)")
EXPECTED_ENTRIES = 15  # owner's amendment, 2026-10-01
SENTENCE_END = (".", "!", "?", '"', "”", ")")

DOCUMENT = "SELECT id, attrs FROM rag.document WHERE sha256 = %s"
CHUNKS = """
SELECT seq, char_start, char_end, heading_path, context, content FROM rag.chunk WHERE document_id = %s ORDER BY seq
"""
NO_TERMS = "SELECT count(*), count(*) FILTER (WHERE coalesce(btrim(data_terms), '') = '') FROM rag.document"


class Row(NamedTuple):
    seq: int
    start: int
    end: int
    heading_path: list[str]
    context: str | None
    content: str


@dataclass
class Stored:
    meta: Mapping[str, Any]
    document: ExtractedDocument
    spans: list[Span]
    attrs: Mapping[str, Any]
    rows: list[Row]


def load(conn: psycopg.Connection, meta: Mapping[str, Any], directory: Path, names: Sequence[Sequence[str]]) -> Stored:
    """The document read again, its spans found again, and its stored row and chunks (none if not found)."""
    exceptions = load_marker_exceptions().get(meta["file"], [])
    document, _ = read_source(directory / meta["file"], meta["chunking"], load_joined_words(), exceptions)
    spans = mask(document.text, names)[1] if meta["masking"] else []
    found = conn.execute(DOCUMENT, [document.sha256]).fetchone()
    if found is None:
        return Stored(meta, document, spans, {}, [])
    rows = [Row(*row) for row in conn.execute(CHUNKS, [found[0]])]
    return Stored(meta, document, spans, found[1], rows)


def check_offsets(stored: Stored) -> bool:
    """VP.2 for one document."""
    text = stored.document.text
    same_spans = [tuple(span) for span in stored.attrs.get("masking", [])] == stored.spans
    wrong = sum(masked_content(text, stored.spans, r.start, r.end) != r.content for r in stored.rows)
    print(
        f"  {stored.meta['file']}: found {bool(stored.attrs)}, chunks {len(stored.rows)}, not recovered {wrong}; "
        f"spans {len(stored.spans)}, as stored {same_spans}"
    )
    return bool(stored.attrs) and wrong == 0 and same_spans


def _texts(document: ExtractedDocument) -> list[str]:
    return [document.text[line.start : line.end] for line in document.lines]


def _first_line(document: ExtractedDocument, spec: Mapping[str, Any] | None) -> int | None:
    if not spec:
        return None
    pattern, texts = re.compile(spec["pattern"]), _texts(document)
    lines = document.lines
    return next((i for i, ln in enumerate(lines) if pattern.match(texts[i]) and ln.size >= spec["min_size"]), None)


def _term_bounds(document: ExtractedDocument, rule: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """Term starts (bold runs at the headword size) and all term-range boundaries, as offsets."""
    lines, texts = document.lines, _texts(document)
    ends = (_first_line(document, rule.get("annex")), _first_line(document, rule.get("record")), len(lines))
    last = min(i for i in ends if i is not None)
    bold = [
        line.bold and line.size in rule["headword_sizes"] and not texts[i].rstrip().endswith(".")
        for i, line in enumerate(lines[:last])
    ]
    letter = re.compile(rule["letter_pattern"])
    first_letter = next((i for i in range(last) if letter.match(texts[i])), 0)
    starts = [lines[i].start for i, b in enumerate(bold) if b and i >= first_letter and not (i and bold[i - 1])]
    letters = [lines[i].start for i in range(last) if letter.match(texts[i])]
    end = lines[last].start if last < len(lines) else len(document.text)
    return starts, sorted([*starts, *letters, end])


def check_terms(stored: Stored) -> bool:
    """VP.5 (reopened): the headwords equal the reviewed list; no chunk across two terms, one heading path per term."""
    rule = stored.meta["chunking"]
    starts, bounds = _term_bounds(stored.document, rule)
    term_starts, by_term, across = set(starts), defaultdict(list), 0
    chunks = [r for r in stored.rows if r.heading_path and r.heading_path[0] == rule["section"]]
    for r in chunks:
        k = bisect_right(bounds, r.start) - 1
        if k < 0 or bounds[k] not in term_starts or k + 1 == len(bounds) or r.end > bounds[k + 1]:
            across += 1
            continue
        by_term[bounds[k]].append(r)
    units = sum(i == 0 or chunks[i - 1].heading_path != r.heading_path for i, r in enumerate(chunks))
    mixed = sum(len({tuple(r.heading_path) for r in rs}) > 1 for rs in by_term.values())
    split = sum(len(rs) > 1 for rs in by_term.values())
    texts: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for r in chunks:
        texts[tuple(r.heading_path)].append(r.content)
    sentence = sum(bool(SENTENCE_IN_HEADWORD.search(path[-1])) for path in texts)
    bare = sum(len(" ".join(" ".join(parts).split())) <= len(path[-1]) + 1 for path, parts in texts.items())
    headwords = [path[-1] for path in texts]  # in order of first appearance, one per term
    reviewed = load_reviewed_headwords()
    differs = first_difference(headwords, reviewed)
    print(
        f"VP.5: headwords {len(headwords)}, reviewed {reviewed['count']}, "
        f"{'equal to the reviewed list' if differs is None else f'first difference at position {differs}'}; "
        f"term units {units} (chunker), bold runs {len(starts)} (information), with chunks {len(by_term)}; "
        f"term chunks {len(chunks)}, across two terms {across}, terms with mixed heading paths {mixed}; split {split}; "
        f"headwords with a sentence end {sentence}, terms without text beyond the headword {bare}"
    )
    return differs is None and across == 0 and mixed == 0 and sentence == 0 and bare == 0


def _reviewed_offsets(document: ExtractedDocument) -> tuple[list[int], int]:
    """Where the owner's reviewed section headings begin in the source, in the list's order — each found by its hash,
    as one line or a line joined with the next (a wrapped title), normalised; independent of the chunker's rule
    (F9, owner, 2026-10-07). Also how many of them are not found exactly once, in order."""
    texts, lines, reviewed = _texts(document), document.lines, load_reviewed_sections()
    position = {h: k for k, h in enumerate(reviewed["lines"])}
    found: dict[int, list[int]] = defaultdict(list)
    for i, text in enumerate(texts):
        for candidate in (text, *([f"{text} {texts[i + 1]}"] if i + 1 < len(texts) else [])):
            k = position.get(hashlib.sha256(normalise_heading(candidate).encode("utf-8")).hexdigest())
            if k is not None:
                found[k].append(lines[i].start)
    offsets = [found[k][0] for k in range(reviewed["count"]) if len(found[k]) == 1]
    in_order = offsets == sorted(offsets)
    return offsets, reviewed["count"] - (len(offsets) if in_order else 0)


def _structural(
    document: ExtractedDocument, rule: Mapping[str, Any], starts: list[int], reviewed: list[int]
) -> set[int]:
    """Offsets where a unit may begin after an entry: entries, the reviewed headings, governorate sections, notes."""
    patterns = [rule["section_pattern"], rule.get("notes", {}).get("first_pattern", "(?!)")]
    compiled = [re.compile(p) for p in patterns]
    texts = _texts(document)
    heads = {line.start for line, t in zip(document.lines, texts, strict=True) if any(p.match(t) for p in compiled)}
    return heads | set(starts) | set(reviewed)


def _past_heading(entries: Mapping[int, list[Row]], starts: Sequence[int], reviewed: Sequence[int]) -> int:
    """Entries whose last chunk ends past the next reviewed heading after the entry's start."""
    past = 0
    for k, rows in entries.items():
        following = [h for h in reviewed if k >= 0 and h > starts[k]]
        past += bool(following) and rows[-1].end > following[0]
    return past


def _entry_ok(stored: Stored, rows: list[Row], start: int, name: str, after: Row | None, heads: set[int]) -> bool:
    """One entry's identity and exact reassembly."""
    text = stored.document.text
    identity = all(r.heading_path == rows[0].heading_path and r.context == rows[0].context for r in rows)
    named = rows[0].heading_path[-1] == name and bool(rows[0].context) and rows[0].context.split("\n")[0] == name
    in_order = all(b.seq == a.seq + 1 for a, b in pairwise(rows))
    gaps = all(a.end <= b.start and not text[a.end : b.start].strip() for a, b in pairwise(rows))
    tail_end = after.start if after else len(text)
    tail = not text[rows[-1].end : tail_end].strip() and (after is None or after.start in heads)
    return identity and named and in_order and gaps and rows[0].start == start and tail


def _split_kind(before: Row, row: Row, labels: tuple[str, ...]) -> str:
    if row.content.startswith(labels):
        return "field label"
    return "sentence" if before.content.rstrip().endswith(SENTENCE_END) else "word"


def _split_kinds(entries: Mapping[int, list[Row]], labels: tuple[str, ...]) -> Counter[str]:
    return Counter(_split_kind(a, b, labels) for rows in entries.values() for a, b in pairwise(rows))


def _entry_names(stored: Stored, rule: Mapping[str, Any]) -> tuple[list[int], list[str], list[str], int]:
    """Each entry's start, name and first name line, found without the bold flag; names the pattern misses."""
    document, texts, lines = stored.document, _texts(stored.document), stored.document.lines
    starts, names, first_lines, unmatched = [], [], [], 0
    for i in (i for i, t in enumerate(texts) if i > 1 and t.startswith(rule["entry_marker"])):
        first = next((k for k in (i - 1, i - 2) if NAME.match(without_markers(texts[k]))), i - 1)
        unmatched += not NAME.match(without_markers(texts[first]))
        parts = [masked_content(document.text, stored.spans, lines[k].start, lines[k].end) for k in range(first, i)]
        starts.append(lines[first].start)
        names.append(without_markers(" ".join(parts)))
        first_lines.append(without_markers(parts[0]))
    return starts, names, first_lines, unmatched


def _stray_name_lines(stored: Stored, entries: Mapping[int, list[Row]], first_lines: Sequence[str]) -> int:
    """Entries whose stored previous unit ends with a name line: one matching the name pattern, or the first line of
    the entry's own name (owner, 2026-10-06: read what is stored, not the PDF's lines)."""
    position = {r.seq: i for i, r in enumerate(stored.rows)}
    stray = 0
    for k, rows in entries.items():
        i = position[rows[0].seq]
        if k < 0 or i == 0:
            continue
        last = without_markers(stored.rows[i - 1].content.rstrip().splitlines()[-1]).strip()
        stray += bool(NAME.match(last)) or last == first_lines[k].strip()
    return stray


def check_entries(stored: Stored) -> bool:
    """VP.5b (reopened; F9): 15 entries, names by the pattern, none spanned, identity carried, exact reassembly; none
    running past the next of the owner's reviewed headings."""
    rule, document = stored.meta["chunking"], stored.document
    reviewed, unfound = _reviewed_offsets(document)
    starts, names, first_lines, unmatched = _entry_names(stored, rule)
    spanned = sum(any(r.start < s < r.end for s in starts) for r in stored.rows)
    entries: dict[int, list[Row]] = defaultdict(list)
    for r in (r for r in stored.rows if r.context is not None):
        entries[bisect_right(starts, r.start) - 1].append(r)
    following = {r.seq: stored.rows[i + 1] if i + 1 < len(stored.rows) else None for i, r in enumerate(stored.rows)}
    heads = _structural(document, rule, starts, reviewed)
    good = sum(
        k >= 0 and _entry_ok(stored, rows, starts[k], names[k], following[rows[-1].seq], heads)
        for k, rows in entries.items()
    )
    kinds = _split_kinds(entries, tuple(rule["field_labels"]))
    stray = _stray_name_lines(stored, entries, first_lines)
    past = _past_heading(entries, starts, reviewed)
    print(
        f"VP.5b: entries in the PDF {len(starts)}, with chunks {len(entries)}, reassembled exactly {good}; "
        f"names off the pattern {unmatched}, name lines left in a previous unit {stray}; "
        f"chunks spanning two entries {spanned}; entry chunks {sum(map(len, entries.values()))}; "
        f"later chunks starting at: {dict(sorted(kinds.items()))}; reviewed headings not found once in order "
        f"{unfound}, entries running past the next reviewed heading {past}"
    )
    found = len(starts) == len(entries) == good == EXPECTED_ENTRIES
    clean = unmatched == 0 and stray == 0 and spanned == 0 and -1 not in entries
    return found and clean and unfound == 0 and past == 0


def _stored_sections(stored: Stored) -> list[str]:
    """The stored section headings, normalised, in order of first appearance: each chapter (first in a heading path)
    and each item (second, when numbered)."""
    skip, seen = {stored.meta["chunking"]["front_matter"], "notes"}, {}
    for r in (r for r in stored.rows if r.heading_path and r.heading_path[0] not in skip):
        path = r.heading_path
        depth = 2 if len(path) > 1 and ITEM.match(path[1]) else 1
        for n in range(1, depth + 1):
            seen.setdefault(tuple(path[:n]), normalise_heading(path[n - 1]))
    return list(seen.values())


def check_sections(stored: Stored) -> bool:
    """VP.5c (F9): the stored section headings of the report equal the owner's reviewed list, by fingerprint."""
    sections, reviewed = _stored_sections(stored), load_reviewed_sections()
    differs = first_difference(sections, reviewed)
    verdict = "equal to the reviewed list" if differs is None else f"first difference at position {differs}"
    print(f"VP.5c: section headings {len(sections)}, reviewed {reviewed['count']}, {verdict}")
    return differs is None


def check_names(stored: Sequence[Stored], persons: Sequence[Sequence[str]]) -> bool:
    """A4: no reviewed name variant, as a substring, in any chunk's content, context or heading path."""
    variants = {variant for person in persons for variant in person}
    found = sum(
        variant in field
        for s in stored
        for r in s.rows
        for field in (r.content, r.context or "", " > ".join(r.heading_path or []))
        for variant in variants
    )
    print(f"A4: reviewed name variants {len(variants)}; occurrences in chunk content, context or heading path {found}")
    return found == 0


def _run(conn: psycopg.Connection, env: Mapping[str, str], rules: Sequence[Mapping[str, Any]]) -> bool:
    directory, names = documents_dir(env), load_names(names_file(env))
    stored = [load(conn, meta, directory, names) for meta in rules]
    print("VP.2: offsets recover the stored content")
    offsets = [check_offsets(s) for s in stored]  # every document printed, not only up to the first failure
    vp2 = all(offsets)
    by_kind = {s.meta["chunking"]["kind"]: s for s in stored}
    vp5, vp5b = check_terms(by_kind["glossary"]), check_entries(by_kind["report"])
    vp5c = check_sections(by_kind["report"])
    documents, without = conn.execute(NO_TERMS).fetchone()
    print(f"VP.6: documents {documents}, without data_terms {without}")
    a4 = check_names(stored, names)
    print(f"pass: VP.2 {vp2}, VP.5 {vp5}, VP.5b {vp5b}, VP.5c {vp5c}, VP.6 {without == 0}, A4 {a4}")
    return vp2 and vp5 and vp5b and vp5c and without == 0 and a4


def main() -> int:
    env = read_env_file()
    with psycopg.connect(require_dev_url(env), connect_timeout=5) as conn:
        conn.read_only = True
        try:
            passed = _run(conn, env, load_document_rules())
        finally:
            conn.rollback()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
