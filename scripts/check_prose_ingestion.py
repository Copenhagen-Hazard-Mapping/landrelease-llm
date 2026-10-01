# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The P3 checks VP.2, VP.5, VP.5b and VP.6 on the development database — read-only, run by the owner.

    (cd landrelease-llm && .venv/bin/python scripts/check_prose_ingestion.py)

Reads `DEV_DATABASE_URL` (guarded: loopback, port 5433), `DOCUMENTS_DIR` and `MASK_NAMES_FILE` from `.env`;
the database in a read-only transaction that is rolled back. Prints counts only — never chunk text, a
heading or a name. Exit 0 only when all four hold (VP.5 and VP.5b as amended by the owner, 2026-10-01).

- VP.2: each document of `rules/documents.json` is read again; its SHA-256 must find its row; the masking
  spans found again must equal those stored in `attrs`; every chunk's content must equal the source at its
  offsets, masked by those spans (masking per document, so `[PERSON-n]` numbers are stable).
- VP.5: 373 glossary term units. Terms are found independently of the chunker — runs of bold lines at the
  headword size before the annex — and every term chunk must lie inside one term; all chunks of a term share
  its `heading_path`. Split terms are reported.
- VP.5b: 15 minefield entries, found independently from their marker line (`Ref:`; the entry starts on the
  line before). No chunk spans two entries; every chunk of an entry carries the entry's name last in
  `heading_path` and its header in `context`; taken in `seq` order the chunks start at the entry's start,
  leave only whitespace between them, never overlap, and end where only whitespace precedes the next
  structural unit. Where later chunks start — field label, sentence, word — is reported, as information.
- VP.6: documents without `data_terms`.
"""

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
from landrelease_llm.prose.masking import Span, load_names, mask, masked_content, names_file
from landrelease_llm.prose.reader import ExtractedDocument, documents_dir, read_pdf
from landrelease_llm.prose.store import load_document_rules

EXPECTED_TERMS = 373  # owner's amendment, 2026-10-01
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
    document = read_pdf(directory / meta["file"])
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
    bold = [line.bold and line.size == rule["headword_size"] for line in lines[:last]]
    starts = [lines[i].start for i, b in enumerate(bold) if b and not (i and bold[i - 1])]
    letter = re.compile(rule["letter_pattern"])
    letters = [lines[i].start for i in range(last) if letter.match(texts[i])]
    end = lines[last].start if last < len(lines) else len(document.text)
    return starts, sorted([*starts, *letters, end])


def check_terms(stored: Stored) -> bool:
    """VP.5 (amended): 373 term units, no chunk across two terms, one heading path per term."""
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
    print(
        f"VP.5: term units {units} (chunker), terms in the PDF {len(starts)} (bold runs), with chunks {len(by_term)}; "
        f"term chunks {len(chunks)}, across two terms {across}, terms with mixed heading paths {mixed}; split {split}"
    )
    counts = (units, len(starts), len(by_term))
    return counts == (EXPECTED_TERMS,) * 3 and across == 0 and mixed == 0


def _structural(document: ExtractedDocument, rule: Mapping[str, Any], starts: list[int]) -> set[int]:
    """Offsets where a unit may begin after an entry: entries, chapters, sections, notes."""
    patterns = [rule["chapter_pattern"], rule["section_pattern"], rule.get("notes", {}).get("first_pattern", "(?!)")]
    compiled = [re.compile(p) for p in patterns]
    texts = _texts(document)
    heads = {line.start for line, t in zip(document.lines, texts, strict=True) if any(p.match(t) for p in compiled)}
    return heads | set(starts)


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


def check_entries(stored: Stored) -> bool:
    """VP.5b (amended): 15 entries, none spanned, identity carried, exact reassembly."""
    rule, document = stored.meta["chunking"], stored.document
    texts, lines = _texts(document), document.lines
    first = [i - 1 for i, t in enumerate(texts) if i and t.startswith(rule["entry_marker"])]
    starts = [lines[i].start for i in first]
    names = [masked_content(document.text, stored.spans, lines[i].start, lines[i].end) for i in first]
    spanned = sum(any(r.start < s < r.end for s in starts) for r in stored.rows)
    entries: dict[int, list[Row]] = defaultdict(list)
    for r in (r for r in stored.rows if r.context is not None):
        entries[bisect_right(starts, r.start) - 1].append(r)
    following = {r.seq: stored.rows[i + 1] if i + 1 < len(stored.rows) else None for i, r in enumerate(stored.rows)}
    heads = _structural(document, rule, starts)
    good = sum(
        k >= 0 and _entry_ok(stored, rows, starts[k], names[k], following[rows[-1].seq], heads)
        for k, rows in entries.items()
    )
    kinds = _split_kinds(entries, tuple(rule["field_labels"]))
    print(
        f"VP.5b: entries in the PDF {len(starts)}, with chunks {len(entries)}, reassembled exactly {good}; "
        f"chunks spanning two entries {spanned}; entry chunks {sum(map(len, entries.values()))}; "
        f"later chunks starting at: {dict(sorted(kinds.items()))}"
    )
    return len(starts) == len(entries) == good == EXPECTED_ENTRIES and spanned == 0 and -1 not in entries


def _run(conn: psycopg.Connection, env: Mapping[str, str], rules: Sequence[Mapping[str, Any]]) -> bool:
    directory, names = documents_dir(env), load_names(names_file(env))
    stored = [load(conn, meta, directory, names) for meta in rules]
    print("VP.2: offsets recover the stored content")
    offsets = [check_offsets(s) for s in stored]  # every document printed, not only up to the first failure
    vp2 = all(offsets)
    by_kind = {s.meta["chunking"]["kind"]: s for s in stored}
    vp5, vp5b = check_terms(by_kind["glossary"]), check_entries(by_kind["report"])
    documents, without = conn.execute(NO_TERMS).fetchone()
    print(f"VP.6: documents {documents}, without data_terms {without}")
    print(f"pass: VP.2 {vp2}, VP.5 {vp5}, VP.5b {vp5b}, VP.6 {without == 0}")
    return vp2 and vp5 and vp5b and without == 0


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
