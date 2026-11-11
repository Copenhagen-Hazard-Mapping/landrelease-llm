# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Storing a prose document and its chunks in `rag.document` and `rag.chunk`, idempotently.

The document is keyed by its SHA-256; its metadata comes from the owner's rules (`documents.json`, private:
`PRIVATE_RULES_DIR`). A chunk row holds the masked content — masked from its source span — and its `context` and
`heading_path` masked the same way, so no listed name is stored; `content_norm` is the content with whitespace
collapsed, for BM25; `token_count` counts the stored content. The masking spans go into `rag.document.attrs` as offsets
and tokens only. A second ingestion of the same document changes no row; changed chunks are updated in place, keyed by
(document, seq).

Deliberately not here: embeddings (group 6), tags (group 7), reading `.env`.
"""

import datetime as dt
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from landrelease_llm.private_rules import commit_hash, load_private
from landrelease_llm.prose.chunking import Chunk
from landrelease_llm.prose.markers import without_markers
from landrelease_llm.prose.masking import Span, masked_content
from landrelease_llm.prose.reader import ExtractedDocument

DOCUMENT_COLUMNS = (
    "source_uri", "title", "doc_type", "lang", "country", "doc_date", "sensitivity",
    "parser", "parser_version", "source_org", "data_terms", "attrs",
)  # fmt: skip
CHUNK_COLUMNS = (
    "lang", "heading_path", "page_from", "page_to", "content", "content_norm",
    "context", "token_count", "char_start", "char_end",
)  # fmt: skip


@dataclass(frozen=True)
class ChunkRow:
    seq: int
    lang: str
    heading_path: list[str]
    page_from: int
    page_to: int
    content: str
    content_norm: str
    context: str | None
    token_count: int
    char_start: int
    char_end: int


def _rules() -> dict[str, Any]:
    """`documents.json`, from the private rules folder (M-12)."""
    return load_private("documents.json")


def load_document_rules() -> list[dict[str, Any]]:
    """The owner's rules per document: metadata, structure, masking."""
    return _rules()["documents"]


def load_ingest_settings() -> tuple[str, str, int]:
    """The tokenizer that counts tokens, its pinned revision, and the chunk limit in tokens."""
    rules = _rules()
    return rules["tokenizer"], commit_hash(rules, "tokenizer_revision", "tokenizer_revision"), rules["limit"]


def document_row(
    meta: Mapping[str, Any], document: ExtractedDocument, spans: Sequence[Span], parser: str
) -> dict[str, Any]:
    """The `rag.document` row: metadata from the rules, the parser, and the masking spans in `attrs`."""
    name, version = parser.split(" ", 1)
    attrs: dict[str, Any] = {key: meta[key] for key in ("published", "edition_date") if meta.get(key)}
    attrs |= {"pages": len(document.page_starts), "masking": [[s, e, token] for s, e, token in spans]}
    if document.note_markers:
        attrs["note_markers"] = document.note_markers
    return {
        "sha256": document.sha256,
        "source_uri": document.file_name,
        "title": meta["title"],
        "doc_type": meta["doc_type"],
        "lang": meta["lang"],
        "country": meta.get("country"),
        "doc_date": dt.date.fromisoformat(meta["doc_date"]) if meta.get("doc_date") else None,
        "sensitivity": meta["sensitivity"],
        "parser": name,
        "parser_version": version,
        "source_org": meta["source_org"],
        "data_terms": meta["data_terms"],
        "attrs": attrs,
    }


def _replacements(text: str, spans: Sequence[Span]) -> Callable[[str], str]:
    """A function masking any listed name, as the spans found it, in a derived string (context, path)."""
    found = sorted({text[s:e]: token for s, e, token in spans}.items(), key=lambda item: -len(item[0]))

    def apply(value: str) -> str:
        for name, token in found:
            value = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", token, value)
        return value

    return apply


def chunk_rows(
    document: ExtractedDocument, chunks: Sequence[Chunk], spans: Sequence[Span], lang: str, count: Callable[[str], int]
) -> list[ChunkRow]:
    """The `rag.chunk` rows for `chunks`: masked content, context and heading path; tokens counted. In a document
    with note markers, the BM25 text, the context and the heading path drop them; the content keeps them (A5, Q5)."""
    masked = _replacements(document.text, spans)
    apply = (lambda value: without_markers(masked(value))) if document.note_markers else masked
    index_text = without_markers if document.note_markers else str
    rows = []
    for chunk in chunks:
        content = masked_content(document.text, spans, chunk.char_start, chunk.char_end)
        rows.append(
            ChunkRow(
                chunk.seq,
                lang,
                [apply(part) for part in chunk.heading_path],
                chunk.page_from,
                chunk.page_to,
                content,
                " ".join(index_text(content).split()),
                apply(chunk.context) if chunk.context else None,
                count(content),
                chunk.char_start,
                chunk.char_end,
            )
        )
    return rows


def _store_row(conn: psycopg.Connection, row: Mapping[str, Any]) -> tuple[int, int, int]:
    """The document's id, and whether it was inserted or updated."""
    values = [Jsonb(row[c]) if c == "attrs" else row[c] for c in DOCUMENT_COLUMNS]
    existing = conn.execute(
        f"SELECT id, {', '.join(DOCUMENT_COLUMNS)} FROM rag.document WHERE sha256 = %s", [row["sha256"]]
    ).fetchone()
    if existing is None:
        placeholders = ", ".join(["%s"] * (len(DOCUMENT_COLUMNS) + 1))
        inserted = conn.execute(
            f"INSERT INTO rag.document (sha256, {', '.join(DOCUMENT_COLUMNS)}) VALUES ({placeholders}) RETURNING id",
            [row["sha256"], *values],
        ).fetchone()
        return inserted[0], 1, 0
    if tuple(existing[1:]) == tuple(row[c] for c in DOCUMENT_COLUMNS):
        return existing[0], 0, 0
    sets = ", ".join(f"{c} = %s" for c in DOCUMENT_COLUMNS)
    conn.execute(f"UPDATE rag.document SET {sets} WHERE id = %s", [*values, existing[0]])
    return existing[0], 0, 1


def _store_chunks(conn: psycopg.Connection, document_id: int, rows: Sequence[ChunkRow]) -> tuple[int, int, int]:
    existing = {
        r[0]: tuple(r[1:])
        for r in conn.execute(
            f"SELECT seq, {', '.join(CHUNK_COLUMNS)} FROM rag.chunk WHERE document_id = %s", [document_id]
        )
    }
    inserted = updated = 0
    for row in rows:
        values = astuple(row)[1:]
        if row.seq not in existing:
            placeholders = ", ".join(["%s"] * (len(CHUNK_COLUMNS) + 2))
            conn.execute(
                f"INSERT INTO rag.chunk (document_id, seq, {', '.join(CHUNK_COLUMNS)}) VALUES ({placeholders})",
                [document_id, row.seq, *values],
            )
            inserted += 1
        elif existing[row.seq] != values:
            sets = ", ".join(f"{c} = %s" for c in CHUNK_COLUMNS)
            conn.execute(
                f"UPDATE rag.chunk SET {sets} WHERE document_id = %s AND seq = %s", [*values, document_id, row.seq]
            )
            # Its embeddings are stale now, whatever changed; the embedding step fills the gap.
            conn.execute(
                "DELETE FROM rag.chunk_embedding e USING rag.chunk c"
                " WHERE e.chunk_id = c.id AND c.document_id = %s AND c.seq = %s",
                [document_id, row.seq],
            )
            updated += 1
    gone = sorted(set(existing) - {row.seq for row in rows})
    if gone:
        conn.execute("DELETE FROM rag.chunk WHERE document_id = %s AND seq = ANY(%s)", [document_id, gone])
    return inserted, updated, len(gone)


class GradedChunkError(ValueError):
    """A store that would change or delete a chunk with grades: refused before anything is written (F10, owner,
    2026-10-08)."""


# What a grade was given for: content, context, heading path, pages — positions in a stored tuple (content, context,
# heading path, page from, page to).
_GRADED_FIELDS = (("content", (0,)), ("context", (1,)), ("heading path", (2,)), ("pages", (3, 4)))
GRADED = """
SELECT c.seq, c.content, c.context, c.heading_path, c.page_from, c.page_to, count(*)
FROM rag.chunk c JOIN rag.document d ON d.id = c.document_id JOIN rag.eval_judgment j ON j.chunk_id = c.id
WHERE d.sha256 = %s GROUP BY c.id
"""


def graded_changes(
    source_uri: str, stored: Mapping[int, tuple], grades: Mapping[int, int], rows: Sequence[ChunkRow]
) -> list[str]:
    """One line per graded chunk (`grades`: seq → number of grades) that `rows` would change or delete: document,
    seq, number of grades, and which of content, context, heading path and pages would change. Chunks are matched by
    `seq`, so any earlier change in a document shifts content onto graded rows (F10)."""
    new = {row.seq: (row.content, row.context, list(row.heading_path), row.page_from, row.page_to) for row in rows}
    found = []
    for seq, count in sorted(grades.items()):
        head = f"{source_uri}: chunk seq {seq} has {count} grade{'' if count == 1 else 's'}; "
        if seq not in new:
            found.append(head + "it would be deleted")
            continue
        old = (*stored[seq][:2], list(stored[seq][2]), *stored[seq][3:])
        fields = [name for name, at in _GRADED_FIELDS if [old[i] for i in at] != [new[seq][i] for i in at]]
        if fields:
            found.append(head + f"its {', '.join(fields)} would change")
    return found


def graded_conflicts(conn: psycopg.Connection, document: Mapping[str, Any], rows: Sequence[ChunkRow]) -> list[str]:
    """`graded_changes` for a document as stored now (found by its SHA-256); none for a new document."""
    found = conn.execute(GRADED, [document["sha256"]]).fetchall()
    stored = {r[0]: tuple(r[1:6]) for r in found}
    return graded_changes(document["source_uri"], stored, {r[0]: r[6] for r in found}, rows)


def store_document(conn: psycopg.Connection, document: Mapping[str, Any], chunks: Sequence[ChunkRow]) -> dict[str, int]:
    """Write the document and its chunks in one transaction; return what changed. A store that would change or
    delete a graded chunk is refused before anything is written (`GradedChunkError`, F10)."""
    with conn.transaction():
        conflicts = graded_conflicts(conn, document, chunks)
        if conflicts:
            raise GradedChunkError("; ".join(conflicts))
        document_id, doc_inserted, doc_updated = _store_row(conn, document)
        inserted, updated, deleted = _store_chunks(conn, document_id, chunks)
    return {
        "documents_inserted": doc_inserted,
        "documents_updated": doc_updated,
        "chunks_inserted": inserted,
        "chunks_updated": updated,
        "chunks_deleted": deleted,
    }
