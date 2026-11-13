# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""F10 (owner, 2026-10-08): grades never silently move to other text.

Chunks are matched by `seq`, so a change early in a document shifts content onto later rows; the foreign key's
`RESTRICT` only stops deletes. A store that would change the content, context, heading path or pages of a chunk with
grades in `rag.eval_judgment`, or delete one, is refused before anything is written, naming document, seq and the
number of grades; the ingestion checks every document before it writes any. Tests marked `db` use the test database.
"""

import dataclasses
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from pdf_fixture import make_pdf
from test_prose_ingest import LINES, _meta
from test_prose_store import META, _rows, _seed_document_type, words

from landrelease_llm.prose import ingest
from landrelease_llm.prose.store import ChunkRow, chunk_rows, document_row, graded_changes, store_document

QUESTIONS = (
    "INSERT INTO rag.eval_query (query_set, question, lang, author) VALUES "
    "('synthetic-v1', 'Where are the minefield markers?', 'en', 'owner'), "
    "('synthetic-v1', 'Who saw the markers?', 'en', 'owner')"
)
ALL_CHUNKS = "SELECT seq, content, context, heading_path, page_from, page_to FROM rag.chunk ORDER BY document_id, seq"


# The comparison itself, without a database: stored fields by seq (content, context, heading path, page from, to).
STORED = {
    1: ("1. SECTION", None, ["1. SECTION"], 1, 1),
    2: ("Findings: markers.", "NORTH FIELD", ["3. SURVEYED AREAS", "NORTH FIELD"], 4, 5),
}


def _row(seq: int, content: str, context: str | None, path: list[str], pages: tuple[int, int]) -> ChunkRow:
    return ChunkRow(seq, "en", path, *pages, content, content, context, 1, 0, len(content))


def _as_stored() -> list[ChunkRow]:
    return [_row(seq, c, ctx, path, (a, b)) for seq, (c, ctx, path, a, b) in STORED.items()]


def test_an_unchanged_graded_chunk_and_a_changed_ungraded_one_are_no_conflict() -> None:
    rows = _as_stored()
    rows[0] = dataclasses.replace(rows[0], content="1. SECTION, changed")

    assert graded_changes("report.pdf", STORED, {2: 3}, rows) == []


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"content": "Findings: other."}, "content"),
        ({"context": "OTHER FIELD"}, "context"),
        ({"heading_path": ["3. SURVEYED AREAS", "OTHER FIELD"]}, "heading path"),
        ({"page_from": 3}, "pages"),
        ({"content": "Findings: other.", "page_to": 6}, "content, pages"),
    ],
)
def test_a_graded_chunk_that_would_change_is_named_with_its_document_seq_grades_and_fields(
    change: dict, named: str
) -> None:
    rows = _as_stored()
    rows[1] = dataclasses.replace(rows[1], **change)

    assert graded_changes("report.pdf", STORED, {2: 3}, rows) == [
        f"report.pdf: chunk seq 2 has 3 grades; its {named} would change"
    ]


def test_a_graded_chunk_that_would_be_deleted_is_named_and_one_grade_is_singular() -> None:
    assert graded_changes("report.pdf", STORED, {2: 1}, _as_stored()[:1]) == [
        "report.pdf: chunk seq 2 has 1 grade; it would be deleted"
    ]


@pytest.fixture
def graded(empty_database_url: str, alembic_config: Config) -> str:
    """The store fixture stored; its entry chunk (`NORTH FIELD`) graded for two questions."""
    command.upgrade(alembic_config, "head")
    _seed_document_type(empty_database_url)
    _restore(empty_database_url, _chunk_rows())
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        conn.execute(QUESTIONS)
        conn.execute(
            "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) SELECT q.id, c.id, 2 FROM rag.eval_query q, "
            "rag.chunk c WHERE c.heading_path[array_length(c.heading_path, 1)] = 'NORTH FIELD'"
        )
    return empty_database_url


def _chunk_rows() -> list[ChunkRow]:
    document, spans, chunks = _rows()
    return chunk_rows(document, chunks, spans, "en", words)


def _restore(url: str, rows: list[ChunkRow]) -> dict[str, int]:
    document, spans, _ = _rows()
    with psycopg.connect(url, connect_timeout=5) as conn:
        return store_document(conn, document_row(META, document, spans, "pdfplumber 0.11.10"), rows)


def _all(url: str) -> list[tuple]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(ALL_CHUNKS).fetchall()


def _entry(rows: list[ChunkRow]) -> int:
    return next(i for i, row in enumerate(rows) if row.heading_path[-1] == "NORTH FIELD")


@pytest.mark.db
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("content", "Findings: other text."),
        ("context", "ANOTHER FIELD"),
        ("heading_path", ["1. SECTION", "ANOTHER FIELD"]),
        ("page_to", 2),
    ],
)
def test_a_graded_chunk_that_would_change_is_refused_naming_document_seq_and_grades_and_nothing_is_written(
    graded: str, field: str, value: object
) -> None:
    rows = _chunk_rows()
    k = _entry(rows)
    rows[0] = dataclasses.replace(rows[0], page_to=3)  # an ungraded change in the same store: not written either
    rows[k] = dataclasses.replace(rows[k], **{field: value})
    before = _all(graded)

    with pytest.raises(ValueError, match=rf"report\.pdf: chunk seq {rows[k].seq} has 2 grades; .*would change"):
        _restore(graded, rows)

    assert _all(graded) == before


@pytest.mark.db
def test_deleting_a_graded_chunk_is_refused_with_the_same_message_not_only_by_the_database(graded: str) -> None:
    rows = _chunk_rows()
    k = _entry(rows)
    before = _all(graded)

    with pytest.raises(ValueError, match=rf"report\.pdf: chunk seq {rows[k].seq} has 2 grades; it would be deleted"):
        _restore(graded, rows[:k])

    assert _all(graded) == before


@pytest.mark.db
def test_a_change_to_an_ungraded_chunk_still_goes_through(graded: str) -> None:
    rows = _chunk_rows()
    rows[0] = dataclasses.replace(rows[0], page_to=3)

    counts = _restore(graded, rows)

    assert counts["chunks_updated"] == 1
    assert _all(graded)[0][5] == 3


@pytest.mark.db
def test_the_ingestion_refuses_before_writing_any_document_when_a_graded_chunk_would_change(
    empty_database_url: str,
    alembic_config: Config,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two reports; a grade on the second. Re-ingested with a smaller token limit, every chunk of both would be cut
    anew: the run is refused, and the first report — checked and clean — is not written either."""
    command.upgrade(alembic_config, "head")
    _seed_document_type(empty_database_url)
    second = [(f"{text} Again." if not bold and size == 12 else text, bold, size) for text, bold, size in LINES]
    (tmp_path / "first.pdf").write_bytes(make_pdf([LINES]))
    (tmp_path / "second.pdf").write_bytes(make_pdf([second]))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(ingest, "read_env_file", dict)
    monkeypatch.setattr(ingest, "require_dev_url", lambda env: empty_database_url)
    monkeypatch.setattr(ingest, "documents_dir", lambda env: tmp_path)
    monkeypatch.setattr(ingest, "prose_report_dir", lambda env: tmp_path)
    monkeypatch.setattr(ingest, "token_counter", lambda name, revision: lambda text: len(text.split()))
    monkeypatch.setattr(ingest, "load_document_rules", lambda: [_meta("first.pdf"), _meta("second.pdf")])
    monkeypatch.setattr(ingest, "load_marker_exceptions", dict)
    monkeypatch.setattr(ingest, "load_ingest_settings", lambda: ("tokenizer", "revision", 400))
    assert ingest.main() == 0
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        conn.execute(QUESTIONS)
        conn.execute(
            "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) SELECT min(q.id), c.id, 1 "
            "FROM rag.eval_query q, rag.chunk c JOIN rag.document d ON d.id = c.document_id "
            "WHERE d.source_uri = 'second.pdf' AND c.seq = 2 GROUP BY c.id"
        )
    before = _all(empty_database_url)
    monkeypatch.setattr(ingest, "load_ingest_settings", lambda: ("tokenizer", "revision", 2))

    with caplog.at_level("ERROR", logger="landrelease_llm.prose.ingest"):
        status = ingest.main()

    assert status == 1
    assert "second.pdf: chunk seq 2 has 1 grade; " in caplog.text
    assert _all(empty_database_url) == before
