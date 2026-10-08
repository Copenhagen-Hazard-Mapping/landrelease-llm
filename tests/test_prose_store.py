# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Storing prose documents and their chunks: metadata, masked chunk rows, idempotence, BM25.

Synthetic documents and invented names only. Tests marked `db` write into the test database at 0003.
"""

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.prose.chunking import chunk_document
from landrelease_llm.prose.masking import mask
from landrelease_llm.prose.reader import ExtractedDocument, TextLine
from landrelease_llm.prose.store import chunk_rows, document_row, load_document_rules, store_document

REPORT_RULE = {
    "kind": "report",
    "front_matter": "front matter",
    "chapter_size": 12.0,
    "chapters": 3,
    "section_pattern": r"^[A-Z]\.\s+.*Governorate$",
    "entry_marker": "Ref:",
    "field_labels": ["Area:", "Findings:"],
    "context_field": "Area:",
}
META = {
    "file": "report.pdf",
    "title": "A synthetic report",
    "doc_type": "vocab-document-type:report",
    "lang": "en",
    "country": "IQ",
    "published": "1992",
    "sensitivity": "public",
    "source_org": "A publisher",
    "data_terms": "publisher's copyright",
    "chunking": REPORT_RULE,
    "masking": True,
}
LINES = [
    "1. SECTION",
    "2. SECTION",
    "REMOVED",
    "A. PLACE Governorate",
    "NORTH FIELD",
    "Ref: 1",
    "Area: hillside where Karim Aziz lived",
    "Findings: Karim Aziz saw anti-personnel minefield markers.",
]


HEADINGS = LINES[:3]  # bold at the chapter size: sections count from 1 (F9)


def _document() -> ExtractedDocument:
    text, lines = "", []
    for line in LINES:
        if lines:
            text += "\n"
        heading = line in HEADINGS
        lines.append(TextLine(len(text), len(text) + len(line), 1, heading, 12.0 if heading else 10.0))
        text += line
    return ExtractedDocument("report.pdf", "a" * 64, text, lines, [0], 0)


def words(text: str) -> int:
    return len(text.split())


def _rows() -> tuple:
    document = _document()
    _, spans = mask(document.text, [["Karim Aziz"]])
    chunks = chunk_document(document, REPORT_RULE, words, 400)
    return document, spans, chunks


def test_the_committed_rules_describe_three_documents_with_types_terms_and_a_structure() -> None:
    rules = {rule["file"]: rule for rule in load_document_rules()}

    assert sorted(rules) == [
        "REMOVED_REMOVED.pdf",
        "IMAS_04.10_Ed.2_Am.13_Terms_Definitions_and_Abbreviations.pdf",
        "IMAS_07.11_Ed.2.pdf",
    ]
    assert {f: (r["doc_type"], r["chunking"]["kind"], r["masking"]) for f, r in rules.items()} == {
        "REMOVED_REMOVED.pdf": ("vocab-document-type:report", "report", True),
        "IMAS_04.10_Ed.2_Am.13_Terms_Definitions_and_Abbreviations.pdf": (
            "vocab-document-type:glossary",
            "glossary",
            False,
        ),
        "IMAS_07.11_Ed.2.pdf": ("vocab-document-type:standard", "numbered", False),
    }
    assert all(r["data_terms"] and r["lang"] == "en" for r in rules.values())


def test_the_document_row_carries_metadata_and_masking_spans_but_no_name() -> None:
    document, spans, _ = _rows()

    row = document_row(META, document, spans, "pdfplumber 0.11.10")

    assert {k: row[k] for k in ("sha256", "source_uri", "title", "doc_type", "lang", "country", "doc_date")} == {
        "sha256": "a" * 64,
        "source_uri": "report.pdf",
        "title": "A synthetic report",
        "doc_type": "vocab-document-type:report",
        "lang": "en",
        "country": "IQ",
        "doc_date": None,
    }
    assert (row["sensitivity"], row["source_org"], row["data_terms"], row["parser"], row["parser_version"]) == (
        "public",
        "A publisher",
        "publisher's copyright",
        "pdfplumber",
        "0.11.10",
    )
    assert row["attrs"]["published"] == "1992"
    assert row["attrs"]["masking"] == [[s, e, token] for s, e, token in spans]
    assert "Karim" not in str(row)


def test_chunk_rows_are_masked_in_content_context_and_heading_path_and_normalised_for_bm25() -> None:
    document, spans, chunks = _rows()

    rows = chunk_rows(document, chunks, spans, "en", words)

    entry = next(r for r in rows if r.heading_path[-1] == "NORTH FIELD")
    assert entry.content.endswith("Findings: [PERSON-1] saw anti-personnel minefield markers.")
    assert entry.context == "NORTH FIELD\nA. PLACE Governorate\nArea: hillside where [PERSON-1] lived"
    assert entry.content_norm == " ".join(entry.content.split())
    assert entry.token_count == words(entry.content)
    assert (entry.char_start, entry.char_end, entry.lang) == (chunks[-1].char_start, chunks[-1].char_end, "en")
    assert "Karim" not in str(rows)


def _seed_document_type(url: str) -> None:
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.execute("INSERT INTO ontology.scheme (id, title) VALUES ('vocab-document-type', 'Document type')")
        conn.execute(
            "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth) VALUES "
            "('vocab-document-type:report', 'vocab-document-type', 'document', 'report', '{report}', 1)"
        )


@pytest.fixture
def prose_database(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "0003")
    _seed_document_type(empty_database_url)
    return empty_database_url


def _store(url: str) -> dict[str, int]:
    document, spans, chunks = _rows()
    with psycopg.connect(url, connect_timeout=5) as conn:
        return store_document(
            conn,
            document_row(META, document, spans, "pdfplumber 0.11.10"),
            chunk_rows(document, chunks, spans, "en", words),
        )


def _rows_of(url: str, query: str) -> list[tuple]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(query).fetchall()


@pytest.mark.db
def test_a_document_and_its_chunks_are_stored_with_offsets_pages_headings_and_terms(prose_database: str) -> None:
    counts = _store(prose_database)

    assert _rows_of(prose_database, "SELECT sha256, title, doc_type, data_terms, sensitivity FROM rag.document") == [
        ("a" * 64, "A synthetic report", "vocab-document-type:report", "publisher's copyright", "public")
    ]
    stored = _rows_of(
        prose_database,
        "SELECT seq, char_start, char_end, page_from, page_to, heading_path, token_count FROM rag.chunk ORDER BY seq",
    )
    assert [row[5][-1] for row in stored] == [
        "1. SECTION",
        "2. SECTION",
        "A. PLACE Governorate",  # with `REMOVED`, heading only, at its start (group 4)
        "NORTH FIELD",
    ]
    assert all(row[3] == row[4] == 1 and row[1] < row[2] and row[6] > 0 for row in stored)
    assert counts == {
        "documents_inserted": 1,
        "documents_updated": 0,
        "chunks_inserted": 4,
        "chunks_updated": 0,
        "chunks_deleted": 0,
    }


@pytest.mark.db
def test_a_second_ingestion_of_the_same_document_changes_no_row(prose_database: str) -> None:
    _store(prose_database)
    before = _rows_of(prose_database, "SELECT * FROM rag.chunk ORDER BY seq")

    counts = _store(prose_database)

    assert _rows_of(prose_database, "SELECT * FROM rag.chunk ORDER BY seq") == before
    assert set(counts.values()) == {0}


@pytest.mark.db
def test_the_bm25_index_finds_the_stored_chunk(prose_database: str) -> None:
    _store(prose_database)

    # The index lives in schema rag (db/rag_schema.sql:193); to_bm25query resolves its name through
    # the search_path, as db/smoke_test.sql:3 sets it.
    with psycopg.connect(prose_database, connect_timeout=5) as conn:
        conn.execute("SET search_path = rag, public")
        found = conn.execute(
            "SELECT heading_path[array_length(heading_path, 1)] FROM rag.chunk WHERE lang = 'en' "
            "ORDER BY content_norm <@> to_bm25query('minefield markers', 'chunk_bm25_en') LIMIT 1"
        ).fetchall()

    assert found == [("NORTH FIELD",)]


def test_the_tokenizer_is_pinned_to_one_revision_and_the_limit_is_400() -> None:
    from landrelease_llm.prose.store import load_ingest_settings

    assert load_ingest_settings() == ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 400)
