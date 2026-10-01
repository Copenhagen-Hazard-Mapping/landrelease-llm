# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Lexical tagging: whole-word matches of taggable labels in the normalised chunk content.

Tests marked `db` use the test database at revision 0003, the synthetic report of `test_prose_store`
and three synthetic concepts.
"""

import dataclasses

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from test_prose_store import META, _rows, _seed_document_type, words

from landrelease_llm.prose.store import ChunkRow, chunk_rows, document_row, store_document
from landrelease_llm.prose.tagging import (
    chunks_per_label,
    compile_labels,
    frequent_labels,
    lexical_scores,
    tag_chunks,
)

ENTRY = "NORTH FIELD"
# (concept, label, label_norm, use_for_tagging)
LABELS = [
    ("T:minefield", "Minefield", "minefield", True),
    ("T:ap", "Anti-personnel", "anti personnel", True),
    ("T:field", "Field", "field", False),
]


def test_a_label_counts_its_whole_word_matches_in_the_normalised_content() -> None:
    patterns = compile_labels([("C-1", "anti personnel mine"), ("C-2", "mine")])

    scores = lexical_scores("Anti-personnel mines, an anti-personnel mine; a minefield. Mine!", patterns)

    assert scores == {"C-1": 1, "C-2": 2}


def test_the_matches_of_one_concepts_labels_add_up_and_a_concept_without_a_match_is_absent() -> None:
    patterns = compile_labels([("C-1", "uxo"), ("C-1", "unexploded ordnance"), ("C-2", "cluster munition")])

    assert lexical_scores("UXO, or unexploded   ordnance.", patterns) == {"C-1": 2}


def test_chunks_per_label_counts_the_chunks_a_label_matches_not_its_matches() -> None:
    patterns = compile_labels([("C-1", "mine"), ("C-2", "series")])

    assert chunks_per_label(["A mine, a mine.", "Nothing here.", "MINE"], patterns) == [2, 0]


def _seed_concepts(url: str) -> None:
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.execute("INSERT INTO ontology.scheme (id, title) VALUES ('T', 'Test tree')")
        for concept, label, norm, taggable in LABELS:
            conn.execute(
                "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth)"
                " VALUES (%s, 'T', 'entity', %s, %s, 1)",
                [concept, label, [label]],
            )
            conn.execute(
                "INSERT INTO ontology.concept_label (concept_id, label, label_norm, lang, label_type, use_for_tagging)"
                " VALUES (%s, %s, %s, 'en', 'pref', %s)",
                [concept, label, norm, taggable],
            )


def _chunk_rows() -> list[ChunkRow]:
    document, spans, chunks = _rows()
    return chunk_rows(document, chunks, spans, "en", words)


def _restore(url: str, rows: list[ChunkRow]) -> None:
    document, spans, _ = _rows()
    with psycopg.connect(url, connect_timeout=5) as conn:
        store_document(conn, document_row(META, document, spans, "pdfplumber 0.11.10"), rows)


@pytest.fixture
def stored(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "0003")
    _seed_document_type(empty_database_url)
    _seed_concepts(empty_database_url)
    _restore(empty_database_url, _chunk_rows())
    return empty_database_url


def _tag(url: str) -> dict[str, int]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return tag_chunks(conn)


def _tags(url: str) -> list[tuple]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(
            "SELECT c.heading_path[array_length(c.heading_path, 1)], t.concept_id, t.method, t.score"
            " FROM rag.chunk_concept t JOIN rag.chunk c ON c.id = t.chunk_id ORDER BY 1, 2, 3"
        ).fetchall()


def _execute(url: str, query: str) -> None:
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.execute(query)


@pytest.mark.db
def test_a_taggable_label_tags_its_chunk_lexically_and_a_non_taggable_one_never_does(stored: str) -> None:
    counts = _tag(stored)

    # "minefield" matches the entry only — "MINEFIELDS" in the chapter heading is another word;
    # "field" would match "NORTH FIELD" but may not tag.
    assert _tags(stored) == [(ENTRY, "T:ap", "lexical", 1.0), (ENTRY, "T:minefield", "lexical", 1.0)]
    assert counts == {"tags_inserted": 2, "tags_updated": 0, "tags_deleted": 0}


@pytest.mark.db
def test_a_second_run_changes_nothing(stored: str) -> None:
    _tag(stored)
    before = _tags(stored)

    assert _tag(stored) == {"tags_inserted": 0, "tags_updated": 0, "tags_deleted": 0}
    assert _tags(stored) == before


@pytest.mark.db
def test_a_label_that_stops_or_starts_tagging_takes_or_brings_its_tags(stored: str) -> None:
    _tag(stored)
    _execute(
        stored, "UPDATE ontology.concept_label SET use_for_tagging = NOT use_for_tagging WHERE concept_id <> 'T:ap'"
    )

    counts = _tag(stored)

    assert _tags(stored) == [(ENTRY, "T:ap", "lexical", 1.0), (ENTRY, "T:field", "lexical", 1.0)]
    assert counts == {"tags_inserted": 1, "tags_updated": 0, "tags_deleted": 1}


@pytest.mark.db
def test_a_changed_chunk_gets_its_scores_updated_and_loses_tags_that_no_longer_match(stored: str) -> None:
    _tag(stored)
    rows = _chunk_rows()
    entry = next(i for i, row in enumerate(rows) if row.heading_path[-1] == ENTRY)
    content = "Findings: a minefield, then a second minefield."
    rows[entry] = dataclasses.replace(rows[entry], content=content, content_norm=content)
    _restore(stored, rows)

    counts = _tag(stored)

    assert _tags(stored) == [(ENTRY, "T:minefield", "lexical", 2.0)]
    assert counts == {"tags_inserted": 0, "tags_updated": 1, "tags_deleted": 1}


@pytest.mark.db
def test_tags_of_other_methods_are_left_alone(stored: str) -> None:
    _execute(
        stored,
        "INSERT INTO rag.chunk_concept (chunk_id, concept_id, method, score)"
        " SELECT id, 'T:field', 'manual', NULL FROM rag.chunk WHERE seq = (SELECT min(seq) FROM rag.chunk)",
    )
    manual = [tag for tag in _tags(stored) if tag[2] == "manual"]

    _tag(stored)
    _tag(stored)

    assert [tag for tag in _tags(stored) if tag[2] == "manual"] == manual


@pytest.mark.db
def test_labels_tagging_more_chunks_than_the_threshold_are_listed_by_id_and_concept(stored: str) -> None:
    """Owner, 2026-10-01: each run lists the labels tagging more than 10 chunks, for review of generic labels."""
    with psycopg.connect(stored, connect_timeout=5) as conn:
        ids = dict(conn.execute("SELECT concept_id, id FROM ontology.concept_label").fetchall())
        listed, none = frequent_labels(conn, 0), frequent_labels(conn, 1)

    assert listed == [(ids["T:ap"], "T:ap", 1), (ids["T:minefield"], "T:minefield", 1)]
    assert none == []
