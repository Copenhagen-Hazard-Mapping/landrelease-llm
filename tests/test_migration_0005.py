# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Revision 0005: the answer record — `rag.answer` and `rag.answer_source` (Gate 1, Q5, owner, 2026-10-08).

Tests marked `db` run against the owner's local test container, each on a freshly created database, seeded as
revision 0003's tests seed it: one document with chunks 1 to 3.
"""

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from psycopg import errors
from test_migrations import SEED_0003, _execute, _rows, _snapshot

ANSWER = (
    "INSERT INTO rag.answer (question, lang, filters, retrieval, provider, base_url_host, model_requested, "
    "model_returned, prompt_version, answer_text, not_in_sources, citations, citations_outside, flags, "
    "prompt_tokens, completion_tokens, latency_ms, code_revision, error_class) VALUES ("
    "'What is cancellation?', 'en', '{\"doc_types\": []}', '{\"method\": \"rrf\", \"sources_k\": 10}', 'mistral', "
    "'api.mistral.ai', 'm-2506', 'm-2506', '2026-10-09.1', 'Cancellation [1] [4].', false, '{1,4}', '{4}', "
    "'{citation_outside_set}', 120, 7, 840, 'abc1234', NULL)"
)
FAILURE = (
    "INSERT INTO rag.answer (question, lang, provider, base_url_host, model_requested, prompt_version, latency_ms, "
    "code_revision, error_class) VALUES ('What is cancellation?', 'en', 'mistral', 'api.mistral.ai', 'm-2506', "
    "'2026-10-09.1', 60000, 'abc1234', 'ChatTimeout')"
)
SOURCES = (
    "INSERT INTO rag.answer_source (answer_id, n, rank, chunk_id, score, document_title, heading_path, page_from, "
    "page_to, sensitivity) VALUES {}"
)
SOURCE_ROWS = "(1, 1, 1, 2, 0.03, 'Title', '{A,B}', 4, 5, 'public'), (1, 2, 2, 3, 0.02, 'Title', '{C}', 6, 6, 'public')"


def _at_0005(url: str, alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0003")
    _execute(url, *SEED_0003)
    command.upgrade(alembic_config, "0005")


def test_revision_0005_follows_0004(alembic_config: Config) -> None:
    """The head moved to 0006 (P5b C); `test_migration_0006` asserts it."""
    scripts = ScriptDirectory.from_config(alembic_config)

    assert scripts.get_revision("0005").down_revision == "0004"


@pytest.mark.db
def test_an_answer_and_its_sources_are_stored_with_every_field(empty_database_url: str, alembic_config: Config) -> None:
    _at_0005(empty_database_url, alembic_config)

    _execute(empty_database_url, ANSWER, SOURCES.format(SOURCE_ROWS))

    assert _rows(
        empty_database_url,
        "SELECT question, lang, filters, retrieval, provider, base_url_host, model_requested, model_returned, "
        "prompt_version, answer_text, not_in_sources, citations, citations_outside, flags, prompt_tokens, "
        "completion_tokens, latency_ms, code_revision, error_class, asked_at IS NOT NULL FROM rag.answer",
    ) == [
        (
            "What is cancellation?",
            "en",
            {"doc_types": []},
            {"method": "rrf", "sources_k": 10},
            "mistral",
            "api.mistral.ai",
            "m-2506",
            "m-2506",
            "2026-10-09.1",
            "Cancellation [1] [4].",
            False,
            [1, 4],
            [4],
            ["citation_outside_set"],
            120,
            7,
            840,
            "abc1234",
            None,
            True,
        )
    ]
    assert _rows(
        empty_database_url,
        "SELECT n, rank, chunk_id, score, document_title, heading_path, page_from, page_to, sensitivity "
        "FROM rag.answer_source ORDER BY n",
    ) == [(1, 1, 2, 0.03, "Title", ["A", "B"], 4, 5, "public"), (2, 2, 3, 0.02, "Title", ["C"], 6, 6, "public")]


@pytest.mark.db
def test_a_failed_call_is_stored_with_its_error_class_and_no_answer_text(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0005(empty_database_url, alembic_config)

    _execute(empty_database_url, FAILURE)

    assert _rows(
        empty_database_url,
        "SELECT error_class, answer_text, model_returned, not_in_sources, citations, flags, prompt_tokens "
        "FROM rag.answer",
    ) == [("ChatTimeout", None, None, None, [], [], None)]


@pytest.mark.db
@pytest.mark.parametrize(
    "statement",
    [
        ANSWER.replace("'abc1234', NULL)", "'abc1234', 'ChatError')"),  # an error with answer text
        FAILURE.replace("'ChatTimeout')", "NULL)"),  # neither answer text nor error
        ANSWER.replace("'{citation_outside_set}'", "'{unknown_flag}'"),
        ANSWER.replace(", 840,", ", -1,"),
    ],
)
def test_an_inconsistent_answer_row_is_refused(empty_database_url: str, alembic_config: Config, statement: str) -> None:
    _at_0005(empty_database_url, alembic_config)

    with pytest.raises(errors.CheckViolation):
        _execute(empty_database_url, statement)


@pytest.mark.db
def test_a_source_number_and_rank_start_at_1_and_a_number_is_used_once(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0005(empty_database_url, alembic_config)
    _execute(empty_database_url, ANSWER, SOURCES.format("(1, 1, 1, 2, 0.03, 'Title', '{A}', 4, 5, 'public')"))

    for values, error in [
        ("(1, 1, 2, 3, 0.02, 'Title', '{C}', 6, 6, 'public')", errors.UniqueViolation),
        ("(1, 0, 2, 3, 0.02, 'Title', '{C}', 6, 6, 'public')", errors.CheckViolation),
        ("(1, 2, 0, 3, 0.02, 'Title', '{C}', 6, 6, 'public')", errors.CheckViolation),
    ]:
        with pytest.raises(error):
            _execute(empty_database_url, SOURCES.format(values))


@pytest.mark.db
def test_a_deleted_cited_chunk_leaves_the_record_readable_with_its_snapshot(
    empty_database_url: str, alembic_config: Config
) -> None:
    """Owner, 2026-10-08: a recorded answer must not block re-ingestion, unlike a grade (F10)."""
    _at_0005(empty_database_url, alembic_config)
    _execute(empty_database_url, ANSWER, SOURCES.format(SOURCE_ROWS))

    _execute(empty_database_url, "DELETE FROM rag.chunk WHERE id = 2")

    assert _rows(
        empty_database_url,
        "SELECT n, chunk_id, document_title, heading_path, page_from, page_to FROM rag.answer_source ORDER BY n",
    ) == [(1, None, "Title", ["A", "B"], 4, 5), (2, 3, "Title", ["C"], 6, 6)]


@pytest.mark.db
def test_deleting_an_answer_deletes_its_sources(empty_database_url: str, alembic_config: Config) -> None:
    _at_0005(empty_database_url, alembic_config)
    _execute(empty_database_url, ANSWER, SOURCES.format(SOURCE_ROWS))

    _execute(empty_database_url, "DELETE FROM rag.answer")

    assert _rows(empty_database_url, "SELECT count(*) FROM rag.answer_source") == [(0,)]


@pytest.mark.db
def test_downgrade_0005_restores_the_0004_catalog_and_a_second_upgrade_matches_the_first(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0004")
    at_0004 = _snapshot(empty_database_url)
    command.upgrade(alembic_config, "0005")
    at_0005 = _snapshot(empty_database_url)

    command.downgrade(alembic_config, "0004")
    assert _snapshot(empty_database_url) == at_0004

    command.upgrade(alembic_config, "0005")
    assert _snapshot(empty_database_url) == at_0005
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        tables = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'rag' AND tablename LIKE 'answer%' ORDER BY 1"
        ).fetchall()
    assert tables == [("answer",), ("answer_source",)]
