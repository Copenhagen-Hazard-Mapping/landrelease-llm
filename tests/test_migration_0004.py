# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Revision 0004: retrieval runs and their ranked results; grades 0 to 2; one question per set; the mark
for a question without an expected answer (P4, owner, 2026-10-05).

Tests marked `db` run against the owner's local test container, each on a freshly created database,
seeded as revision 0003's tests seed it: one document with chunks 1 to 3.
"""

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from psycopg import errors
from test_migrations import SEED_0003, _execute, _rows, _snapshot

QUESTION = (
    "INSERT INTO rag.eval_query (query_set, question, lang, author) "
    "VALUES ('synthetic-v1', 'What is a suspected hazardous area?', 'en', 'owner')"
)
RUN = (
    "INSERT INTO rag.retrieval_run (query_set, method, parameters, embedding_model_id, code_revision, "
    "python_version, library_versions, metrics, started_at, finished_at) VALUES ('synthetic-v1', 'rrf', "
    "'{\"rrf_k\": 60, \"depth\": 50}', 1, 'abc1234', '3.14.6', '{\"ranx\": \"0.3.21\"}', "
    "'{\"ndcg@10\": 0.5}', now(), now())"
)
RESULTS = "INSERT INTO rag.retrieval_result (run_id, query_id, rank, chunk_id, score) VALUES {}"


def _at_0004(url: str, alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0003")
    _execute(url, *SEED_0003)
    command.upgrade(alembic_config, "0004")


def test_revision_0004_follows_0003_and_is_the_head(alembic_config: Config) -> None:
    scripts = ScriptDirectory.from_config(alembic_config)

    assert scripts.get_current_head() == "0004"
    assert scripts.get_revision("0004").down_revision == "0003"


@pytest.mark.db
def test_a_run_is_stored_with_its_record_and_ranked_results(empty_database_url: str, alembic_config: Config) -> None:
    _at_0004(empty_database_url, alembic_config)

    _execute(empty_database_url, QUESTION, RUN, RESULTS.format("(1, 1, 1, 2, 0.9), (1, 1, 2, 1, 0.5)"))

    assert _rows(
        empty_database_url,
        "SELECT query_set, method, parameters, embedding_model_id, code_revision, python_version, "
        "library_versions, metrics FROM rag.retrieval_run",
    ) == [
        (
            "synthetic-v1",
            "rrf",
            {"rrf_k": 60, "depth": 50},
            1,
            "abc1234",
            "3.14.6",
            {"ranx": "0.3.21"},
            {"ndcg@10": 0.5},
        )
    ]
    ranking = "SELECT rank, chunk_id, score FROM rag.retrieval_result ORDER BY rank"
    assert _rows(empty_database_url, ranking) == [(1, 2, 0.9), (2, 1, 0.5)]


@pytest.mark.db
def test_a_ranking_holds_each_rank_and_each_chunk_once_and_ranks_start_at_1(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0004(empty_database_url, alembic_config)
    _execute(empty_database_url, QUESTION, RUN, RESULTS.format("(1, 1, 1, 1, 0.9)"))

    for values, error in [
        ("(1, 1, 1, 2, 0.8)", errors.UniqueViolation),
        ("(1, 1, 2, 1, 0.8)", errors.UniqueViolation),
        ("(1, 1, 0, 3, 0.8)", errors.CheckViolation),
    ]:
        with pytest.raises(error):
            _execute(empty_database_url, RESULTS.format(values))


@pytest.mark.db
def test_a_run_cannot_finish_before_it_started(empty_database_url: str, alembic_config: Config) -> None:
    _at_0004(empty_database_url, alembic_config)

    with pytest.raises(errors.CheckViolation):
        _execute(empty_database_url, RUN.replace("now(), now())", "now(), now() - interval '1 second')"))


@pytest.mark.db
def test_grades_are_0_1_or_2(empty_database_url: str, alembic_config: Config) -> None:
    _at_0004(empty_database_url, alembic_config)
    _execute(
        empty_database_url,
        QUESTION,
        "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) VALUES (1, 1, 0), (1, 2, 2)",
    )

    with pytest.raises(errors.CheckViolation):
        _execute(empty_database_url, "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) VALUES (1, 3, 3)")


@pytest.mark.db
def test_a_question_is_stored_once_per_set_and_may_expect_no_answer(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0004(empty_database_url, alembic_config)
    _execute(
        empty_database_url,
        QUESTION,
        QUESTION.replace("'synthetic-v1'", "'synthetic-v2'"),
        "INSERT INTO rag.eval_query (query_set, question, lang, author, answer_expected) "
        "VALUES ('synthetic-v1', 'Who cleared the moon?', 'en', 'owner', false)",
    )

    marks = "SELECT query_set, answer_expected FROM rag.eval_query ORDER BY id"
    assert _rows(empty_database_url, marks) == [("synthetic-v1", True), ("synthetic-v2", True), ("synthetic-v1", False)]
    with pytest.raises(errors.UniqueViolation):
        _execute(empty_database_url, QUESTION)


@pytest.mark.db
def test_a_deleted_chunk_takes_its_result_rows_but_a_graded_chunk_cannot_be_deleted(
    empty_database_url: str, alembic_config: Config
) -> None:
    """Owner, 2026-10-05: results are recomputable and the run's metrics stay; grades are human work."""
    _at_0004(empty_database_url, alembic_config)
    _execute(
        empty_database_url,
        QUESTION,
        RUN,
        RESULTS.format("(1, 1, 1, 1, 0.9), (1, 1, 2, 3, 0.5)"),
        "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) VALUES (1, 1, 2)",
    )

    _execute(empty_database_url, "DELETE FROM rag.chunk WHERE id = 3")

    assert _rows(empty_database_url, "SELECT rank, chunk_id FROM rag.retrieval_result") == [(1, 1)]
    assert _rows(empty_database_url, "SELECT metrics FROM rag.retrieval_run") == [({"ndcg@10": 0.5},)]
    with pytest.raises(errors.RestrictViolation):  # ON DELETE RESTRICT is SQLSTATE 23001, not 23503
        _execute(empty_database_url, "DELETE FROM rag.chunk WHERE id = 1")


@pytest.mark.db
def test_downgrade_0004_restores_the_0003_catalog_and_a_second_upgrade_matches_the_first(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0003")
    at_0003 = _snapshot(empty_database_url)
    command.upgrade(alembic_config, "0004")
    at_0004 = _snapshot(empty_database_url)

    command.downgrade(alembic_config, "0003")
    assert _snapshot(empty_database_url) == at_0003

    command.upgrade(alembic_config, "0004")
    assert _snapshot(empty_database_url) == at_0004
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        tables = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'rag' AND tablename LIKE 'retrieval%' ORDER BY 1"
        ).fetchall()
    assert tables == [("retrieval_result",), ("retrieval_run",)]
