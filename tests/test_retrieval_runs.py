# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Retrieval-run records: stored with the ranked results in one transaction and read back unchanged (P4, Q3,
owner, 2026-10-05). Tests marked `db` use the test database at the head revision, the synthetic corpus of
`test_retrieval_search` and two synthetic questions.
"""

import datetime as dt
import importlib.metadata
import platform

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import errors
from test_retrieval_search import _seed

from landrelease_llm.retrieval.runs import RunRecord, library_versions, load_run, store_run
from landrelease_llm.retrieval.search import Hit

STARTED = dt.datetime(2026, 10, 5, 12, 0, tzinfo=dt.UTC)


def _record(**changes: object) -> RunRecord:
    fields = {
        "query_set": "synthetic-v1",
        "method": "rrf",
        "parameters": {"depth": 50, "rrf_k": 60, "fused_depth": 50},
        "embedding_model_id": 1,
        "code_revision": "abc1234",
        "library_versions": {"ranx": "0.3.21"},
        "metrics": {"mean": {"mrr@10": 0.5}},
        "started_at": STARTED,
        "finished_at": STARTED + dt.timedelta(seconds=3),
    }
    return RunRecord(**{**fields, **changes})


@pytest.fixture
def questions(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        _seed(conn)
        conn.execute(
            "INSERT INTO rag.eval_query (query_set, question, lang, author) VALUES "
            "('synthetic-v1', 'Where are the minefield markers?', 'en', 'owner'), "
            "('synthetic-v1', 'What is a minefield?', 'en', 'owner')"
        )
    return empty_database_url


def test_a_record_carries_the_exact_interpreter_version() -> None:
    assert _record().python_version == platform.python_version()


@pytest.mark.db
def test_a_run_is_stored_with_its_ranked_results_and_read_back_unchanged(questions: str) -> None:
    results = {1: [Hit(1, 0.5), Hit(2, 0.25)], 2: [Hit(4, 0.125)]}

    with psycopg.connect(questions, connect_timeout=5) as conn:
        run_id = store_run(conn, _record(), results)
    with psycopg.connect(questions, connect_timeout=5) as conn:
        stored = load_run(conn, run_id)

    assert stored == (_record(), results)


@pytest.mark.db
def test_a_bm25_run_needs_no_embedding_model(questions: str) -> None:
    with psycopg.connect(questions, connect_timeout=5) as conn:
        run_id = store_run(conn, _record(method="bm25", embedding_model_id=None), {1: [Hit(1, 2.5)]})
        assert load_run(conn, run_id)[0].embedding_model_id is None


@pytest.mark.db
def test_a_run_is_stored_whole_or_not_at_all(questions: str) -> None:
    with psycopg.connect(questions, connect_timeout=5) as conn, pytest.raises(errors.ForeignKeyViolation):
        store_run(conn, _record(), {1: [Hit(1, 0.5), Hit(999, 0.25)]})
    with psycopg.connect(questions, connect_timeout=5) as conn:
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM rag.retrieval_run), (SELECT count(*) FROM rag.retrieval_result)"
        ).fetchone()

    assert counts == (0, 0)


@pytest.mark.db
def test_the_library_versions_name_the_python_packages_and_the_database_extensions(questions: str) -> None:
    with psycopg.connect(questions, connect_timeout=5) as conn:
        versions = library_versions(conn)
        extensions = dict(
            conn.execute("SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_textsearch')")
        )

    assert versions == {
        "ranx": importlib.metadata.version("ranx"),
        "sentence-transformers": importlib.metadata.version("sentence-transformers"),
        "psycopg": importlib.metadata.version("psycopg"),
        "pgvector": extensions["vector"],
        "pg_textsearch": extensions["pg_textsearch"],
    }
