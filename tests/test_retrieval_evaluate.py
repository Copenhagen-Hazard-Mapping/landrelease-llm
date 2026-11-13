# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The evaluation command (P4, Q6, owner, 2026-10-05) and the single-question command (Q5).

The evaluation runs every method on a graded question set, stores one run per method with its results and
metrics, and prints the metrics side by side with the set's name, size and author. A question marked without
an expected answer stays out of the metrics and is reported apart; a set with an answer-expected question that
has no chunk graded at the relevant grade is refused. Synthetic data only: the corpus of
`test_retrieval_search`, a stand-in encoder. Tests marked `db` use the test database at the head revision.
"""

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from test_retrieval_search import _seed, vector

from landrelease_llm.retrieval.ask import ask, format_row
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.evaluate import (
    EvalQuestion,
    evaluate_set,
    format_table,
    no_answer_report,
    unanswerable,
)
from landrelease_llm.retrieval.grade import ChunkView
from landrelease_llm.retrieval.metrics import score_rankings
from landrelease_llm.retrieval.runs import load_run
from landrelease_llm.retrieval.search import Hit

QUESTIONS = [
    EvalQuestion(1, "What is a minefield?", "en", True, "owner"),
    EvalQuestion(2, "Who cleared the moon?", "en", False, "owner"),
    EvalQuestion(3, "Where are the markers?", "en", True, "colleague"),
]


def test_an_answer_expected_question_without_a_relevant_grade_makes_the_set_unanswerable() -> None:
    qrels = {1: {10: 2, 11: 0}, 2: {12: 0}, 3: {13: 0}}

    assert unanswerable(QUESTIONS, qrels, relevant_grade=1) == [3]
    assert unanswerable(QUESTIONS, {1: {10: 1}, 3: {13: 2}}, relevant_grade=1) == []
    assert unanswerable(QUESTIONS, {1: {10: 1}, 3: {13: 1}}, relevant_grade=2) == [1, 3]


def test_a_question_without_an_expected_answer_reports_its_top_score_and_relevant_chunks() -> None:
    rankings = {2: [Hit(12, 0.71), Hit(14, 0.5), Hit(15, 0.4)], 4: []}
    qrels = {2: {12: 0, 14: 1}, 4: {}}

    assert no_answer_report(rankings, qrels, [2, 4], relevant_grade=1, k=10) == {
        2: {"top_score": 0.71, "relevant_in_top": 1},
        4: {"top_score": None, "relevant_in_top": 0},
    }


def test_the_table_names_the_set_its_size_and_authors_and_shows_the_methods_side_by_side() -> None:
    means = {
        "bm25": {"recall@5": 0.5, "recall@10": 0.75, "ndcg@10": 0.6, "mrr@10": 0.5, "unjudged@10": 0.0},
        "dense": {"recall@5": 0.25, "recall@10": 0.5, "ndcg@10": 0.4, "mrr@10": 0.333333, "unjudged@10": 0.1},
        "rrf": {"recall@5": 0.75, "recall@10": 1.0, "ndcg@10": 0.8, "mrr@10": 1.0, "unjudged@10": 0.05},
    }

    lines = format_table("synthetic-v1", QUESTIONS, means).splitlines()

    assert lines[0] == "synthetic-v1: 3 questions, 2 with an expected answer, 1 without; authors: colleague, owner"
    assert lines[1].split() == ["method", "recall@5", "recall@10", "ndcg@10", "mrr@10", "unjudged@10"]
    assert lines[2].split() == ["bm25", "0.500", "0.750", "0.600", "0.500", "0.000"]
    assert lines[3].split() == ["dense", "0.250", "0.500", "0.400", "0.333", "0.100"]
    assert lines[4].split() == ["rrf", "0.750", "1.000", "0.800", "1.000", "0.050"]


def test_a_ranked_row_shows_rank_score_document_headings_pages_and_the_first_200_characters_on_one_line() -> None:
    view = ChunkView(7, "A synthetic report", ("3. SURVEYED AREAS", "NORTH FIELD"), 4, 5, "Findings:\n" + "x" * 300)

    row = format_row(2, Hit(7, 0.123456), view)

    assert "\n" not in row
    assert row.startswith("2. 0.1235 | A synthetic report | 3. SURVEYED AREAS > NORTH FIELD | pages 4–5 | ")
    assert row.endswith("Findings: " + "x" * 190)


def test_a_ranked_row_on_one_page_shows_page_not_a_range() -> None:
    """N3 (owner, 2026-10-06)."""
    view = ChunkView(7, "A synthetic report", ("NORTH FIELD",), 40, 40, "Findings.")

    assert " | page 40 | " in format_row(1, Hit(7, 0.5), view)


@pytest.fixture
def graded(empty_database_url: str, alembic_config: Config) -> str:
    """Question 1 expects an answer: c1 graded 2, c4 graded 1, c3 graded 0; question 2 expects none."""
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        _seed(conn)
        conn.execute(
            "INSERT INTO rag.eval_query (query_set, question, lang, author, answer_expected) VALUES "
            "('synthetic-v1', 'minefield', 'en', 'owner', true), ('synthetic-v1', 'weather', 'en', 'owner', false)"
        )
        conn.execute(
            "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) "
            "SELECT q.id, c.id, g.grade FROM (VALUES ('minefield', 'c1', 2), ('minefield', 'c4', 1), "
            "('minefield', 'c3', 0), ('weather', 'c3', 0)) AS g (question, chunk, grade) "
            "JOIN rag.eval_query q ON q.question = g.question JOIN rag.chunk c ON c.heading_path[1] = g.chunk"
        )
    return empty_database_url


def _evaluate(url: str, shown: list[str] | None = None) -> dict[str, int]:
    sink = shown if shown is not None else []  # the caller's list itself, even when it is still empty
    with psycopg.connect(url, connect_timeout=5) as conn:
        return evaluate_set(conn, "synthetic-v1", "abc1234", lambda _: vector({0: 1.0}), load_defaults(), sink.append)


@pytest.mark.db
def test_an_evaluation_stores_one_run_per_method_with_results_for_every_question_and_its_metrics(
    graded: str,
) -> None:
    shown: list[str] = []
    run_ids = _evaluate(graded, shown)

    assert sorted(run_ids) == ["bm25", "dense", "rrf"]
    with psycopg.connect(graded, connect_timeout=5) as conn:
        runs = {method: load_run(conn, run_id) for method, run_id in run_ids.items()}
    for method, (record, results) in runs.items():
        assert (record.query_set, record.method, record.code_revision) == ("synthetic-v1", method, "abc1234")
        assert record.embedding_model_id == (None if method == "bm25" else 1)
        assert record.parameters == load_defaults()
        assert {"ranx", "pgvector", "pg_textsearch"} <= set(record.library_versions)
        assert sorted(results) == [1, 2]
        rankings = {query_id: [hit.chunk_id for hit in hits] for query_id, hits in results.items()}
        expected = score_rankings({1: _qrels(graded)[1]}, {1: rankings[1]}, load_defaults()["metrics"], 1)
        assert record.metrics["mean"] == pytest.approx(expected["mean"])
    assert "synthetic-v1: 2 questions, 1 with an expected answer, 1 without; authors: owner" in shown[0]


def _qrels(url: str) -> dict[int, dict[int, int]]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        rows = conn.execute("SELECT query_id, chunk_id, grade FROM rag.eval_judgment").fetchall()
    qrels: dict[int, dict[int, int]] = {}
    for query_id, chunk_id, grade in rows:
        qrels.setdefault(query_id, {})[chunk_id] = grade
    return qrels


@pytest.mark.db
def test_a_question_without_an_expected_answer_stays_out_of_the_metrics_and_is_reported_apart(graded: str) -> None:
    run_ids = _evaluate(graded)

    with psycopg.connect(graded, connect_timeout=5) as conn:
        record, results = load_run(conn, run_ids["dense"])

    assert set(record.metrics["per_query"]) == {"1"}
    assert set(record.metrics["no_answer"]) == {"2"}
    assert record.metrics["no_answer"]["2"] == {"top_score": pytest.approx(results[2][0].score), "relevant_in_top": 0}


@pytest.mark.db
def test_a_set_with_an_unanswerable_question_is_refused_naming_the_count_and_nothing_is_stored(graded: str) -> None:
    with psycopg.connect(graded, connect_timeout=5) as conn:
        conn.execute("UPDATE rag.eval_judgment SET grade = 0")

    with pytest.raises(ValueError, match="1 question"):
        _evaluate(graded)
    with psycopg.connect(graded, connect_timeout=5) as conn:
        assert conn.execute("SELECT count(*) FROM rag.retrieval_run").fetchone()[0] == 0


@pytest.mark.db
def test_an_unknown_question_set_is_refused(graded: str) -> None:
    with psycopg.connect(graded, connect_timeout=5) as conn, pytest.raises(ValueError, match="no-such-set"):
        evaluate_set(conn, "no-such-set", "abc1234", lambda _: vector({0: 1.0}), load_defaults(), lambda _: None)


@pytest.mark.db
def test_a_single_question_returns_each_methods_top_k_with_its_chunks_and_honours_the_document_type(
    graded: str,
) -> None:
    with psycopg.connect(graded, connect_timeout=5) as conn:
        names = dict(conn.execute("SELECT id, heading_path[1] FROM rag.chunk").fetchall())
        dense = ask(conn, "minefield", "en", vector({0: 1.0}), load_defaults(), "dense", 3)
        reports = ask(
            conn, "minefield", "en", vector({0: 1.0}), load_defaults(), "rrf", 10, ("vocab-document-type:report",)
        )

    assert [names[hit.chunk_id] for hit, _ in dense] == ["c1", "c6", "c2"]
    assert all(view.chunk_id == hit.chunk_id for hit, view in dense)
    assert {names[hit.chunk_id] for hit, _ in reports} == {"c1", "c2", "c3", "c6"}
