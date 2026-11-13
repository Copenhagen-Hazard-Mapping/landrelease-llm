# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's grading command (P4, Q2, owner, 2026-10-05): questions from a file outside the repository, the
pool from every method's top 10, shown blind in a seeded order, grades 0, 1 or 2 written at once, resumable.

Synthetic data only: the corpus of `test_retrieval_search`, scripted answers, a stand-in encoder. Tests
marked `db` use the test database at the head revision.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from test_retrieval_search import _seed, vector

from landrelease_llm.database import ConfigError
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.fusion import rrf
from landrelease_llm.retrieval.grade import (
    ChunkView,
    Question,
    blind_order,
    format_chunk,
    grade_chunks,
    grade_set,
    load_questions,
    pool,
    questions_file,
    store_question,
)
from landrelease_llm.retrieval.retrieve import retrieve
from landrelease_llm.retrieval.search import Hit

REPO = Path(__file__).resolve().parents[1]
VIEW = ChunkView(7, "A synthetic report", ("3. SURVEYED AREAS", "NORTH FIELD"), 4, 5, "Findings: markers.")


def _write(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_questions_are_read_from_json_lines_with_an_optional_no_answer_mark(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        json.dumps({"question": "What is a minefield?", "lang": "en"}),
        "",
        json.dumps({"question": "Who cleared the moon?", "lang": "en", "answer_expected": False}),
    )

    assert load_questions(path) == [
        Question("What is a minefield?", "en", True),
        Question("Who cleared the moon?", "en", False),
    ]


@pytest.mark.parametrize(
    "line",
    [
        '{"question": "No language?"}',
        "not json",
        '{"question": "", "lang": "en"}',
        '{"question": "Q?", "lang": "en", "answer_expected": 1}',
        '{"question": "Q?", "lang": "en", "author": "someone"}',
    ],
)
def test_a_bad_question_line_is_refused_naming_its_line(tmp_path: Path, line: str) -> None:
    path = _write(tmp_path, json.dumps({"question": "Fine.", "lang": "en"}), line)

    with pytest.raises(ValueError, match="line 2"):
        load_questions(path)


def test_the_questions_file_comes_from_env_and_never_from_inside_the_repository(tmp_path: Path) -> None:
    assert questions_file({"EVAL_QUESTIONS_FILE": str(tmp_path / "q.jsonl")}) == tmp_path / "q.jsonl"
    with pytest.raises(ConfigError, match="EVAL_QUESTIONS_FILE"):
        questions_file({})
    with pytest.raises(ConfigError, match="inside the repository"):
        questions_file({"EVAL_QUESTIONS_FILE": str(REPO / "questions.jsonl")})


def test_the_pool_is_the_union_of_each_methods_top_depth_in_first_appearance() -> None:
    rankings = {"bm25": [Hit(3, 9.0), Hit(1, 8.0), Hit(9, 1.0)], "dense": [Hit(1, 0.9), Hit(4, 0.8)], "rrf": []}

    assert pool(rankings, ["bm25", "dense", "rrf"], depth=2) == [3, 1, 4]


def test_the_blind_order_is_a_permutation_fixed_by_seed_and_question_not_by_input_order() -> None:
    ids = list(range(1, 21))

    first = blind_order(ids, seed=20261005, query_id=1)

    assert sorted(first) == ids
    assert blind_order(list(reversed(ids)), seed=20261005, query_id=1) == first
    assert blind_order(ids, seed=20261005, query_id=2) != first
    assert first != ids


def test_a_chunk_is_shown_with_document_headings_pages_and_text_but_no_method_rank_or_score() -> None:
    text = format_chunk(VIEW, number=2, total=5)

    for part in ("2/5", "A synthetic report", "3. SURVEYED AREAS", "NORTH FIELD", "4", "5", "Findings: markers."):
        assert part in text
    for hidden in ("bm25", "dense", "rrf", "rank", "score"):
        assert hidden not in text.lower()


def test_a_chunk_on_one_page_shows_page_not_a_range() -> None:
    """N3 (owner, 2026-10-06): `pages 40–40` read as a range."""
    text = format_chunk(ChunkView(7, "A synthetic report", ("NORTH FIELD",), 40, 40, "Findings."), number=1, total=1)

    assert "\npage 40\n" in text and "pages" not in text
    assert "\npages 4–5\n" in format_chunk(VIEW, number=1, total=1)


def _scripted(*answers: str) -> Iterator[str]:
    return iter(answers)


def test_grades_are_recorded_one_by_one_invalid_input_is_asked_again_and_s_skips() -> None:
    answers, shown, recorded = _scripted("x", "2", "", "s", "0"), [], []
    views = [VIEW, ChunkView(8, "T", (), None, None, "b"), ChunkView(9, "T", (), None, None, "c")]

    finished = grade_chunks(views, lambda _: next(answers), shown.append, lambda c, g: recorded.append((c, g)))

    assert finished is True
    assert recorded == [(7, 2), (9, 0)]
    assert sum("Please answer 0, 1, 2, s or q" in text for text in shown) == 2


def test_q_stops_grading_and_nothing_after_it_is_recorded() -> None:
    answers, recorded = _scripted("1", "q"), []
    views = [VIEW, ChunkView(8, "T", (), None, None, "b"), ChunkView(9, "T", (), None, None, "c")]

    finished = grade_chunks(views, lambda _: next(answers), lambda _: None, lambda c, g: recorded.append((c, g)))

    assert finished is False
    assert recorded == [(7, 1)]


@pytest.fixture
def corpus(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        _seed(conn)
    return empty_database_url


def _names(conn: psycopg.Connection) -> dict[int, str]:
    return dict(conn.execute("SELECT id, heading_path[1] FROM rag.chunk").fetchall())


@pytest.mark.db
def test_a_question_is_stored_once_with_its_set_author_language_and_mark(corpus: str) -> None:
    question = Question("Who cleared the moon?", "en", False)

    with psycopg.connect(corpus, connect_timeout=5) as conn:
        first = store_question(conn, "synthetic-v1", "owner", question)
        second = store_question(conn, "synthetic-v1", "owner", question)
        rows = conn.execute(
            "SELECT id, query_set, question, lang, author, answer_expected FROM rag.eval_query"
        ).fetchall()

    assert first == second
    assert rows == [(first, "synthetic-v1", "Who cleared the moon?", "en", "owner", False)]


@pytest.mark.db
def test_the_three_methods_run_with_the_defaults_dense_across_languages(corpus: str) -> None:
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        rankings = retrieve(conn, "minefield", "en", vector({0: 1.0}), load_defaults())
        names = _names(conn)

    assert sorted(names[hit.chunk_id] for hit in rankings["bm25"]) == ["c1", "c2", "c4"]
    assert [names[hit.chunk_id] for hit in rankings["dense"]] == ["c1", "c6", "c2", "c4", "c3"]
    assert rankings["rrf"] == rrf([rankings["bm25"], rankings["dense"]], k=60, depth=50)


def _grade(url: str, questions: list[Question], *answers: str) -> tuple[bool, list[str]]:
    """Grade with scripted answers; running out of answers fails the test."""
    script, shown = iter(answers), []
    with psycopg.connect(url, connect_timeout=5) as conn:
        finished = grade_set(
            conn,
            "synthetic-v1",
            "owner",
            questions,
            lambda _: vector({0: 1.0}),
            load_defaults(),
            lambda _: next(script),
            shown.append,
        )
    assert next(script, None) is None, "not every scripted answer was asked for"
    return finished, shown


@pytest.mark.db
def test_a_set_is_graded_blind_resumed_after_quitting_and_complete_after_the_last_grade(corpus: str) -> None:
    """Each question's pool is c1, c2, c3, c4 and c6 (the stand-in encoder makes dense the same for both)."""
    questions = [Question("minefield", "en"), Question("weather", "en", answer_expected=False)]

    finished, shown = _grade(corpus, questions, "2", "1", "s", "0", "1", "q")
    assert finished is False
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        assert conn.execute("SELECT query_id, count(*) FROM rag.eval_judgment GROUP BY 1").fetchall() == [(1, 4)]

    finished, _ = _grade(corpus, questions, "0", "0", "0", "0", "0", "0")
    assert finished is True
    finished, _ = _grade(corpus, questions)
    assert finished is True

    with psycopg.connect(corpus, connect_timeout=5) as conn:
        graded = conn.execute("SELECT query_id, count(*) FROM rag.eval_judgment GROUP BY 1 ORDER BY 1").fetchall()
        asked = conn.execute("SELECT count(*) FROM rag.eval_query").fetchone()[0]
    assert graded == [(1, 5), (2, 5)]
    assert asked == 2
    assert not any(method in text.lower() for text in shown for method in ("bm25", "dense", "rrf"))
