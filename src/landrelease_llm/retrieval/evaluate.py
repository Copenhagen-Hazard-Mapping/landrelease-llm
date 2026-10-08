# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The evaluation command (P4, Q6, owner, 2026-10-05) — run by the owner, once the set is graded.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.evaluate --query-set <name> \\
        --code-revision $(git rev-parse --short HEAD))

Runs `bm25`, `dense` and `rrf` with the committed defaults on every question of the set, stores one run per
method with its results and metrics, and prints the metrics side by side with the set's name, size and
authors. A question marked without an expected answer stays out of the metrics and is reported apart — its
top score and how many of its top chunks were graded relevant. A set in which an answer-expected question has
no chunk graded at the relevant grade is refused before anything runs; the three runs are stored together
or not at all. No parameter is tuned.
"""

import argparse
import datetime as dt
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.metrics import score_rankings, unjudged_share
from landrelease_llm.retrieval.retrieve import retrieve
from landrelease_llm.retrieval.runs import RunRecord, library_versions, store_run
from landrelease_llm.retrieval.search import Hit

logger = logging.getLogger("landrelease_llm.retrieval.evaluate")


@dataclass(frozen=True)
class EvalQuestion:
    query_id: int
    question: str
    lang: str
    answer_expected: bool
    author: str


def unanswerable(
    questions: Sequence[EvalQuestion], qrels: Mapping[int, Mapping[int, int]], relevant_grade: int
) -> list[int]:
    """The answer-expected questions without any chunk graded at `relevant_grade` or above."""
    return [
        q.query_id
        for q in questions
        if q.answer_expected and not any(grade >= relevant_grade for grade in qrels.get(q.query_id, {}).values())
    ]


def no_answer_report(
    rankings: Mapping[int, Sequence[Hit]],
    qrels: Mapping[int, Mapping[int, int]],
    query_ids: Sequence[int],
    relevant_grade: int,
    k: int,
) -> dict[int, dict[str, Any]]:
    """Per question without an expected answer: its top score (None without a hit) and its relevant top-k chunks."""
    report = {}
    for query_id in query_ids:
        hits, grades = rankings.get(query_id, []), qrels.get(query_id, {})
        report[query_id] = {
            "top_score": hits[0].score if hits else None,
            "relevant_in_top": sum(grades.get(hit.chunk_id, 0) >= relevant_grade for hit in hits[:k]),
        }
    return report


def format_table(query_set: str, questions: Sequence[EvalQuestion], means: Mapping[str, Mapping[str, float]]) -> str:
    """The set's name, size and authors; then one row per method, the metrics side by side."""
    expected = sum(q.answer_expected for q in questions)
    authors = ", ".join(sorted({q.author for q in questions}))
    header = (
        f"{query_set}: {len(questions)} questions, {expected} with an expected answer, "
        f"{len(questions) - expected} without; authors: {authors}"
    )
    lines = [header]
    columns = list(next(iter(means.values())))
    lines.append(f"{'method':<8}" + "".join(f"{column:>13}" for column in columns))
    lines += [f"{method:<8}" + "".join(f"{values[c]:>13.3f}" for c in columns) for method, values in means.items()]
    return "\n".join(lines)


def evaluate_set(
    conn: psycopg.Connection,
    query_set: str,
    code_revision: str,
    encode: Callable[[str], Sequence[float]],
    defaults: Mapping[str, Any],
    show: Callable[[str], None],
) -> dict[str, int]:
    """Run every method on the set, store one run per method, show the table; return the run IDs by method."""
    questions, qrels = _load_set(conn, query_set)
    missing = unanswerable(questions, qrels, defaults["relevant_grade"])
    if missing:
        raise ValueError(
            f"{len(missing)} question(s) with an expected answer have no chunk graded {defaults['relevant_grade']} "
            f"or higher (IDs {missing}); grade their pools or mark them without an expected answer"
        )
    started = dt.datetime.now(dt.UTC)
    rankings = _rank_all(conn, questions, encode, defaults)
    scored = {method: _score(questions, qrels, rankings[method], defaults) for method in defaults["methods"]}
    versions, finished = library_versions(conn), dt.datetime.now(dt.UTC)
    run_ids = {}
    with conn.transaction():
        for method in defaults["methods"]:
            model = None if method == "bm25" else defaults["embedding_model_id"]
            record = RunRecord(
                query_set, method, dict(defaults), model, code_revision, versions, scored[method], started, finished
            )
            run_ids[method] = store_run(conn, record, rankings[method])
    means = {method: scored[method]["mean"] | {UNJUDGED: scored[method][UNJUDGED]} for method in scored}
    show(format_table(query_set, questions, means))
    return run_ids


TOP = 10  # every metric cut is at 10 or below, as the pool depth (Q4): the top 10 is what grading judges
UNJUDGED = f"unjudged@{TOP}"


def _load_set(conn: psycopg.Connection, query_set: str) -> tuple[list[EvalQuestion], dict[int, dict[int, int]]]:
    rows = conn.execute(
        "SELECT id, question, lang, answer_expected, author FROM rag.eval_query WHERE query_set = %s ORDER BY id",
        [query_set],
    ).fetchall()
    if not rows:
        raise ValueError(f"no questions in query set {query_set!r}")
    if not any(row[3] for row in rows):
        raise ValueError(f"query set {query_set!r} has no question with an expected answer")
    qrels: dict[int, dict[int, int]] = {row[0]: {} for row in rows}
    for query_id, chunk_id, grade in conn.execute(
        "SELECT j.query_id, j.chunk_id, j.grade FROM rag.eval_judgment j "
        "JOIN rag.eval_query q ON q.id = j.query_id WHERE q.query_set = %s",
        [query_set],
    ):
        qrels[query_id][chunk_id] = grade
    return [EvalQuestion(*row) for row in rows], qrels


def _rank_all(
    conn: psycopg.Connection,
    questions: Sequence[EvalQuestion],
    encode: Callable[[str], Sequence[float]],
    defaults: Mapping[str, Any],
) -> dict[str, dict[int, list[Hit]]]:
    """Per method, each question's ranking."""
    rankings: dict[str, dict[int, list[Hit]]] = {method: {} for method in defaults["methods"]}
    for q in questions:
        for method, hits in retrieve(conn, q.question, q.lang, encode(q.question), defaults).items():
            rankings[method][q.query_id] = hits
    return rankings


def _score(
    questions: Sequence[EvalQuestion],
    qrels: Mapping[int, Mapping[int, int]],
    rankings: Mapping[int, Sequence[Hit]],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """One method's metrics over the answer-expected questions, the unjudged share, and the no-answer report."""
    expected = [q.query_id for q in questions if q.answer_expected]
    ids = {query_id: [hit.chunk_id for hit in rankings[query_id]] for query_id in expected}
    scores = score_rankings({q: qrels[q] for q in expected}, ids, defaults["metrics"], defaults["relevant_grade"])
    without = [q.query_id for q in questions if not q.answer_expected]
    return scores | {
        UNJUDGED: unjudged_share(qrels, ids, TOP),
        "no_answer": no_answer_report(rankings, qrels, without, defaults["relevant_grade"], TOP),
    }


def _show(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    parser = argparse.ArgumentParser(description="Evaluate BM25, dense and RRF on a graded question set (owner only).")
    parser.add_argument("--query-set", required=True)
    parser.add_argument(
        "--code-revision", required=True, help="the commit evaluated, e.g. $(git rev-parse --short HEAD)"
    )
    args = parser.parse_args(argv)
    from landrelease_llm.prose.embed import QUIET_LOGGERS, load_query_encoder  # BGE-M3: the `embeddings` extra

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    url, encode = require_dev_url(read_env_file()), load_query_encoder()
    with psycopg.connect(url, connect_timeout=5) as conn:
        try:
            run_ids = evaluate_set(conn, args.query_set, args.code_revision, encode, load_defaults(), _show)
        except ValueError as error:
            logger.error("refused: %s", error)
            return 1
    logger.info("stored runs: %s", ", ".join(f"{method} {run_id}" for method, run_id in run_ids.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
