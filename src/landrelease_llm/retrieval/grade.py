# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's grading command (P4, Q2, owner, 2026-10-05) — run by the owner only.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.grade --query-set <name> --author <name>)

Questions come from `EVAL_QUESTIONS_FILE` in `.env`, a JSON-lines file outside the repository: `question`,
`lang`, and optionally `"answer_expected": false`. Each question is stored once in `rag.eval_query`. Its pool
is the union of every method's top `pool_depth`, shown blind — in an order fixed by the seed and the question,
without method, rank or score — with the document title, heading path, pages and the stored (masked) text. A
grade 0, 1 or 2 is written at once, so grading resumes where it stopped; `s` skips a chunk, `q` quits. A chunk
already graded for the question is not shown again, so a later method adds only its new pool members.
Grading runs against the development database (`DEV_DATABASE_URL`), at revision 0004 or later.
"""

import argparse
import functools
import json
import logging
import os
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

from landrelease_llm import limits
from landrelease_llm.database import ENV_FILE, ConfigError, read_env_file, require_dev_url
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.retrieve import retrieve
from landrelease_llm.retrieval.search import Hit
from landrelease_llm.safe_text import terminal_safe

logger = logging.getLogger("landrelease_llm.retrieval.grade")

QUESTIONS_KEY = "EVAL_QUESTIONS_FILE"
REPOSITORY = ENV_FILE.parent
GRADES = {"0": 0, "1": 1, "2": 2}
PROMPT = "Grade 0, 1 or 2 — s skips, q quits: "
REASK = "Please answer 0, 1, 2, s or q."
QUESTION_KEYS = {"question", "lang", "answer_expected"}


@dataclass(frozen=True)
class Question:
    question: str
    lang: str
    answer_expected: bool = True


@dataclass(frozen=True)
class ChunkView:
    chunk_id: int
    title: str
    heading_path: tuple[str, ...]
    page_from: int | None
    page_to: int | None
    content: str


def questions_file(env: Mapping[str, str]) -> Path:
    """The questions file from `.env`; refused if absent or inside the repository."""
    value = env.get(QUESTIONS_KEY)
    if not value:
        raise ConfigError(f"{QUESTIONS_KEY} is not set in .env; name a file outside the repository")
    path = Path(value).expanduser()
    if path.resolve().is_relative_to(REPOSITORY.resolve()):
        raise ConfigError(f"{QUESTIONS_KEY} {path} is inside the repository; the question set is the owner's data")
    return path


def load_questions(path: Path) -> list[Question]:
    """The questions, one JSON object per line; blank lines skipped; a bad line refused by its number."""
    limits.refuse_large(path, limits.JSONL_MAX_BYTES)
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            questions.append(_question(line, number))
    return questions


def _question(line: str, number: int) -> Question:
    try:
        item = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"line {number}: not JSON ({error.msg})") from error
    keys = set(item) if isinstance(item, dict) else None  # a malformed line is bad content, not a bad type
    if keys is None or keys - QUESTION_KEYS:
        raise ValueError(f"line {number}: an object with only {sorted(QUESTION_KEYS)} expected")
    text, lang, expected = item.get("question"), item.get("lang"), item.get("answer_expected", True)
    if not (isinstance(text, str) and text.strip() and isinstance(lang, str) and lang.strip()):
        raise ValueError(f"line {number}: 'question' and 'lang' must be non-empty strings")
    if expected is not True and expected is not False:  # JSON true or false only, not 1 or "yes"
        raise ValueError(f"line {number}: 'answer_expected' must be true or false")
    return Question(text, lang, expected)


def pool(rankings: Mapping[str, Sequence[Hit]], methods: Sequence[str], depth: int) -> list[int]:
    """The union of each method's top `depth`, in order of first appearance."""
    pooled: dict[int, None] = {}
    for method in methods:
        for hit in rankings[method][:depth]:
            pooled.setdefault(hit.chunk_id, None)
    return list(pooled)


def blind_order(chunk_ids: Sequence[int], seed: int, query_id: int) -> list[int]:
    """The chunks in an order fixed by the seed and the question, whatever order they came in."""
    order = sorted(chunk_ids)
    random.Random(f"{seed}:{query_id}").shuffle(order)
    return order


def pages_label(view: ChunkView) -> str:
    """`page 40` for one page, `pages 40–41` for a range (N3, owner, 2026-10-06)."""
    if view.page_from is None:
        return "pages unknown"
    return f"page {view.page_from}" if view.page_from == view.page_to else f"pages {view.page_from}–{view.page_to}"


def format_chunk(view: ChunkView, number: int, total: int) -> str:
    """One pool member as the owner sees it: no method, rank or score."""
    path = " > ".join(view.heading_path)
    pages = pages_label(view)
    return f"[{number}/{total}] {view.title}\n{path}\n{pages}\n\n{view.content}\n"


def grade_chunks(
    views: Sequence[ChunkView],
    ask: Callable[[str], str],
    show: Callable[[str], None],
    record: Callable[[int, int], None],
) -> bool:
    """Show each chunk and record its grade at once; `s` skips, `q` stops. True when every chunk was shown."""
    for number, view in enumerate(views, start=1):
        show(format_chunk(view, number, len(views)))
        answer = ask(PROMPT).strip().lower()
        while answer not in GRADES and answer not in {"s", "q"}:
            show(REASK)
            answer = ask(PROMPT).strip().lower()
        if answer == "q":
            return False
        if answer in GRADES:
            record(view.chunk_id, GRADES[answer])
    return True


def store_question(conn: psycopg.Connection, query_set: str, author: str, question: Question) -> int:
    """The question's ID in `rag.eval_query`, stored once per set; its language and mark follow the file."""
    query_id = conn.execute(
        "INSERT INTO rag.eval_query (query_set, question, lang, author, answer_expected) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (query_set, question) "
        "DO UPDATE SET lang = EXCLUDED.lang, answer_expected = EXCLUDED.answer_expected RETURNING id",
        [query_set, question.question, question.lang, author, question.answer_expected],
    ).fetchone()[0]
    conn.commit()
    return query_id


def _ungraded(conn: psycopg.Connection, query_id: int, chunk_ids: Sequence[int]) -> list[int]:
    graded = {
        row[0]
        for row in conn.execute(
            "SELECT chunk_id FROM rag.eval_judgment WHERE query_id = %s AND chunk_id = ANY(%s)",
            [query_id, list(chunk_ids)],
        )
    }
    return [chunk_id for chunk_id in chunk_ids if chunk_id not in graded]


def chunk_views(conn: psycopg.Connection, chunk_ids: Sequence[int]) -> list[ChunkView]:
    rows = conn.execute(
        "SELECT c.id, coalesce(d.title, d.source_uri), coalesce(c.heading_path, '{}'), c.page_from, c.page_to, "
        "c.content FROM rag.chunk c JOIN rag.document d ON d.id = c.document_id WHERE c.id = ANY(%s)",
        [list(chunk_ids)],
    ).fetchall()
    by_id = {row[0]: ChunkView(row[0], row[1], tuple(row[2]), row[3], row[4], row[5]) for row in rows}
    return [by_id[chunk_id] for chunk_id in chunk_ids]


def _record(conn: psycopg.Connection, query_id: int, chunk_id: int, grade: int) -> None:
    """One grade, committed at once."""
    conn.execute(
        "INSERT INTO rag.eval_judgment (query_id, chunk_id, grade) VALUES (%s, %s, %s)", [query_id, chunk_id, grade]
    )
    conn.commit()


def grade_set(
    conn: psycopg.Connection,
    query_set: str,
    author: str,
    questions: Sequence[Question],
    encode: Callable[[str], Sequence[float]],
    defaults: Mapping[str, Any],
    ask: Callable[[str], str],
    show: Callable[[str], None],
) -> bool:
    """Grade every question's ungraded pool members; True when none is left, False when the owner quit."""
    for number, question in enumerate(questions, start=1):
        query_id = store_question(conn, query_set, author, question)
        rankings = retrieve(conn, question.question, question.lang, encode(question.question), defaults)
        pooled = pool(rankings, defaults["methods"], defaults["pool_depth"])
        todo = _ungraded(conn, query_id, blind_order(pooled, defaults["shuffle_seed"], query_id))
        if not todo:
            continue
        show(f"\nQuestion {number} of {len(questions)}: {question.question}\n")
        if not grade_chunks(chunk_views(conn, todo), ask, show, functools.partial(_record, conn, query_id)):
            return False
    return True


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return "q"


def _show(text: str) -> None:
    sys.stdout.write(terminal_safe(text) + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    parser = argparse.ArgumentParser(description="Grade the retrieval pool of a question set (owner only).")
    parser.add_argument("--query-set", required=True)
    parser.add_argument("--author", required=True)
    args = parser.parse_args(argv)
    from landrelease_llm.prose.embed import QUIET_LOGGERS, load_query_encoder  # BGE-M3: the `embeddings` extra

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    env = read_env_file()
    url, questions = require_dev_url(env), load_questions(questions_file(env))
    encode = load_query_encoder()
    with psycopg.connect(url, connect_timeout=5) as conn:
        finished = grade_set(conn, args.query_set, args.author, questions, encode, load_defaults(), _ask, _show)
    logger.info("%s: %d questions; %s", args.query_set, len(questions), "all graded" if finished else "stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
