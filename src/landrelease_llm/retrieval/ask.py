# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The single-question command (P4, Q5, owner, 2026-10-05) — run by the owner, for a sanity check.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.ask "<question>" \\
        --lang <code> [--method bm25|dense|rrf] [--k 10] [--doc-type <concept ID>])
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.ask "<question>" \\
        --lang <code> --answer [--doc-type <concept ID>] [--code-revision <sha>])

One question against the development database, with the committed defaults; prints rank, score, document,
heading path, pages and the first 200 characters of each chunk. Nothing is stored. The language has no
default: language codes are parameters, never constants.

`--answer` (Gate 1) answers the question with the chat model instead, as the interface does, and records it
(`answer.terminal`); it retrieves as the interface does, so `--method` and `--k` do not go with it.
"""

import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.grade import ChunkView, chunk_views, pages_label
from landrelease_llm.retrieval.retrieve import retrieve
from landrelease_llm.retrieval.search import Hit
from landrelease_llm.safe_text import terminal_safe

SNIPPET = 200  # characters of the chunk shown


def format_row(rank: int, hit: Hit, view: ChunkView) -> str:
    """One ranked chunk on one line."""
    pages = pages_label(view)
    snippet = " ".join(view.content.split())[:SNIPPET]
    return terminal_safe(
        f"{rank}. {hit.score:.4f} | {view.title} | {' > '.join(view.heading_path)} | {pages} | {snippet}"
    )


def ask(
    conn: psycopg.Connection,
    question: str,
    lang: str,
    vector: Sequence[float],
    defaults: Mapping[str, Any],
    method: str,
    k: int,
    doc_types: Sequence[str] = (),
) -> list[tuple[Hit, ChunkView]]:
    """One method's top `k` for a question, each with its chunk."""
    if method not in defaults["methods"]:
        raise ValueError(f"unknown method {method!r}; one of {defaults['methods']}")
    hits = retrieve(conn, question, lang, vector, defaults, doc_types)[method][:k]
    return list(zip(hits, chunk_views(conn, [hit.chunk_id for hit in hits]), strict=True))


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    defaults = load_defaults()
    parser = argparse.ArgumentParser(description="Try one question against the development database (owner only).")
    parser.add_argument("question")
    parser.add_argument("--lang", required=True, help="the question's language code, for BM25")
    parser.add_argument("--method", choices=defaults["methods"], help="default rrf")
    parser.add_argument("--k", type=int, help="default 10")
    parser.add_argument("--doc-type", action="append", default=[], help="a document-type concept ID; repeatable")
    parser.add_argument("--answer", action="store_true", help="answer with the chat model and record it (Gate 1)")
    parser.add_argument("--code-revision", help="with --answer; else LANDRELEASE_CODE_REVISION")
    parser.add_argument("--model", help="with --answer: a model named in answer/rules/answer.json (M-06)")
    args = parser.parse_args(argv)
    if args.answer:
        if args.method is not None or args.k is not None:
            parser.error("--answer retrieves as the interface does; --method and --k do not go with it")
        from landrelease_llm.answer import terminal

        return terminal.main(args.question, args.lang, args.doc_type, args.code_revision, args.model)
    if args.code_revision is not None:
        parser.error("--code-revision goes with --answer only")
    if args.model is not None:
        parser.error("--model goes with --answer only")
    method = "rrf" if args.method is None else args.method
    k = 10 if args.k is None else args.k
    from landrelease_llm.prose.embed import QUIET_LOGGERS, load_query_encoder  # BGE-M3: the `embeddings` extra

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    url, encode = require_dev_url(read_env_file()), load_query_encoder()
    with psycopg.connect(url, connect_timeout=5) as conn:
        rows = ask(conn, args.question, args.lang, encode(args.question), defaults, method, k, args.doc_type)
    sys.stdout.write(f"{method}, top {k}: {len(rows)} chunks\n")
    for rank, (hit, view) in enumerate(rows, start=1):
        sys.stdout.write(format_row(rank, hit, view) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
