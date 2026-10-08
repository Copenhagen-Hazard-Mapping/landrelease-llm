# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The single-question command (P4, Q5, owner, 2026-10-05) — run by the owner, for a sanity check.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.ask "<question>" \\
        --lang <code> [--method bm25|dense|rrf] [--k 10] [--doc-type <concept ID>])

One question against the development database, with the committed defaults; prints rank, score, document,
heading path, pages and the first 200 characters of each chunk. Nothing is stored. The language has no
default: language codes are parameters, never constants.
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

SNIPPET = 200  # characters of the chunk shown


def format_row(rank: int, hit: Hit, view: ChunkView) -> str:
    """One ranked chunk on one line."""
    pages = pages_label(view)
    snippet = " ".join(view.content.split())[:SNIPPET]
    return f"{rank}. {hit.score:.4f} | {view.title} | {' > '.join(view.heading_path)} | {pages} | {snippet}"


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
    parser.add_argument("--method", choices=defaults["methods"], default="rrf")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--doc-type", action="append", default=[], help="a document-type concept ID; repeatable")
    args = parser.parse_args(argv)
    from landrelease_llm.prose.embed import QUIET_LOGGERS, load_query_encoder  # BGE-M3: the `embeddings` extra

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    url, encode = require_dev_url(read_env_file()), load_query_encoder()
    with psycopg.connect(url, connect_timeout=5) as conn:
        rows = ask(conn, args.question, args.lang, encode(args.question), defaults, args.method, args.k, args.doc_type)
    sys.stdout.write(f"{args.method}, top {args.k}: {len(rows)} chunks\n")
    for rank, (hit, view) in enumerate(rows, start=1):
        sys.stdout.write(format_row(rank, hit, view) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
