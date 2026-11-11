# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Ingest the prose documents into the development database — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.prose.ingest)

Reads `DOCUMENTS_DIR`, `MASK_NAMES_FILE`, `PROSE_REPORT_DIR` and `DEV_DATABASE_URL` from `.env` (the URL passes the
local guard). For each document in `documents.json` (private: `PRIVATE_RULES_DIR`): read (`read_source`: the owner's
joined-words list, and note markers where the rule has notes), chunk under the token limit counted with the BGE-M3
tokenizer at its pinned revision (from the local cache: `HF_HUB_OFFLINE=1`, F3), on the masked text where the rules say
so; store — one transaction per document. Shows counts only: chunks per document, token counts, what changed. No text,
no name; the download libraries' HTTP lines are silenced. Every hyphen decision of every document goes into one report
per ingestion in `PROSE_REPORT_DIR` (A6).
"""

import logging
import os
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, NamedTuple

import pdfplumber
import psycopg

from landrelease_llm import limits
from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.prose.chunking import StructureError, chunk_document
from landrelease_llm.prose.markers import load_marker_exceptions, read_source
from landrelease_llm.prose.masking import Span, load_names, mask, names_file
from landrelease_llm.prose.reader import ExtractedDocument, documents_dir, load_joined_words
from landrelease_llm.prose.report import prose_report_dir, write_hyphen_report
from landrelease_llm.prose.store import (
    ChunkRow,
    chunk_rows,
    document_row,
    graded_conflicts,
    load_document_rules,
    load_ingest_settings,
    store_document,
)
from landrelease_llm.safe_text import terminal_safe

logger = logging.getLogger("landrelease_llm.prose.ingest")
# The download libraries log every HTTP request at INFO; only our own count lines are wanted.
QUIET_LOGGERS = ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock")


def token_counter(tokenizer_name: str, revision: str) -> Callable[[str], int]:
    """Counts tokens with the named Hugging Face tokenizer at exactly `revision`, without special tokens."""
    from transformers import AutoTokenizer  # the `embeddings` extra; imported here only

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, revision=revision)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


class _Prepared(NamedTuple):
    meta: Mapping[str, Any]
    document: ExtractedDocument
    spans: list[Span]
    rows: list[ChunkRow]


def _prepare(meta: Mapping[str, Any], env: Mapping[str, str], count: Callable[[str], int], limit: int) -> _Prepared:
    """One document read, masked and chunked as it will be stored; `StructureError` for a report whose numbering
    is broken."""
    document, issues = read_source(
        documents_dir(env) / meta["file"],
        meta["chunking"],
        load_joined_words(),
        load_marker_exceptions().get(meta["file"], []),
    )
    for issue in issues:
        logger.warning("%s: %s", meta["file"], terminal_safe(issue))
    spans = mask(document.text, load_names(names_file(env)))[1] if meta["masking"] else []
    chunks = chunk_document(document, meta["chunking"], count, limit, spans)
    return _Prepared(meta, document, spans, chunk_rows(document, chunks, spans, meta["lang"], count))


def _log_counts(item: _Prepared, counts: Mapping[str, int], limit: int) -> None:
    tokens = [row.token_count for row in item.rows]
    logger.info(
        "%s: pages %d, note markers %d, hyphen decisions %d, chunks %d, tokens max %d, over %d tokens %d, "
        "masked occurrences %d; %s",
        item.meta["file"],
        len(item.document.page_starts),
        item.document.note_markers,
        len(item.document.hyphenation),
        len(item.rows),
        max(tokens, default=0),
        limit,
        sum(t > limit for t in tokens),
        len(item.spans),
        counts,
    )


def main() -> int:
    """Every document is prepared before anything is written: a report whose sections or items break their
    numbering refuses the run, naming the missing numbers, with no database connection opened and no report
    written (owner, 2026-10-07). Then every document is checked against the grades: a graded chunk that would change
    or be deleted refuses the run before any document is written, naming document, seq and grades (F10)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    env = read_env_file()
    url, reports = require_dev_url(env), prose_report_dir(env)
    tokenizer_name, revision, limit = load_ingest_settings()
    count = token_counter(tokenizer_name, revision)
    prepared = []
    for meta in load_document_rules():
        try:
            prepared.append(_prepare(meta, env, count, limit))
        except StructureError as error:
            logger.error("%s: refused, nothing written: %s", meta["file"], error)
            return 1
        except limits.InputTooLarge as error:  # the message names the file and the cap
            logger.error("refused, nothing written: %s", error)
            return 1
    parser = f"pdfplumber {pdfplumber.__version__}"
    documents = [document_row(item.meta, item.document, item.spans, parser) for item in prepared]
    with psycopg.connect(url, connect_timeout=5) as conn:
        conflicts = [
            c for item, row in zip(prepared, documents, strict=True) for c in graded_conflicts(conn, row, item.rows)
        ]
        for conflict in conflicts:
            logger.error("refused, nothing written: %s", conflict)
        if conflicts:
            return 1
        for item, row in zip(prepared, documents, strict=True):
            _log_counts(item, store_document(conn, row, item.rows), limit)
    hyphenation = {item.meta["file"]: item.document.hyphenation for item in prepared}
    path = write_hyphen_report(reports, hyphenation, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    logger.info("hyphen report: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
