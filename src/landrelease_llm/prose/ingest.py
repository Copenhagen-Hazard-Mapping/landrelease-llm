# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Ingest the prose documents into the development database — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.prose.ingest)

Reads `DOCUMENTS_DIR`, `MASK_NAMES_FILE` and `DEV_DATABASE_URL` from `.env` (the URL passes the local
guard). For each document in `rules/documents.json`: read, chunk under the token limit counted with the
BGE-M3 tokenizer at its pinned revision (downloaded on first use), on the masked text where the rules say
so; store — one transaction per document. Shows counts only: chunks per document, token counts, what
changed. No text, no name; the download libraries' HTTP lines are silenced.
"""

import logging
import sys
from collections.abc import Callable

import pdfplumber
import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.prose.chunking import chunk_document
from landrelease_llm.prose.masking import load_names, mask, names_file
from landrelease_llm.prose.reader import documents_dir, read_pdf
from landrelease_llm.prose.store import (
    chunk_rows,
    document_row,
    load_document_rules,
    load_ingest_settings,
    store_document,
)

logger = logging.getLogger("landrelease_llm.prose.ingest")
# The download libraries log every HTTP request at INFO; only our own count lines are wanted.
QUIET_LOGGERS = ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock")


def token_counter(tokenizer_name: str, revision: str) -> Callable[[str], int]:
    """Counts tokens with the named Hugging Face tokenizer at exactly `revision`, without special tokens."""
    from transformers import AutoTokenizer  # the `embeddings` extra; imported here only

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, revision=revision)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    env = read_env_file()
    url, directory = require_dev_url(env), documents_dir(env)
    tokenizer_name, revision, limit = load_ingest_settings()
    count = token_counter(tokenizer_name, revision)
    parser = f"pdfplumber {pdfplumber.__version__}"
    with psycopg.connect(url, connect_timeout=5) as conn:
        for meta in load_document_rules():
            document = read_pdf(directory / meta["file"])
            spans = mask(document.text, load_names(names_file(env)))[1] if meta["masking"] else []
            chunks = chunk_document(document, meta["chunking"], count, limit, spans)
            rows = chunk_rows(document, chunks, spans, meta["lang"], count)
            counts = store_document(conn, document_row(meta, document, spans, parser), rows)
            tokens = [row.token_count for row in rows]
            logger.info(
                "%s: pages %d, chunks %d, tokens max %d, over %d tokens %d, masked occurrences %d; %s",
                meta["file"],
                len(document.page_starts),
                len(rows),
                max(tokens, default=0),
                limit,
                sum(t > limit for t in tokens),
                len(spans),
                counts,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
