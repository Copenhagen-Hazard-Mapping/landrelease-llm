# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Embed the chunks in the development database that have no embedding yet — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.prose.embed)

Reads `DEV_DATABASE_URL` from `.env` (the URL passes the local guard). Loads the embedding model at its pinned revision
from `documents.json` (private: `PRIVATE_RULES_DIR`) (from the local cache: `HF_HUB_OFFLINE=1`, F3; the device is
sentence-transformers' own choice) and embeds context plus content of every chunk without an embedding for the model,
normalised. Shows counts and the time only; no text.

The model and its tokenizer are pinned to one revision in `documents.json`, a full commit hash (checked). Every command
that loads them — ingestion, embedding, `ask`, grading, evaluation — runs offline (`HF_HUB_OFFLINE=1` unless set
otherwise, F3), from the local Hugging Face cache. On a new machine, fetch the pinned revision once: run the ingestion
(the tokenizer) and the embedding (the model) each once with `HF_HUB_OFFLINE=0` in front of the command; after that
every command runs offline.
"""

import logging
import os
import sys
import time
from collections.abc import Callable
from typing import Any

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.prose.embedding import embed_missing, load_embedding_settings
from landrelease_llm.prose.ingest import QUIET_LOGGERS

logger = logging.getLogger("landrelease_llm.prose.embed")
BATCH_SIZE = 16


def load_model(name: str, revision: str) -> Any:
    """The model at exactly `revision`, without transformers' background download of a converted safetensors file.

    Owner's decision 2026-10-01: the pinned revision has only `pytorch_model.bin`, which transformers loads with
    `torch.load(weights_only=True)`; a safetensors file would come from an unmerged conversion pull request.
    """
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"  # read by transformers when it loads the weights
    from sentence_transformers import SentenceTransformer  # the `embeddings` extra; imported here only

    return SentenceTransformer(name, revision=revision)


def load_query_encoder() -> Callable[[str], list[float]]:
    """Encodes a question as the chunks were embedded: the pinned model, normalised (used by retrieval, P4)."""
    name, revision, _ = load_embedding_settings()
    model = load_model(name, revision)
    return lambda text: [float(x) for x in model.encode([text], normalize_embeddings=True)[0]]


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in (*QUIET_LOGGERS, "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    url = require_dev_url(read_env_file())
    name, revision, model_id = load_embedding_settings()
    model = load_model(name, revision)
    logger.info("%s at %s on %s", name, revision, model.device)
    started = time.perf_counter()
    with psycopg.connect(url, connect_timeout=5) as conn:
        added = embed_missing(
            conn,
            model_id,
            lambda texts: model.encode(list(texts), batch_size=BATCH_SIZE, normalize_embeddings=True),
            BATCH_SIZE,
        )
        chunks, embedded = conn.execute(
            "SELECT count(*), count(e.chunk_id) FROM rag.chunk c"
            " LEFT JOIN rag.chunk_embedding e ON e.chunk_id = c.id AND e.model_id = %s",
            [model_id],
        ).fetchone()
    logger.info(
        "embedded %d chunks in %.1f s; chunks %d, with an embedding for model %d: %d",
        added,
        time.perf_counter() - started,
        chunks,
        model_id,
        embedded,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
