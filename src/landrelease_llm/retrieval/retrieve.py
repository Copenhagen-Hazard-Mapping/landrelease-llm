# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The three baseline methods with the committed defaults (P4, Q1, owner, 2026-10-05).

BM25 searches the question's language; dense search takes no language filter, so a question can find chunks
in any language (BGE-M3 is cross-lingual); RRF fuses the two. Sensitivity is always restricted to the
defaults' allowlist; document types, when given, restrict both searches.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import psycopg

from landrelease_llm.retrieval.fusion import rrf
from landrelease_llm.retrieval.search import Filters, Hit, bm25_search, dense_search


def retrieve(
    conn: psycopg.Connection,
    question: str,
    lang: str,
    vector: Sequence[float],
    defaults: Mapping[str, Any],
    doc_types: Sequence[str] = (),
) -> dict[str, list[Hit]]:
    """Each method's ranking for one question: `bm25`, `dense` and `rrf`."""
    filters = Filters(sensitivity=tuple(defaults["sensitivity"]), doc_types=tuple(doc_types))
    lexical = bm25_search(conn, question, dataclasses.replace(filters, lang=lang), defaults["depth"])
    semantic = dense_search(conn, vector, defaults["embedding_model_id"], filters, defaults["depth"])
    fused = rrf([lexical, semantic], defaults["rrf_k"], defaults["fused_depth"])
    return {"bm25": lexical, "dense": semantic, "rrf": fused}
