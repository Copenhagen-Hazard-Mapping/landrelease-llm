# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""BM25 and dense search over `rag.chunk`, with metadata filters inside each query (P4, owner, 2026-10-05).

BM25 needs the query's language, which names its index; dense search does not, so a question in one language
can find chunks in another. Every filter sits inside the candidate query, so a selective filter cannot empty
the list. Scores are higher-is-better: BM25 the negated `<@>` score — `pg_textsearch` gives a chunk with a query
term a negative score and every other chunk 0 (owner's probe, 2026-10-05), so chunks scoring 0 are dropped;
dense the cosine similarity. The BM25 index is named schema-qualified, which `pg_textsearch` accepts (same
probe), so no `search_path` is set.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import psycopg


class Hit(NamedTuple):
    chunk_id: int
    score: float


@dataclass(frozen=True)
class Filters:
    """What a search may return. `sensitivity` is always restricted; the rest only when given."""

    sensitivity: tuple[str, ...]
    lang: str | None = None
    doc_types: tuple[str, ...] = ()
    document_ids: tuple[int, ...] = ()
    countries: tuple[str, ...] = ()


def bm25_index(lang: str) -> str:
    """The BM25 index of a language, named as `rag.ensure_bm25_index` names it
    (`migrations/versions/0002_multilingual.py:63`)."""
    return "chunk_bm25_" + re.sub(r"[^a-z0-9]", "_", lang.lower())


def filter_conditions(filters: Filters) -> tuple[list[str], dict[str, Any]]:
    """SQL conditions on `c` (chunk) and `d` (document), with their parameters; only the filters given."""
    given = {
        "sensitivity": ("d.sensitivity = ANY(%(sensitivity)s)", list(filters.sensitivity)),
        "lang": ("c.lang = %(lang)s", filters.lang),
        "doc_types": ("d.doc_type = ANY(%(doc_types)s)", list(filters.doc_types)),
        "document_ids": ("c.document_id = ANY(%(document_ids)s)", list(filters.document_ids)),
        "countries": ("d.country = ANY(%(countries)s)", list(filters.countries)),
    }
    present = {name: pair for name, pair in given.items() if pair[1] or name == "sensitivity"}
    return [condition for condition, _ in present.values()], {name: value for name, (_, value) in present.items()}


def bm25_search(conn: psycopg.Connection | None, query: str, filters: Filters, depth: int) -> list[Hit]:
    """Chunks matching at least one query term, best first; the language is required."""
    if filters.lang is None:
        raise ValueError("BM25 needs the query's language: each language has its own index")
    conditions, params = filter_conditions(filters)
    # The inner query takes the index's order; chunks without a query term score 0 and sort last, so the
    # outer filter drops them without shortening the list of those that match.
    sql = f"""
        SELECT id, -s FROM (
            SELECT c.id, c.content_norm <@> to_bm25query(%(query)s, %(index)s) AS s
            FROM rag.chunk c JOIN rag.document d ON d.id = c.document_id
            WHERE {" AND ".join(conditions)}
            ORDER BY s LIMIT %(depth)s
        ) ranked
        WHERE s < 0 ORDER BY s, id"""
    params |= {"query": query, "index": f"rag.{bm25_index(filters.lang)}", "depth": depth}
    return [Hit(*row) for row in conn.execute(sql, params)]


def dense_search(
    conn: psycopg.Connection, vector: Sequence[float], model_id: int, filters: Filters, depth: int
) -> list[Hit]:
    """Chunks nearest the query vector for one model, by cosine similarity, best first.

    `hnsw.iterative_scan = relaxed_order` lets the index keep scanning while filters reject candidates; its
    order is then only approximate, so the nearest are re-sorted exactly.
    """
    dims = _dimensions(conn, model_id)
    if len(vector) != dims:
        raise ValueError(f"the query vector has {len(vector)} dimensions; model {model_id} has {dims}")
    conditions, params = filter_conditions(filters)
    cast = f"vector({dims})"  # an integer from rag.embedding_model; the partial index is on this cast
    sql = f"""
        WITH nearest AS MATERIALIZED (
            SELECT c.id, e.embedding::{cast} <=> %(vector)s::{cast} AS distance
            FROM rag.chunk_embedding e
            JOIN rag.chunk c ON c.id = e.chunk_id JOIN rag.document d ON d.id = c.document_id
            WHERE e.model_id = %(model_id)s AND {" AND ".join(conditions)}
            ORDER BY distance LIMIT %(depth)s
        )
        SELECT id, 1 - distance FROM nearest ORDER BY distance, id"""
    params |= {"vector": "[" + ",".join(repr(float(x)) for x in vector) + "]", "model_id": model_id, "depth": depth}
    with conn.transaction():
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        return [Hit(*row) for row in conn.execute(sql, params)]


def _dimensions(conn: psycopg.Connection, model_id: int) -> int:
    row = conn.execute("SELECT dims FROM rag.embedding_model WHERE id = %s", [model_id]).fetchone()
    if row is None:
        raise ValueError(f"no embedding model {model_id} in rag.embedding_model")
    return int(row[0])
