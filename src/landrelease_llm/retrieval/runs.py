# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Retrieval-run records in `rag.retrieval_run` and `rag.retrieval_result` (P4, Q3, owner, 2026-10-05).

A record carries the exact interpreter version by default. A run and its results are stored in one
transaction, so a failed store leaves nothing behind. JSON keys come back as strings.
"""

import datetime as dt
import importlib.metadata
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from landrelease_llm.retrieval.search import Hit


@dataclass(frozen=True)
class RunRecord:
    query_set: str
    method: str
    parameters: Mapping[str, Any]
    embedding_model_id: int | None
    code_revision: str
    library_versions: Mapping[str, str]
    metrics: Mapping[str, Any]
    started_at: dt.datetime
    finished_at: dt.datetime | None
    python_version: str = field(default_factory=platform.python_version)


RUN_COLUMNS = (
    "query_set",
    "method",
    "parameters",
    "embedding_model_id",
    "code_revision",
    "library_versions",
    "metrics",
    "started_at",
    "finished_at",
    "python_version",
)
JSON_COLUMNS = frozenset({"parameters", "library_versions", "metrics"})
PACKAGES = ("ranx", "sentence-transformers", "psycopg")
EXTENSIONS = {"vector": "pgvector", "pg_textsearch": "pg_textsearch"}  # extension name -> label in the record


def library_versions(conn: psycopg.Connection) -> dict[str, str]:
    """The versions a run depends on: the Python packages as installed, the database extensions as loaded."""
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    loaded = dict(
        conn.execute("SELECT extname, extversion FROM pg_extension WHERE extname = ANY(%s)", [list(EXTENSIONS)])
    )
    return versions | {label: loaded[extname] for extname, label in EXTENSIONS.items()}


def store_run(conn: psycopg.Connection, record: RunRecord, results: Mapping[int, Sequence[Hit]]) -> int:
    """Store a run and its ranked results per question in one transaction; return the run's ID."""
    placeholders = ", ".join(["%s"] * len(RUN_COLUMNS))
    with conn.transaction():
        run_id = conn.execute(
            f"INSERT INTO rag.retrieval_run ({', '.join(RUN_COLUMNS)}) VALUES ({placeholders}) RETURNING id",
            [_column(record, column) for column in RUN_COLUMNS],
        ).fetchone()[0]
        rows = [
            (run_id, query_id, rank, hit.chunk_id, hit.score)
            for query_id, hits in results.items()
            for rank, hit in enumerate(hits, start=1)
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO rag.retrieval_result (run_id, query_id, rank, chunk_id, score) "
                "VALUES (%s, %s, %s, %s, %s)",
                rows,
            )
    return run_id


def load_run(conn: psycopg.Connection, run_id: int) -> tuple[RunRecord, dict[int, list[Hit]]]:
    """A stored run and its ranked results per question, in rank order."""
    columns = ", ".join(RUN_COLUMNS)
    row = conn.execute(f"SELECT {columns} FROM rag.retrieval_run WHERE id = %s", [run_id]).fetchone()
    if row is None:
        raise LookupError(f"no retrieval run {run_id}")
    results: dict[int, list[Hit]] = {}
    ranked = conn.execute(
        "SELECT query_id, chunk_id, score FROM rag.retrieval_result WHERE run_id = %s ORDER BY query_id, rank",
        [run_id],
    )
    for query_id, chunk_id, score in ranked:
        results.setdefault(query_id, []).append(Hit(chunk_id, score))
    return RunRecord(**dict(zip(RUN_COLUMNS, row, strict=True))), results


def _column(record: RunRecord, column: str) -> Any:
    value = getattr(record, column)
    return Jsonb(value) if column in JSON_COLUMNS else value
