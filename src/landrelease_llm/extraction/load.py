# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`load RUN_DIR [--current] [--replace]` (P5b, Gate 1 package C, owner, 2026-10-15): one complete run into schema
`extraction` (revision 0006) of the development database.

- **Reads** the manifest, `metrics.json` if present (else `runs.metrics` is NULL) and `extraction.csv`. Not stored per
  record: the interim-ID columns, `source` (the attribution line, stored once as `runs.attribution`) and
  `ontology_sha256` (in the manifest). An empty cell is NULL.
- **The source key** is the manifest's `source_key`; a manifest without one (every run before C) takes the rules'
  `corpus.source_key`, and the log says so.
- **Refused before any write**, every problem listed: the run not complete; `extraction.csv` missing, with other
  columns than `outputs.COLUMNS`, another row count than the manifest's, a repeated event ID, or a row of another
  run; `--current` on a run whose selection is not `all`; the run already loaded, without `--replace`. The file
  problems are found before connecting; the last one in the transaction, before its first write.
- **One transaction:** the run's row, its records and, with `--current`, the source key's current run commit
  together or not at all. `--replace` updates the run's row and deletes and inserts its records; `current` keeps
  pointing at it.
- **The connection** is a URL under the local guard; the command passes `DEV_DATABASE_URL`, the db tests the test
  database's. Logs give the run ID, the source key, counts and the current flag; never a value of a record, and of a
  database error only its class and constraint.
"""

import csv
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from landrelease_llm.database import guard_local_url
from landrelease_llm.extraction.outputs import COLUMNS, EXTRACTED, EXTRACTION, FAILED, MANIFEST
from landrelease_llm.extraction.problems import Problem, RunRefused, refuse_if_any
from landrelease_llm.extraction.run import ALL, COMPLETE
from landrelease_llm.extraction.schema import CONCEPT_FIELDS, COUNT_FIELDS

logger = logging.getLogger("landrelease_llm.extraction.load")

METRICS = "metrics.json"
NOT_STORED = ("run_id", *CONCEPT_FIELDS, "source", "ontology_sha256")
RECORD_COLUMNS = tuple(column for column in COLUMNS if column not in NOT_STORED)
RUN_COLUMNS = (
    "run_id",
    "source_key",
    "attribution",
    "code_revision",
    "prompt_version",
    "model",
    "model_digest",
    "selection",
    "started",
    "ended",
    "counts",
    "input_hashes",
    "manifest",
    "metrics",
)
FROM_MANIFEST, FROM_RULES = "the manifest", "the rules file"
OK, REFUSED, DATABASE_ERROR = 0, 1, 4


class Option(StrEnum):
    REPLACE = "replace"
    CURRENT = "current"


@dataclass(frozen=True)
class Plan:
    """What a load reads from a run directory; `columns` is None without `extraction.csv`."""

    run_dir: Path
    manifest: Mapping[str, Any]
    metrics: Mapping[str, Any] | None
    columns: tuple[str, ...] | None
    rows: tuple[Mapping[str, str], ...]
    source_key: str
    key_from: str

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> tuple[tuple[str, ...] | None, tuple[dict[str, str], ...]]:
    if not path.exists():
        return None, ()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = tuple(reader)
        return tuple(reader.fieldnames or ()), rows


def read_plan(run_dir: Path, rules: Mapping[str, Any]) -> Plan:
    """The run directory's files; a missing manifest raises `FileNotFoundError` (exit 2)."""
    manifest = _json(run_dir / MANIFEST)
    metrics = _json(run_dir / METRICS) if (run_dir / METRICS).exists() else None
    columns, rows = _csv(run_dir / EXTRACTION)
    own = manifest.get("source_key")
    key, origin = (own, FROM_MANIFEST) if own else (rules["corpus"]["source_key"], FROM_RULES)
    return Plan(run_dir, manifest, metrics, columns, rows, key, origin)


def _csv_problems(plan: Plan) -> list[Problem]:
    name, manifest = plan.run_id, plan.manifest
    if plan.columns is None:
        return [Problem("no_extraction_csv", name, f"no {EXTRACTION}; resume the run")]
    problems = []
    if plan.columns != COLUMNS:
        problems.append(Problem("columns_differ", name, f"{EXTRACTION} has other columns than this code writes"))
    expected = manifest["counts"][EXTRACTED] + manifest["counts"][FAILED]
    if len(plan.rows) != expected:
        problems.append(Problem("row_count", name, f"{len(plan.rows)} rows; the manifest counts {expected}"))
    ids = [row.get("event_id") for row in plan.rows]
    if len(set(ids)) != len(ids):
        problems.append(Problem("repeated_event_id", name, f"{len(ids) - len(set(ids))} repeated event ID(s)"))
    if any(row.get("run_id") != name for row in plan.rows):
        problems.append(Problem("run_id_differs", name, f"{EXTRACTION} holds rows of another run"))
    return problems


def file_problems(plan: Plan, options: frozenset[Option]) -> list[Problem]:
    """Everything that refuses a load and can be seen without the database."""
    manifest, problems = plan.manifest, []
    if manifest["status"] != COMPLETE:
        problems.append(Problem("run_incomplete", plan.run_id, f"status {manifest['status']!r}; resume it first"))
    problems += _csv_problems(plan)
    mode = manifest["selection"]["mode"]
    if Option.CURRENT in options and mode != ALL:
        problems.append(Problem("current_not_all", plan.run_id, f"selection {mode!r}: only a run of every record"))
    return problems


def run_values(plan: Plan) -> tuple[Any, ...]:
    """The run's row, in `RUN_COLUMNS` order."""
    manifest = plan.manifest
    return (
        plan.run_id,
        plan.source_key,
        manifest["source"],
        manifest["code_revision"],
        manifest["prompt_version"],
        manifest["model"]["name"],
        manifest["model"]["digest"],
        manifest["selection"]["mode"],
        manifest["started"],
        manifest["ended"],
        Jsonb(manifest["counts"]),
        Jsonb(manifest["inputs"]),
        Jsonb(manifest),
        Jsonb(plan.metrics) if plan.metrics is not None else None,
    )


def _cell(column: str, value: str) -> int | str | None:
    if value == "":
        return None
    return int(value) if column in COUNT_FIELDS else value


def record_values(plan: Plan) -> list[tuple[Any, ...]]:
    """One row per record: the run ID, the source key, then `RECORD_COLUMNS`; an empty cell NULL."""
    return [
        (plan.run_id, plan.source_key, *(_cell(column, row[column]) for column in RECORD_COLUMNS)) for row in plan.rows
    ]


def _placeholders(count: int) -> str:
    return ", ".join(["%s"] * count)


INSERT_RUN = f"INSERT INTO extraction.runs ({', '.join(RUN_COLUMNS)}) VALUES ({_placeholders(len(RUN_COLUMNS))})"
UPDATE_RUN = (
    f"UPDATE extraction.runs SET ({', '.join(RUN_COLUMNS[1:])}, loaded_at) = "
    f"({_placeholders(len(RUN_COLUMNS) - 1)}, now()) WHERE run_id = %s"
)
INSERT_RECORD = (
    f"INSERT INTO extraction.records (run_id, source_key, {', '.join(RECORD_COLUMNS)}) "
    f"VALUES ({_placeholders(len(RECORD_COLUMNS) + 2)})"
)
SET_CURRENT = (
    "INSERT INTO extraction.current (source_key, run_id) VALUES (%s, %s) "
    "ON CONFLICT (source_key) DO UPDATE SET run_id = EXCLUDED.run_id, set_at = now()"
)


def _insert_run(conn: psycopg.Connection, plan: Plan) -> None:
    conn.execute(INSERT_RUN, run_values(plan))


def _update_run(conn: psycopg.Connection, plan: Plan) -> None:
    conn.execute(UPDATE_RUN, (*run_values(plan)[1:], plan.run_id))


def _insert_records(conn: psycopg.Connection, plan: Plan) -> None:
    with conn.cursor() as cursor:
        cursor.executemany(INSERT_RECORD, record_values(plan))


def load_run(url: str, plan: Plan, options: frozenset[Option]) -> None:
    """One transaction; `RunRefused` before any write, every file problem listed first."""
    guard_local_url(url)
    refuse_if_any(file_problems(plan, options))
    with psycopg.connect(url, connect_timeout=5) as conn, conn.transaction():
        loaded = conn.execute("SELECT 1 FROM extraction.runs WHERE run_id = %s", (plan.run_id,)).fetchone()
        if loaded and Option.REPLACE not in options:
            raise RunRefused([Problem("already_loaded", plan.run_id, "loaded before; --replace replaces it")])
        conn.execute("DELETE FROM extraction.records WHERE run_id = %s", (plan.run_id,))
        write_run = _update_run if loaded else _insert_run
        write_run(conn, plan)
        _insert_records(conn, plan)
        if Option.CURRENT in options:
            conn.execute(SET_CURRENT, (plan.source_key, plan.run_id))


def _log_loaded(plan: Plan, options: frozenset[Option]) -> None:
    if plan.key_from == FROM_RULES:
        logger.info("  manifest has no source_key; using the rules file's %r", plan.source_key)
    failed = sum(1 for row in plan.rows if row["status"] == FAILED)
    current = "current" if Option.CURRENT in options else "not current"
    count, key = len(plan.rows), plan.source_key
    logger.info("loaded %s: source key %s, %d records (%d failed), %s", plan.run_id, key, count, failed, current)


def load_command(url: str, run_dir: Path, rules: Mapping[str, Any], options: frozenset[Option]) -> int:
    """0 loaded; 1 refused, nothing written; 4 a database error, rolled back. An unreadable input raises (exit 2)."""
    plan = read_plan(run_dir, rules)
    try:
        load_run(url, plan, options)
    except RunRefused as refused:
        for problem in refused.problems:
            logger.error("  %s", problem)
        logger.error("%d problem(s): %s not loaded, nothing written", len(refused.problems), plan.run_id)
        return REFUSED
    except psycopg.Error as exc:
        constraint = getattr(getattr(exc, "diag", None), "constraint_name", None)
        logger.error("database error, rolled back: %s%s", type(exc).__name__, f" ({constraint})" if constraint else "")
        return DATABASE_ERROR
    _log_loaded(plan, options)
    return OK
