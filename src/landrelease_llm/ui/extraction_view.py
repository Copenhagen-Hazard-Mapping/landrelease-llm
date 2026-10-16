# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What the Extraction page shows (P5b, Gate 1 package D, owner, 2026-10-15), as pure functions over a run's files,
and the database status as one read-only query. `extraction_page.py` only lays them out.

- **Runs:** every directory of `EXTRACT_OUTPUT_DIR` with a `manifest.json`, and every pilot pass
  (`pilot-*/<pass>/manifest.json`); newest first by the manifest's `started`, a run without it last.
- **Older or partial runs never break the page** (owner, 2026-10-15): a value the manifest lacks is "—"; an
  `extraction.csv` without a needed column names the missing ones in place of the filters and the records table; a
  `metrics.json` without a key the headline table needs says so in place of the table.
- **The records** are `extraction.csv`'s rows in the columns `load` stores: no interim ID, no `source` (shown once as
  a caption from the manifest), no `ontology_sha256`, and no evidence — the file holds none, and nothing adds it.
- **The database status** (`DEV_DATABASE_URL`, local guard): one read-only transaction, one query. Nothing here
  writes a file or a row, or calls a model or a command.
"""

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
from psycopg import errors

from landrelease_llm.database import DEV_URL_KEY, ConfigError, GuardError, guard_local_url
from landrelease_llm.extraction import figure_data
from landrelease_llm.extraction.figures import FIGURES, STEMS
from landrelease_llm.extraction.load import RECORD_COLUMNS
from landrelease_llm.extraction.outputs import MANIFEST

METRICS = "metrics.json"
PILOT_PREFIX = "pilot-"
MISSING = "—"
NONE_VALUE, UNRESOLVED = "none", "unresolved"
SUMMARY = (  # label, path of keys in the manifest
    ("Model", ("model", "name")),
    ("Digest", ("model", "digest")),
    ("Prompt version", ("prompt_version",)),
    ("Code revision", ("code_revision",)),
    ("Selection", ("selection", "mode")),
    ("Extracted", ("counts", "extracted")),
    ("Failed", ("counts", "failed")),
    ("Started", ("started",)),
    ("Ended", ("ended",)),
)
FILTERS = (  # label, column, shown for an empty cell
    ("Event class", "event_class", NONE_VALUE),
    ("Weapon type", "weapon_type_label", UNRESOLVED),
    ("Province", "province", NONE_VALUE),
    ("Status", "status", NONE_VALUE),
)
FIGURE_LABELS = dict(  # a figure's tab, by stem (owner, 2026-10-15)
    zip(STEMS, ("Delivered", "Outcomes", "Confidence", "Weapon confusion", "Casualties by suicide attack"), strict=True)
)
NOT_EVALUATED = "Not evaluated"
OLDER_METRICS = "metrics.json from an older evaluate; run evaluate RUN_DIR"
NO_FIGURES = "No figures; run `figures RUN_DIR`"
NO_CSV = "No extraction.csv; resume the run"
NOT_CONFIGURED = "Database not configured"
NOT_APPLIED = "Schema extraction not applied"
STATUS_QUERY = (
    "SELECT r.source_key, r.loaded_at, c.run_id IS NOT NULL FROM extraction.runs r "
    "LEFT JOIN extraction.current c ON c.run_id = r.run_id AND c.source_key = r.source_key WHERE r.run_id = %s"
)


@dataclass(frozen=True)
class Run:
    """A run directory and its manifest; an unreadable manifest is empty, so every value shows "—"."""

    path: Path
    manifest: Mapping[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return str(self.manifest.get("run_id") or self.path.name)

    @property
    def started(self) -> str | None:
        return self.manifest.get("started")


def _value(manifest: Mapping[str, Any], keys: Sequence[str]) -> Any:
    found: Any = manifest
    for key in keys:
        if not isinstance(found, Mapping) or key not in found:
            return MISSING
        found = found[key]
    return MISSING if found is None else found


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON file's object; None when absent, unreadable or not an object."""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def run_dirs(output_dir: Path) -> list[Path]:
    """Every run directory and pilot pass under `output_dir`."""
    found = [path.parent for path in output_dir.glob(f"*/{MANIFEST}")]
    found += [path.parent for path in output_dir.glob(f"{PILOT_PREFIX}*/*/{MANIFEST}")]
    return sorted(set(found))


def newest_first(runs: Sequence[Run]) -> list[Run]:
    """By `started`, newest first; a run without it last, by its directory."""
    dated = sorted((run for run in runs if run.started), key=lambda run: str(run.started), reverse=True)
    return dated + sorted((run for run in runs if not run.started), key=lambda run: str(run.path))


def run_label(run: Run, output_dir: Path) -> str:
    place = run.path.relative_to(output_dir) if run.path.is_relative_to(output_dir) else run.path
    return f"{place} · {_value(run.manifest, ('selection', 'mode'))} · {_value(run.manifest, ('status',))}"


def summary(manifest: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The summary's labels and values; "—" for one the manifest lacks."""
    return [(label, str(_value(manifest, keys))) for label, keys in SUMMARY]


def source_line(manifest: Mapping[str, Any]) -> str:
    return str(_value(manifest, ("source",)))


def _stem_of(path: Path) -> str | None:
    """The figure a PNG is, by its file stem; None for a file `figures` does not write."""
    return next((stem for stem in STEMS if path.stem == stem or path.stem.startswith(f"{stem}_")), None)


def figure_files(run_dir: Path) -> list[Path]:
    """The run's PNG figures in the order f0, f1, f2, f3, f5; a stem's per-stratum files after each other."""
    directory = run_dir / FIGURES
    if not directory.is_dir():
        return []
    known = [(STEMS.index(stem), path.stem, path) for path in directory.glob("*.png") if (stem := _stem_of(path))]
    return [path for _, _, path in sorted(known)]


def figure_label(path: Path) -> str:
    """A figure's tab label, by its stem."""
    return FIGURE_LABELS[_stem_of(path) or ""]


def stratum_of(path: Path) -> str:
    """The stratum a figure is for; "" for one over the whole run."""
    stem = _stem_of(path) or ""
    return path.stem.removeprefix(stem).removeprefix("_")


def strata(metrics: Mapping[str, Any] | None) -> list[str]:
    """The strata the page offers: a sample's each, otherwise the one its selection names."""
    if not metrics or "strata" not in metrics or "selection" not in metrics:
        return []
    return [name for name, _ in figure_data.figure_strata(metrics)]


def headline(metrics: Mapping[str, Any] | None, stratum: str | None) -> list[dict[str, str]] | str:
    """The headline table's rows, or the message shown in its place."""
    if metrics is None:
        return NOT_EVALUATED
    try:
        return figure_data.headline_rows(metrics["strata"][stratum])
    except (KeyError, TypeError, AttributeError):
        return OLDER_METRICS


def read_records(path: Path) -> tuple[list[str], list[dict[str, str]]] | None:
    """`extraction.csv`'s columns and rows; None without the file."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or ()), rows


def missing_columns(columns: Sequence[str]) -> list[str]:
    """The columns the table or a filter needs that the file lacks."""
    return [column for column in RECORD_COLUMNS if column not in columns]


def older_columns(missing: Sequence[str]) -> str:
    return f"extraction.csv has an older column set; missing: {', '.join(missing)}"


def shown(row: Mapping[str, str], column: str, empty: str) -> str:
    return row.get(column) or empty


def filter_options(rows: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    """Per filter, the values the rows hold, an empty cell under its name."""
    return {label: sorted({shown(row, column, empty) for row in rows}) for label, column, empty in FILTERS}


def filtered(rows: Sequence[Mapping[str, str]], chosen: Mapping[str, Sequence[str]]) -> list[dict[str, str]]:
    """The rows every filter admits, in the table's columns; an empty choice admits all."""
    kept = [
        row
        for row in rows
        if all(not chosen.get(label) or shown(row, column, empty) in chosen[label] for label, column, empty in FILTERS)
    ]
    return [{column: row[column] for column in RECORD_COLUMNS} for row in kept]


def _status_text(found: tuple[str, Any, bool] | None) -> str:
    if found is None:
        return "Not loaded into the database"
    key, loaded_at, current = found
    standing = "the current run" if current else "not the current run"
    return f"Loaded {loaded_at.isoformat(timespec='minutes')}; {standing} of source {key}"


def database_status(env: Mapping[str, str], run_id: str) -> str:
    """Whether the run is in `extraction.runs`, when it was loaded, and whether it is its source's current run.
    One read-only transaction, one query."""
    url = env.get(DEV_URL_KEY)
    if not url:
        return NOT_CONFIGURED
    try:
        guard_local_url(url)
    except (ConfigError, GuardError) as error:
        return f"{NOT_CONFIGURED}: {error}"
    try:
        with psycopg.connect(url, connect_timeout=5) as conn:
            conn.read_only = True
            with conn.transaction():
                found = conn.execute(STATUS_QUERY, (run_id,)).fetchone()
    except errors.UndefinedTable:
        return NOT_APPLIED
    except psycopg.Error as error:
        return f"Database not reachable: {type(error).__name__}"
    return _status_text(found)
