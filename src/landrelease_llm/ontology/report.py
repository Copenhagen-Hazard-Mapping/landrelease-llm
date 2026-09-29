# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The ontology import's report: where it goes and how it is written.

The report carries CHM's labels, so it is written only to `ONTOLOGY_REPORT_DIR` from `.env`, and a
directory inside this repository is refused. One JSON file per import, named by its UTC time;
nothing else is written there.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from landrelease_llm.database import ENV_FILE, ConfigError

REPORT_DIR_KEY = "ONTOLOGY_REPORT_DIR"
REPOSITORY = ENV_FILE.parent


def report_dir(env: Mapping[str, str]) -> Path:
    """The report directory from `.env`; refused if absent or inside the repository."""
    value = env.get(REPORT_DIR_KEY)
    if not value:
        raise ConfigError(f"{REPORT_DIR_KEY} is not set in .env; name a directory outside the repository")
    directory = Path(value).expanduser()
    if directory.resolve().is_relative_to(REPOSITORY.resolve()):
        raise ConfigError(f"{REPORT_DIR_KEY} {directory} is inside the repository; reports carry CHM's labels")
    return directory


def write_report(directory: Path, report: Mapping[str, object], stamp: str) -> Path:
    """Write `report` as `ontology-import-<stamp>.json` in `directory`, creating it; return the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ontology-import-{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def excluded_flag_counts(
    excluded: Sequence[Mapping[str, str]], flags: Mapping[tuple[str, str], bool]
) -> dict[str, int]:
    """How the labels a report lists as not taggable stand in the database (VP.3).

    `flags` maps (concept ID, label) to `use_for_tagging`. Counts only: listed, false, true, and
    missing from the database. VP.3 holds when `true` and `missing` are both 0.
    """
    states = [flags.get((entry["concept_id"], entry["label"])) for entry in excluded]
    return {
        "listed": len(states),
        "false": sum(state is False for state in states),
        "true": sum(state is True for state in states),
        "missing": sum(state is None for state in states),
    }
