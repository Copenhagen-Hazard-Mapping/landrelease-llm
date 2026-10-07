# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The ingestion's hyphen report (A6, Q4; owner, 2026-10-06): every line-end hyphen decision of every document —
the word as split, its page, the rule that decided it and the result — in one JSON file per ingestion, in
`PROSE_REPORT_DIR`, refused inside the repository like P2's report directory, so new documents can be reviewed.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from landrelease_llm.database import ENV_FILE, ConfigError
from landrelease_llm.prose.reader import HyphenDecision

REPORT_DIR_KEY = "PROSE_REPORT_DIR"
REPOSITORY = ENV_FILE.parent


def prose_report_dir(env: Mapping[str, str]) -> Path:
    """The report directory from `.env`; refused if absent or inside the repository."""
    value = env.get(REPORT_DIR_KEY)
    if not value:
        raise ConfigError(f"{REPORT_DIR_KEY} is not set in .env; name a directory outside the repository")
    directory = Path(value).expanduser()
    if directory.resolve().is_relative_to(REPOSITORY.resolve()):
        raise ConfigError(f"{REPORT_DIR_KEY} {directory} is inside the repository; reports hold source words")
    return directory


def write_hyphen_report(directory: Path, decisions: Mapping[str, Sequence[HyphenDecision]], stamp: str) -> Path:
    """Write `prose-hyphenation-<stamp>.json` in `directory`, creating it; return the path."""
    report = {
        file: [{"page": d.page, "word": f"{d.before}-{d.after}", "rule": d.rule, "result": d.result} for d in found]
        for file, found in decisions.items()
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"prose-hyphenation-{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
