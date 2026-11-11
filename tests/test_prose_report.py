# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The ingestion's hyphen report (A6, Q4; owner, 2026-10-06): every hyphen decision of every document — word, page,
rule, result — in one JSON file per ingestion, in `PROSE_REPORT_DIR`, outside the repository. No database."""

import json
from pathlib import Path

import pytest

from landrelease_llm.database import ConfigError
from landrelease_llm.prose.reader import HyphenDecision
from landrelease_llm.prose.report import prose_report_dir, write_hyphen_report

REPO = Path(__file__).resolve().parents[1]


def test_the_report_directory_comes_from_env_and_is_refused_inside_the_repository(tmp_path: Path) -> None:
    assert prose_report_dir({"PROSE_REPORT_DIR": str(tmp_path)}) == tmp_path
    with pytest.raises(ConfigError, match="PROSE_REPORT_DIR"):
        prose_report_dir({})
    with pytest.raises(ConfigError, match="inside the repository"):
        prose_report_dir({"PROSE_REPORT_DIR": str(REPO / "outputs")})


def test_every_hyphen_decision_goes_into_one_json_file_per_ingestion(tmp_path: Path) -> None:
    decisions = {
        "report.pdf": [
            HyphenDecision(8, "man's", "land", "hyphen kept", "man's-land"),
            HyphenDecision(43, "Yedland", "Zedland", "capitalised continuation", "Yedland-Zedland"),
        ],
        "glossary.pdf": [HyphenDecision(25, "under", "writing", "joined-words list", "underwriting")],
    }

    path = write_hyphen_report(tmp_path / "prose", decisions, "20261006T120000Z")

    assert path == tmp_path / "prose" / "prose-hyphenation-20261006T120000Z.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "report.pdf": [
            {"page": 8, "word": "man's-land", "rule": "hyphen kept", "result": "man's-land"},
            {"page": 43, "word": "Yedland-Zedland", "rule": "capitalised continuation", "result": "Yedland-Zedland"},
        ],
        "glossary.pdf": [{"page": 25, "word": "under-writing", "rule": "joined-words list", "result": "underwriting"}],
    }
