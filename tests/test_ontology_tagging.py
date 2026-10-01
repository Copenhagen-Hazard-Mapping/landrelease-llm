# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Which labels may tag automatically, the allowlist, and the import report.

No database: candidates are built here; the report is written to a temporary directory.
"""

import json
from pathlib import Path

import pytest

from landrelease_llm.database import ConfigError
from landrelease_llm.ontology.report import excluded_flag_counts, report_dir, write_report
from landrelease_llm.ontology.rules import load_allowlist, load_denylist
from landrelease_llm.ontology.tagging import Candidate, allowlist_issues, decide, denylist_issues

MIN_LENGTH = 4


def _candidate(label: str, **changes: object) -> Candidate:
    fields = {"concept_id": "s:c", "label": label, "kind": "item_model", "status": "draft", "ambiguous": False}
    return Candidate(**{**fields, **changes})


def test_an_ordinary_label_of_four_characters_or_more_may_tag() -> None:
    assert decide(_candidate("Minefield"), set(), MIN_LENGTH) is None
    assert decide(_candidate("TM-4"), set(), MIN_LENGTH) is None


@pytest.mark.parametrize(
    ("candidate", "reason"),
    [
        (_candidate("PMN"), "shorter than 4 characters"),
        (_candidate("72-10"), "purely numeric"),
        (_candidate("Landmine", ambiguous=True), "ambiguous"),
        (_candidate("Incident", kind="grouping"), "grouping concept"),
        (_candidate("Old mine", status="deprecated"), "deprecated concept"),
    ],
)
def test_labels_that_may_not_tag_name_their_reason(candidate: Candidate, reason: str) -> None:
    assert decide(candidate, set(), MIN_LENGTH) == reason


def test_the_allowlist_lets_a_short_label_tag_only_the_concept_it_names() -> None:
    allowlist = {("pmn", "s:pmn")}

    assert decide(_candidate("PMN", concept_id="s:pmn"), allowlist, MIN_LENGTH) is None
    assert decide(_candidate("PMN", concept_id="s:pmn", ambiguous=True), allowlist, MIN_LENGTH) is None
    assert decide(_candidate("PMN", concept_id="s:other", ambiguous=True), allowlist, MIN_LENGTH) == "ambiguous"


def test_the_allowlist_never_overrides_grouping_or_deprecation() -> None:
    allowlist = {("pmn", "s:pmn")}

    assert decide(_candidate("PMN", concept_id="s:pmn", kind="grouping"), allowlist, MIN_LENGTH) == "grouping concept"
    assert decide(_candidate("PMN", concept_id="s:pmn", status="deprecated"), allowlist, MIN_LENGTH) == (
        "deprecated concept"
    )


def test_allowlist_entries_that_match_no_label_or_name_a_grouping_concept_are_reported() -> None:
    candidates = [_candidate("PMN", concept_id="s:pmn"), _candidate("Root", concept_id="s:root", kind="grouping")]
    entries = [
        {"label": "PMN", "concept": "s:pmn"},
        {"label": "PMN", "concept": "s:nowhere"},
        {"label": "Root", "concept": "s:root"},
    ]

    assert allowlist_issues(entries, candidates) == [
        "allowlist entry 'PMN' -> 's:nowhere' matches no label of that concept; not applied",
        "allowlist entry 'Root' -> 's:root' names a grouping concept; not applied",
    ]


def test_the_denylist_beats_the_allowlist_and_stops_only_the_concept_it_names() -> None:
    """Owner, 2026-10-01: the denylist names a label and the one concept it must never tag."""
    allowlist = {("pmn", "s:pmn")}

    assert decide(_candidate("PMN", concept_id="s:pmn"), allowlist, MIN_LENGTH, {("pmn", "s:pmn")}) == "denylisted"
    assert decide(_candidate("Series", concept_id="s:p5"), set(), MIN_LENGTH, {("series", "s:p5")}) == "denylisted"
    assert decide(_candidate("Series", concept_id="s:other"), set(), MIN_LENGTH, {("series", "s:p5")}) is None


def test_denylist_entries_that_match_no_label_of_their_concept_are_reported() -> None:
    entries = [{"label": "Series", "concept": "s:p5"}, {"label": "Series", "concept": "s:nowhere"}]

    assert denylist_issues(entries, [_candidate("Series", concept_id="s:p5")]) == [
        "denylist entry 'Series' -> 's:nowhere' matches no label of that concept; not applied"
    ]


def test_the_committed_allowlist_lets_pmn_tag_the_pmn_mine() -> None:
    assert load_allowlist() == [
        {
            "label": "PMN",
            "concept": "landmine:landmine|anti personnel mine|ap blast mine|ap pressure/contact blast mine|pmn mine",
        }
    ]


def test_the_committed_denylist_stops_four_generic_labels_tagging_their_concepts() -> None:
    """Owner, 2026-10-01: generic words that pass every rule and tag running text falsely."""
    av_blast = "landmine:landmine|anti vehicle / anti tank mine|av/at blast mine|av/at blast mine"
    assert load_denylist() == [
        {"label": "humanitarian", "concept": "ikmaa-actor:humanitarian"},
        {
            "label": "series",
            "concept": "landmine:landmine|anti personnel mine|ap fragmentation mine|directional fragmentation mine"
            "|p5 series mine",
        },
        {"label": "A mine", "concept": f"{av_blast}|topfmine a"},
        {"label": "system", "concept": f"{av_blast}|volcano mine system"},
    ]


def test_report_directory_comes_from_env_and_is_refused_inside_the_repository(tmp_path: Path) -> None:
    assert report_dir({"ONTOLOGY_REPORT_DIR": str(tmp_path)}) == tmp_path
    with pytest.raises(ConfigError) as excinfo:
        report_dir({})
    assert "ONTOLOGY_REPORT_DIR" in str(excinfo.value)
    inside = Path(__file__).resolve().parents[1] / "reports"
    with pytest.raises(ConfigError) as excinfo:
        report_dir({"ONTOLOGY_REPORT_DIR": str(inside)})
    assert "inside the repository" in str(excinfo.value)


def test_the_report_is_one_json_file_in_the_report_directory(tmp_path: Path) -> None:
    report = {
        "counts": {"labels_inserted": 2},
        "skipped_rows": 5,
        "issues": ["exception applied: 'A' / 'B' read as two nodes"],
        "excluded_labels": [{"concept_id": "s:c", "label": "PMN", "reason": "shorter than 4 characters"}],
        "allowlist_issues": [],
    }

    path = write_report(tmp_path / "ontology", report, "20260929T120000Z")

    assert path == tmp_path / "ontology" / "ontology-import-20260929T120000Z.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert [p.name for p in (tmp_path / "ontology").iterdir()] == ["ontology-import-20260929T120000Z.json"]


def test_excluded_labels_are_counted_by_their_flag_in_the_database() -> None:
    excluded = [
        {"concept_id": "s:a", "label": "PMN", "reason": "shorter than 4 characters"},
        {"concept_id": "s:b", "label": "1234", "reason": "purely numeric"},
        {"concept_id": "s:c", "label": "Gone", "reason": "ambiguous"},
    ]
    flags = {("s:a", "PMN"): False, ("s:b", "1234"): True, ("s:d", "Other"): True}

    assert excluded_flag_counts(excluded, flags) == {"listed": 3, "false": 1, "true": 1, "missing": 1}
