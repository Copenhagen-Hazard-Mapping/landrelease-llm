# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The pilot (P5b, group 3): records from outside the sample by their own seed; thinking off twice and on once on
the same records; `pilot.json` with the time and failures per pass, the prompt tokens of the first call against the
later ones, the byte-identical replies of the two passes with thinking off, and the air-strike report. Made-up inputs
against a made-up Ollama."""

import json
from pathlib import Path

import pytest
from extraction_fixture import ONTOLOGY_RULES, concepts_file, write_inputs
from extraction_ollama import FIRST_PROMPT, LATER_PROMPT, TEXTS, FakeOllama, corpus, run_rules

from landrelease_llm.extraction.corpus import draw_sample
from landrelease_llm.extraction.pilot import pilot_selection, run_pilot
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.extraction.setup import RunInputs, Setup, prepare


def _setup(tmp_path: Path) -> Setup:
    return prepare(RunInputs(**write_inputs(tmp_path, corpus())), run_rules(), ONTOLOGY_RULES, [])


@pytest.fixture
def piloted(tmp_path: Path) -> tuple[Path, dict, FakeOllama]:
    fake = FakeOllama()
    pilot_dir = run_pilot(_setup(tmp_path), "rev1", fake.factory())
    return pilot_dir, json.loads((pilot_dir / "pilot.json").read_text(encoding="utf-8")), fake


def test_the_pilot_records_lie_outside_the_sample_and_are_drawn_by_their_own_seed(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    selection = pilot_selection(setup)
    assert set(selection.ids).isdisjoint(draw_sample(setup.records, setup.rules).ids)
    assert sorted(selection.ids) == ["R-1", "R-2", "R-3"]
    assert selection.detail == {"seed": setup.rules["pilot"]["seed"]}
    assert pilot_selection(setup) == selection


def test_the_pilot_runs_thinking_off_twice_and_on_once_on_the_same_records(
    piloted: tuple[Path, dict, FakeOllama],
) -> None:
    pilot_dir, report, fake = piloted
    assert [(p["name"], p["think"]) for p in report["passes"]] == [("off-1", False), ("off-2", False), ("on", True)]
    for name, think in (("off-1", False), ("off-2", False), ("on", True)):
        manifest = json.loads((pilot_dir / name / "manifest.json").read_text(encoding="utf-8"))
        assert (manifest["think"], manifest["selection"]["mode"]) == (think, "pilot")
        assert sorted(manifest["selection"]["ids"]) == ["R-1", "R-2", "R-3"]
    assert [body["think"] for body in fake.chat_bodies()] == [False] * 6 + [True] * 3


def test_pilot_json_reports_the_prompt_tokens_of_the_first_call_against_the_later_ones(
    piloted: tuple[Path, dict, FakeOllama],
) -> None:
    _, report, _ = piloted
    for entry in report["passes"]:
        assert entry["prompt_eval_count"] == {
            "first": FIRST_PROMPT,
            "later": {"min": LATER_PROMPT, "median": LATER_PROMPT, "max": LATER_PROMPT},
            "calls": [FIRST_PROMPT, LATER_PROMPT, LATER_PROMPT],
        }
        assert entry["prompt_eval_ms"] == {"first": 900.0, "later_median": 40.0}


def test_pilot_json_reports_time_and_failures_per_pass(piloted: tuple[Path, dict, FakeOllama]) -> None:
    _, report, _ = piloted
    for entry in report["passes"]:
        assert (entry["records"], entry["failed"]) == (3, 1)
        assert 0 <= entry["seconds_per_record"]["median"] <= entry["seconds_per_record"]["max"]


def test_pilot_json_counts_the_byte_identical_replies_of_the_two_passes_with_thinking_off(
    piloted: tuple[Path, dict, FakeOllama],
) -> None:
    _, report, _ = piloted
    assert report["determinism"] == {"compared": ["off-1", "off-2"], "records": 3, "byte_identical": 3}


def test_pilot_json_reports_the_models_concepts_for_the_records_chm_maps_under_the_uxo_block(
    piloted: tuple[Path, dict, FakeOllama],
) -> None:
    _, report, _ = piloted
    strikes = report["air_strikes"]
    assert strikes["uxo_block"] == {"stable_id": "E-3", "label": "blastIncident"}
    assert strikes["air_strike"] == {"stable_id": "E-4", "label": "airStrike"}
    model = {"stable_id": "E-4", "label": "airStrike"}
    assert strikes["records"] == [
        {
            "event_id": "R-2",
            "reference_value": "Air strike",
            "reference": [{"stable_id": "E-4", "label": "airStrike"}],
            "air_strike": True,
            "model": {"off-1": model, "off-2": model, "on": model},
        }
    ]
    assert strikes["counts"]["on"] == {"uxo_block": {"E-4 airStrike": 1}, "air_strike": {"E-4 airStrike": 1}}
    assert TEXTS["R-2"] not in json.dumps(report)  # no description


def test_pilot_json_names_the_attribution_the_workbooks_and_where_accuracy_comes_from(
    piloted: tuple[Path, dict, FakeOllama],
) -> None:
    _, report, _ = piloted
    assert report["source"].startswith("Source: Action on Armed Violence")
    assert sorted(report["workbooks"]) == ["Mines.xlsx", "Overview.xlsx", "Synonyms.xlsx", "Tree.xlsx"]
    assert report["code_revision"] == "rev1"
    assert "evaluate" in report["accuracy"]


def test_the_pilot_refuses_before_any_request_without_the_report_nodes(tmp_path: Path) -> None:
    inputs = write_inputs(tmp_path, corpus())
    inputs["concepts_file"].write_text(json.dumps(concepts_file()), encoding="utf-8")  # without `reports`
    setup = prepare(RunInputs(**inputs), run_rules(), ONTOLOGY_RULES, [])
    fake = FakeOllama()
    with pytest.raises(RunRefused, match="report_node_unset: reports.uxo_block"):
        run_pilot(setup, "rev1", fake.factory())
    assert fake.bodies == [] and list((tmp_path / "runs").iterdir()) == []


def test_the_pilot_runs_only_the_passes_named_and_still_compares_the_two_with_thinking_off(tmp_path: Path) -> None:
    fake = FakeOllama()
    pilot_dir = run_pilot(_setup(tmp_path), "rev1", fake.factory(), passes=("off-1", "off-2"))
    assert sorted(path.name for path in pilot_dir.iterdir()) == ["off-1", "off-2", "pilot.json"]
    report = json.loads((pilot_dir / "pilot.json").read_text(encoding="utf-8"))
    assert [p["name"] for p in report["passes"]] == ["off-1", "off-2"]
    assert report["determinism"] == {"compared": ["off-1", "off-2"], "records": 3, "byte_identical": 3}
    assert [body["think"] for body in fake.chat_bodies()] == [False] * 6


def test_a_pass_the_rules_file_does_not_name_is_refused_before_any_request(tmp_path: Path) -> None:
    fake = FakeOllama()
    with pytest.raises(ValueError, match="'off-3'"):
        run_pilot(_setup(tmp_path), "rev1", fake.factory(), passes=("off-1", "off-3"))
    assert fake.bodies == [] and list((tmp_path / "runs").iterdir()) == []
