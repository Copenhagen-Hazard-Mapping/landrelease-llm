# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The check command (P5b, group 2), end to end on a made-up tree, concepts file, crosswalk, gazetteer and corpus;
and the extraction's paths. Nothing here reads the developer's `.env`."""

import json
import logging
from pathlib import Path

import pytest
from extraction_fixture import (
    DISTRICT_TABLE,
    EVENTS,
    ONTOLOGY_RULES,
    concepts_file,
    extraction_rules,
    owner_crosswalk,
    record,
    write_boundaries,
    write_chm_sheet,
    write_corpus,
    write_tree,
)

from landrelease_llm.database import ConfigError
from landrelease_llm.extraction import __main__ as command
from landrelease_llm.extraction import paths
from landrelease_llm.extraction.check import CheckInputs, issue_breakdown, run_check, skipped_breakdown
from landrelease_llm.ontology.importer import Ontology
from landrelease_llm.ontology.parse import Parsed

CORPUS = [
    record("1", explosiveWeapon1="IED", perpetratorGroup="Northern army", intendedTarget="Soldiers"),
    record("2", explosiveWeapon1="IED, Mine", perpetratorGroup="unknown", intendedTarget="Not reported"),
    record("3", explosiveWeapon1="Mine", launchMethod="Mine", perpetratorGroup="Group X", intendedTarget="Soldiers"),
]
CORPUS_DEFAULTS = {"activationMethod": "Unclear", "unexploded": None, "admin1": "North"}


def _setup(tmp_path: Path, events: list | None = None, corpus: list | None = None) -> CheckInputs:
    tree = write_tree(tmp_path / "tree", events=events)
    write_chm_sheet(tree / "Overview.xlsx")
    (tmp_path / "concepts.json").write_text(json.dumps(concepts_file()), encoding="utf-8")
    (tmp_path / "crosswalk.json").write_text(json.dumps(owner_crosswalk()), encoding="utf-8")
    adm1, adm2 = write_boundaries(tmp_path)
    (tmp_path / "districts.json").write_text(json.dumps(DISTRICT_TABLE), encoding="utf-8")
    features = corpus if corpus is not None else CORPUS
    for feature in features:
        feature["properties"] = {**CORPUS_DEFAULTS, **feature["properties"]}
    return CheckInputs(
        ontology_dir=tree,
        concepts_file=tmp_path / "concepts.json",
        crosswalk_file=tmp_path / "crosswalk.json",
        corpus_file=write_corpus(tmp_path / "corpus.geojson", features),
        adm1_file=adm1,
        adm2_file=adm2,
        districts_file=tmp_path / "districts.json",
    )


def _rules() -> dict:
    rules = extraction_rules()
    rules["sample"] = {**rules["sample"], "expected_mine_stratum": 1}
    return rules


def _run(inputs: CheckInputs, caplog: pytest.LogCaptureFixture) -> tuple[int, str]:
    with caplog.at_level(logging.INFO, "landrelease_llm.extraction.check"):
        code = run_check(inputs, _rules(), ONTOLOGY_RULES, [])
    return code, caplog.text


def test_a_clean_setup_passes_with_every_section_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    code, text = _run(_setup(tmp_path), caplog)
    assert code == 0, text
    assert "nodes with a stable ID (column 'Node ID'): 14" in text
    assert "list weapon_type: 5 entries; for weapon_type" in text
    assert "list actor: 5 entries; for target, perpetrator" in text
    assert "D-1 Old Town -> P-N; spatial P-N" in text
    assert "D-5 Borderland -> P-S; spatial none" in text
    assert "districts in P-S (owner's table): 3" in text
    assert "fallback applied: perpetratorGroup 'Local gang': 'localGang' -> no_reference" in text
    assert "corpus: 3 records; mine stratum 1 (expected 1)" in text
    assert "compound values: 1 on 1 records; equal to CHM's marked rows: True" in text
    assert "AOAV values neither file covers: 0" in text
    assert "0 problem(s) that stop a run" in text
    assert "A made-up" not in text  # no description


def test_every_disagreement_with_the_spatial_assignment_is_listed_not_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code, text = _run(_setup(tmp_path), caplog)
    assert code == 0
    assert "owner's table and spatial assignment disagree on 1 district(s) (reported, not refused):" in text
    assert "D-5 Borderland: owner P-S, spatial none" in text


def test_without_the_district_table_the_spatial_result_is_shown_and_the_check_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = CheckInputs(**{**_setup(tmp_path).__dict__, "districts_file": None})
    code, text = _run(inputs, caplog)
    assert code == 1
    assert "D-5 Borderland -> -; spatial none" in text
    assert "districts in P-S (spatial): 2" in text
    assert "districts_file_unset" in text


def test_a_district_table_problem_fails_the_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inputs = _setup(tmp_path)
    table = json.loads(json.dumps(DISTRICT_TABLE))
    del table["districts"]["D-5"]
    inputs.districts_file.write_text(json.dumps(table), encoding="utf-8")
    code, text = _run(inputs, caplog)
    assert code == 1
    assert "district_missing: D-5: not in the owner's table" in text


def test_record_points_are_compared_with_the_boundaries_as_counts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corpus = [
        *CORPUS,  # three points in D-1 and P-N, admin1 North -> P-N
        record("4", point=(6.0, 6.0), admin1="South", perpetratorGroup="Group X", intendedTarget="Soldiers"),
        record("5", point=(50.0, 50.0), admin1="North", perpetratorGroup="Group X", intendedTarget="Soldiers"),
        record("6", point=(9.5, 0.5), admin1="Somewhere", perpetratorGroup="Group X", intendedTarget="Soldiers"),
    ]
    for feature in corpus[3:]:
        feature["properties"]["explosiveWeapon1"] = "IED"
    _, text = _run(_setup(tmp_path, corpus=corpus), caplog)
    assert "record points: 6 with a point, 0 without" in text
    assert "crosswalked admin1 equals the province holding the point: 3" in text
    assert "points in no province: 1; in no district: 2" in text  # (50, 50) and (9.5, 0.5)
    assert "admin1 P-S, point in P-N: 1" in text
    assert "admin1 P-N, point in no unit: 1" in text
    assert "admin1 no reference, point in P-N: 1" in text


def test_the_points_district_is_compared_through_the_owners_table_as_counts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corpus = [
        *CORPUS,  # three points in D-1 (P-N in the table) and the P-N polygon, admin1 North -> P-N
        # D-5's northern part lies in the P-N polygon; the owner's table puts D-5 in P-S.
        record("4", point=(7.0, 1.5), admin1="South", perpetratorGroup="Group X", intendedTarget="Soldiers"),
        record("5", point=(50.0, 50.0), admin1="North", perpetratorGroup="Group X", intendedTarget="Soldiers"),
        record("6", admin1="Somewhere", perpetratorGroup="Group X", intendedTarget="Soldiers"),
    ]
    for feature in corpus[3:]:
        feature["properties"]["explosiveWeapon1"] = "IED"
    _, text = _run(_setup(tmp_path, corpus=corpus), caplog)
    assert "crosswalked admin1 equals the province holding the point: 3 of 5 with a reference" in text
    assert "admin1 P-S, point in P-N: 1" in text
    assert (
        "crosswalked admin1 equals the owner's province of the district holding the point: 4 of 5 with a reference"
        in text
    )
    assert "admin1 P-N, point in no district: 1" in text
    assert "admin1 no reference, point in a district of P-N: 1" in text
    assert "admin1 P-S, point in a district of" not in text


def test_without_the_district_table_the_districts_comparison_is_not_made(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = CheckInputs(**{**_setup(tmp_path).__dict__, "districts_file": None})
    _, text = _run(inputs, caplog)
    assert "the district holding the point: not checked (no district table)" in text


def test_every_fallback_is_reported_applied_or_not_with_the_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = _setup(tmp_path)
    owner = owner_crosswalk()
    owner["target_fallbacks"]["entries"] += [
        {"chm_target": "army", "target": {"stable_id": "A-4", "label": "gang"}},
        {"chm_target": "absentTarget", "target": "no_reference"},
    ]
    inputs.crosswalk_file.write_text(json.dumps(owner), encoding="utf-8")
    code, text = _run(inputs, caplog)
    assert code == 0, text
    assert "fallbacks in the owner's file: 3; applied: 1" in text
    assert "fallback 'localGang' -> no_reference: applied on 2 of 2 CHM row(s) naming it" in text
    assert "fallback 'army' -> A-4: not applied; the target resolves in the tree (3 CHM row(s) name it)" in text
    assert "fallback 'absentTarget' -> no_reference: not applied; no CHM row names it" in text


def test_without_fallbacks_the_check_says_so(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inputs = _setup(tmp_path)
    owner = owner_crosswalk()
    del owner["target_fallbacks"]
    inputs.crosswalk_file.write_text(json.dumps(owner), encoding="utf-8")
    code, text = _run(inputs, caplog)
    assert code == 1  # 'localGang' now resolves to nothing
    assert "fallbacks in the owner's file: 0; applied: 0" in text


def test_a_label_repeated_within_a_tree_sheet_stops_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = _setup(tmp_path, events=[*EVENTS, (2, "ied", "E-10")])
    env = {
        paths.ONTOLOGY_DIR_KEY: str(inputs.ontology_dir),
        paths.CONCEPTS_KEY: str(inputs.concepts_file),
        paths.CROSSWALK_KEY: str(inputs.crosswalk_file),
    }
    monkeypatch.setattr(command, "read_env_file", lambda: env)
    monkeypatch.setattr(command, "load_rules", lambda: (ONTOLOGY_RULES, []))
    monkeypatch.setattr(command, "load_extraction_rules", _rules)
    with caplog.at_level(logging.ERROR, "landrelease_llm.extraction"):
        assert command.main(["check"]) == 2
    assert "two nodes would share the interim ID 't-event:ied'" in caplog.text


def test_skipped_rows_and_issues_are_broken_down_by_workbook(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _, text = _run(_setup(tmp_path), caplog)
    assert "skipped rows, Tree.xlsx: 0" in text
    assert "skipped rows, Mines.xlsx: 0" in text


def test_issue_kinds_come_from_the_messages_fixed_start() -> None:
    parts = [
        Parsed([], [], issues=["something new"]),
        Parsed([], [], issues=["something new"]),
        Parsed(
            [],
            [],
            issues=[
                "exception applied: 'a' / 'b' read as two nodes",
                "synonym row of 'x': 'Target class' is 'A', the tree says 'B'",
                "canonical name 'x' matches 2; its synonym 'y' is not attached",
                "label 'y' of 'm:x' repeats 'y' once normalised",
            ],
            skipped=3,
        ),
    ]
    ontology = Ontology([], parts)
    assert issue_breakdown(ontology, ONTOLOGY_RULES) == {
        ("Tree.xlsx", "other"): 2,
        ("Mines.xlsx", "exception applied"): 1,
        ("Synonyms.xlsx", "synonym disagrees with the tree"): 1,
        ("Synonyms.xlsx", "canonical name ambiguous"): 1,
        ("Synonyms.xlsx", "label repeated"): 1,
    }
    assert skipped_breakdown(ontology, ONTOLOGY_RULES) == {"Tree.xlsx": 0, "Mines.xlsx": 3}


def test_a_changed_label_fails_the_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    events = [(lvl, "improvisedDevice" if sid == "E-5" else label, sid) for lvl, label, sid in EVENTS]
    code, text = _run(_setup(tmp_path, events=events), caplog)
    assert code == 1
    assert "label_changed: E-5: 'ied' is now 'improvisedDevice'" in text


def test_an_uncovered_value_fails_the_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    corpus = [*CORPUS, record("4", explosiveWeapon1="Rocket", perpetratorGroup="Group X", intendedTarget="Soldiers")]
    code, text = _run(_setup(tmp_path, corpus=corpus), caplog)
    assert code == 1
    assert "uncovered: explosiveWeapon1 'Rocket': 1 record(s); in neither file" in text


def test_a_compound_value_chm_did_not_mark_is_reported_not_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corpus = [*CORPUS, record("4", explosiveWeapon1="Mine, IED", perpetratorGroup="Group X", intendedTarget="Soldiers")]
    code, text = _run(_setup(tmp_path, corpus=corpus), caplog)
    assert code == 0
    assert "compound, not marked by CHM: 'Mine, IED'" in text


def test_a_province_alias_problem_fails_the_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inputs = _setup(tmp_path)
    rules = _rules()
    rules["province_aliases"] = {rules["country"]: {"P-N": []}}
    with caplog.at_level(logging.INFO, "landrelease_llm.extraction.check"):
        assert run_check(inputs, rules, ONTOLOGY_RULES, []) == 1
    assert "alias_missing: P-S: no alias entry" in caplog.text


def test_an_unset_id_column_fails_the_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inputs = _setup(tmp_path)
    concepts = concepts_file()
    concepts["id_column"] = None
    inputs.concepts_file.write_text(json.dumps(concepts), encoding="utf-8")
    code, text = _run(inputs, caplog)
    assert code == 1
    assert "id_column_unset" in text


def test_the_comparison_lists_the_changes_by_stable_id(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inputs = _setup(tmp_path)
    events = [(lvl, "remoteDevice" if sid == "E-7" else label, sid) for lvl, label, sid in EVENTS if sid != "E-9"]
    other = write_tree(tmp_path / "other", events=events)
    compared = CheckInputs(**{**inputs.__dict__, "compare_dir": other})
    _, text = _run(compared, caplog)
    assert "removed: E-9" in text
    assert "added: none" in text
    assert "relabelled: E-7 'remoteOperated' -> 'remoteDevice'" in text


def test_without_corpus_and_gazetteer_those_sections_are_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = CheckInputs(**{**_setup(tmp_path).__dict__, "corpus_file": None, "adm1_file": None})
    code, text = _run(inputs, caplog)
    assert code == 0
    assert "gazetteer: not checked" in text
    assert "corpus: not checked" in text


# The command and the paths


def test_the_command_reads_its_inputs_from_env_and_exits_with_the_checks_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _setup(tmp_path)
    env = {
        paths.ONTOLOGY_DIR_KEY: str(inputs.ontology_dir),
        paths.CONCEPTS_KEY: str(inputs.concepts_file),
        paths.CROSSWALK_KEY: str(inputs.crosswalk_file),
    }
    monkeypatch.setattr(command, "read_env_file", lambda: env)
    monkeypatch.setattr(command, "load_rules", lambda: (ONTOLOGY_RULES, []))
    monkeypatch.setattr(command, "load_extraction_rules", _rules)
    assert command.main(["check"]) == 0
    assert command.main(["check", "--ontology-dir", str(tmp_path / "absent")]) == 2


def test_the_command_refuses_a_missing_concepts_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(command, "read_env_file", lambda: {paths.ONTOLOGY_DIR_KEY: "/somewhere"})
    with caplog.at_level(logging.ERROR, "landrelease_llm.extraction"):
        assert command.main(["check"]) == 2
    assert "EXTRACT_CONCEPTS_FILE is not set in .env" in caplog.text


def test_the_output_directory_is_refused_inside_the_repository(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="inside the repository"):
        paths.output_dir({paths.OUTPUT_DIR_KEY: str(paths.REPOSITORY / "runs")})
    assert paths.output_dir({paths.OUTPUT_DIR_KEY: str(tmp_path / "runs")}) == tmp_path / "runs"
    with pytest.raises(ConfigError, match="EXTRACT_OUTPUT_DIR is not set"):
        paths.output_dir({})


def test_env_example_names_every_extraction_key() -> None:
    text = (paths.REPOSITORY / ".env.example").read_text(encoding="utf-8")
    keys = [paths.CORPUS_KEY, paths.ONTOLOGY_DIR_KEY, paths.CONCEPTS_KEY, paths.CROSSWALK_KEY]
    keys += [paths.ADM1_KEY, paths.ADM2_KEY, paths.DISTRICTS_KEY, paths.OUTPUT_DIR_KEY]
    assert [key for key in keys if f"\n{key}=" not in text] == []


def test_an_equivalence_problem_fails_the_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inputs = _setup(tmp_path)
    owner = {
        **owner_crosswalk(),
        "equivalent": {"groups": [[{"stable_id": "A-3", "label": "armyNorth"}, {"stable_id": "A-4", "label": "gang"}]]},
    }
    inputs.crosswalk_file.write_text(json.dumps(owner), encoding="utf-8")
    code, text = _run(inputs, caplog)
    assert code == 1
    assert "equivalent_parents_differ: A-3, A-4" in text
