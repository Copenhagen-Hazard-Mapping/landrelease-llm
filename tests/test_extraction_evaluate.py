# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`evaluate` (P5b, group 4), end to end on made-up runs against a made-up Ollama: `metrics.json` per stratum with
the attribution and the workbook hashes; the stored replies reproducing every output; two runs over the same records
compared, field names and counts only; the refusals (workbook hashes that differ, a run not complete); the
disagreement draw and `disagreements.csv`; the command's exit codes."""

import csv
import json
from pathlib import Path
from typing import Any

import extraction_ollama
import pytest
from extraction_fixture import ONTOLOGY_RULES, answer, model_reply, owner_crosswalk, write_inputs
from extraction_ollama import TEXTS, FakeOllama, corpus, run_rules

from landrelease_llm.extraction import __main__ as command
from landrelease_llm.extraction import paths
from landrelease_llm.extraction.disagreements import draw
from landrelease_llm.extraction.evaluate import compare_runs, evaluate
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.extraction.review import REVIEW_COLUMNS, no_match_counts
from landrelease_llm.extraction.run import all_selection, sample_selection, start_run
from landrelease_llm.extraction.scoring import Item
from landrelease_llm.extraction.setup import RunInputs, Setup, prepare, rules_sha256

SOURCE = "Source: Action on Armed Violence (AOAV), explosive violence data"


def _setup(tmp_path: Path, **sample: Any) -> Setup:
    rules = run_rules()
    rules["sample"] = {**rules["sample"], **sample}
    return prepare(RunInputs(**write_inputs(tmp_path, corpus())), rules, ONTOLOGY_RULES, [])


def _run_all(setup: Setup, revision: str = "rev1") -> Path:
    """Every record; a second run takes another revision, since the run ID is the start second and the revision."""
    return start_run(setup, all_selection(setup), revision, FakeOllama().factory())


def _metrics(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def evaluated(tmp_path: Path) -> tuple[Path, dict[str, Any], Setup]:
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    evaluate(setup, [run_dir], "rev2")
    return run_dir, _metrics(run_dir), setup


def test_metrics_json_names_the_run_the_reference_set_the_attribution_and_every_workbook(
    evaluated: tuple[Path, dict[str, Any], Setup],
) -> None:
    run_dir, metrics, setup = evaluated
    assert (metrics["run_id"], metrics["code_revision"], metrics["run_code_revision"]) == (run_dir.name, "rev2", "rev1")
    assert (metrics["source"], metrics["workbooks"]) == (SOURCE, dict(setup.workbooks))
    reference = metrics["reference"]
    assert reference["fields"]["weapon_type"] == "explosiveWeapon1"
    assert reference["fields"]["killed_total"] == ["civiliansKilled", "armedKilled"]
    assert (reference["crosswalk_sha256"], reference["corpus_sha256"]) == (
        setup.hashes["crosswalk"],
        setup.hashes["corpus"],
    )
    assert metrics["inputs_differ"] == []


def test_metrics_are_given_per_stratum_with_the_whole_run_for_all(
    evaluated: tuple[Path, dict[str, Any], Setup],
) -> None:
    _, metrics, _ = evaluated
    strata = metrics["strata"]
    assert {name: entry["n"] for name, entry in strata.items()} == {"all": 4, "mine": 1, "other": 3}
    weapon = strata["all"]["fields"]["weapon_type"]  # R-1, R-2, R-4 correct; R-3 failed
    assert (weapon["n"], weapon["scored"], weapon["accuracy"]) == (4, 3, 1.0)
    assert weapon["unresolved"]["by_reason"] == {"failed": 1}
    assert strata["mine"]["fields"]["weapon_type"]["scored"] == 1  # R-4
    expected = {"weapon_type", "activation", "target", "perpetrator", "legacy_ordnance", "province"}
    assert expected | {"civilians_killed", "killed_total"} <= strata["all"]["fields"].keys()
    assert strata["all"]["chm_entries"].keys() == {"weapon_type", "target", "perpetrator"}
    assert {"uxo_block", "other"} == strata["all"]["weapon_type_confusion"].keys()
    assert strata["all"]["target_confusion"] == [  # R-1 answered; R-3 failed, R-4 unresolved; R-2 no reference
        {"reference": "A-2", "model": "A-2", "count": 1},
        {"reference": "A-2", "model": "unresolved", "count": 2},
    ]
    assert strata["all"]["fields"]["legacy_ordnance"]["table"]["yes"] == {"yes": 1, "no": 0, "unclear": 0}  # R-4
    assert strata["all"]["place"]["levels"] == {"ADM1": 1, "ADM2": 2}
    assert metrics["corpus"]["reference_consistency"]["n"] == 4
    killed = strata["all"]["casualties_by_suicide_attack"]  # the corpus has no suicideAttack: every record null
    assert (killed["field"], killed.keys()) == ("suicideAttack", {"field", "killed_total", "armed_killed"})


def test_the_stored_replies_reproduce_every_output(evaluated: tuple[Path, dict[str, Any], Setup]) -> None:
    _, metrics, _ = evaluated
    assert metrics["replay"] == {"records": 4, "reproduced": 4, "differ": []}


def test_an_evidence_line_its_reply_does_not_give_is_reported(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    lines = _lines(run_dir / "evidence.jsonl")
    lines[0]["fields"]["target"]["confidence"] = "low"
    (run_dir / "evidence.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    evaluate(setup, [run_dir], "rev1")
    assert _metrics(run_dir)["replay"] == {"records": 4, "reproduced": 3, "differ": [lines[0]["event_id"]]}


def test_two_runs_over_the_same_records_give_the_fields_that_differ_and_on_how_many_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _setup(tmp_path)
    first = _run_all(setup)
    changed = {**extraction_ollama.REPLIES[TEXTS["R-1"]]}
    changed["target"] = answer("A-2", "soldiers", "medium")  # the reply differs, the value does not
    changed["legacy_ordnance"] = model_reply()["legacy_ordnance"]  # both differ
    monkeypatch.setitem(extraction_ollama.REPLIES, TEXTS["R-1"], changed)
    second = _run_all(setup, "rev2")
    comparison = compare_runs(first, second)
    assert comparison == {
        "runs": [first.name, second.name],
        "records": 4,
        "byte_identical": 3,
        "reply_fields_differ": {"legacy_ordnance": 1, "target": 1},
        "reply_not_json": 0,
        "values_differ": {"legacy_ordnance": 1},
        "status_differs": 0,
    }
    evaluate(setup, [first, second], "rev1")
    assert _metrics(first)["compared_with"] == [comparison]
    assert _metrics(second)["compared_with"][0]["runs"] == [second.name, first.name]


def test_comparisons_hold_field_names_and_counts_never_values_or_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _setup(tmp_path)
    first = _run_all(setup)
    changed = {**extraction_ollama.REPLIES[TEXTS["R-1"]], "target": answer("A-4", "soldiers")}
    monkeypatch.setitem(extraction_ollama.REPLIES, TEXTS["R-1"], changed)
    shown = json.dumps(compare_runs(first, _run_all(setup, "rev2")))
    assert all(word not in shown for word in ("A-4", "A-2", "soldiers", "gang", "army"))


def test_evaluate_refuses_runs_whose_workbook_hashes_differ_and_writes_nothing(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    first, second = _run_all(setup), _run_all(setup, "rev2")
    manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    manifest["workbooks"]["Tree.xlsx"] = "0" * 64
    (second / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RunRefused) as refused:
        evaluate(setup, [first, second], "rev1")
    assert [(p.kind, p.subject) for p in refused.value.problems] == [("workbooks_differ", second.name)]
    assert not (first / "metrics.json").exists()


def test_evaluate_refuses_a_run_that_is_not_complete(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    (run_dir / "manifest.json").write_text(json.dumps({**manifest, "status": "running"}), encoding="utf-8")
    with pytest.raises(RunRefused) as refused:
        evaluate(setup, [run_dir], "rev1")
    assert [p.kind for p in refused.value.problems] == ["run_incomplete"]


def test_a_sample_run_is_scored_per_stratum_and_writes_the_disagreements(tmp_path: Path) -> None:
    setup = _setup(tmp_path, size=4)
    run_dir = start_run(setup, sample_selection(setup), "rev1", FakeOllama().factory())
    evaluate(setup, [run_dir], "rev1")
    metrics = _metrics(run_dir)
    assert {name: entry["n"] for name, entry in metrics["strata"].items()} == {"mine": 1, "random": 3}
    # R-2's admin1 is North; the model's Harbour lies in P-S. Nothing else disagrees.
    assert metrics["disagreements"] == {
        "seed": setup.rules["evaluation"]["disagreements"]["seed"],
        "candidates": 1,
        "drawn": {"province": 1},
    }
    with (run_dir / "disagreements.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [
        (r["event_id"], r["field"], r["model_value"], r["reference_value"], r["reference_mapped"]) for r in rows
    ] == [("R-2", "province", "P-S", "North", "P-N")]
    assert (rows[0]["evidence"], rows[0]["mark"], rows[0]["source"]) == ("Harbour", "", SOURCE)
    assert rows[0]["ontology_sha256"] == ";".join(f"{name}={sha}" for name, sha in setup.workbooks.items())


def test_only_a_sample_run_writes_disagreements(evaluated: tuple[Path, dict[str, Any], Setup]) -> None:
    run_dir, metrics, _ = evaluated
    assert metrics["disagreements"] is None
    assert not (run_dir / "disagreements.csv").exists()


GROUPS = {"a": ["a"], "b": ["b"], "c": ["c1", "c2"]}


def _items(field: str, count: int) -> list[Item]:
    return [Item(f"{field}-{n:02d}", field, "ref", None, "model", None, "wrong", None, None) for n in range(count)]


def test_the_draw_takes_the_minimum_per_field_then_the_rest_in_proportion() -> None:
    candidates = _items("a", 20) + _items("b", 2) + _items("c1", 4) + _items("c2", 2)
    drawn = draw(candidates, GROUPS, size=10, minimum=3, seed=7)
    # a 3, b 2 (all it has), c 3; the 2 left go by the 17 and 3 remaining: 1.7 and 0.3, so both to a.
    groups = {"a": "a", "b": "b", "c1": "c", "c2": "c"}
    assert sorted(groups[item.field] for item in drawn).count("a") == 5
    assert [groups[item.field] for item in drawn].count("b") == 2
    assert [groups[item.field] for item in drawn].count("c") == 3
    assert draw(candidates, GROUPS, size=10, minimum=3, seed=7) == drawn
    assert len(set(drawn)) == 10


def test_the_draw_takes_every_candidate_when_there_are_fewer_than_the_size() -> None:
    candidates = _items("a", 4) + _items("c2", 1)
    assert sorted(draw(candidates, GROUPS, size=30, minimum=3, seed=7)) == sorted(candidates)


def test_the_draw_refuses_a_minimum_the_size_cannot_hold() -> None:
    with pytest.raises(ValueError, match="minimum"):
        draw(_items("a", 5) + _items("b", 5) + _items("c1", 5), GROUPS, size=8, minimum=3, seed=7)


def _command(monkeypatch: pytest.MonkeyPatch, inputs: RunInputs) -> None:
    env = {
        paths.ONTOLOGY_DIR_KEY: str(inputs.ontology_dir),
        paths.CONCEPTS_KEY: str(inputs.concepts_file),
        paths.CROSSWALK_KEY: str(inputs.crosswalk_file),
        paths.CORPUS_KEY: str(inputs.corpus_file),
        paths.ADM1_KEY: str(inputs.adm1_file),
        paths.ADM2_KEY: str(inputs.adm2_file),
        paths.DISTRICTS_KEY: str(inputs.districts_file),
        paths.OUTPUT_DIR_KEY: str(inputs.output_dir),
    }
    monkeypatch.setattr(command, "read_env_file", lambda: env)
    monkeypatch.setattr(command, "load_rules", lambda: (ONTOLOGY_RULES, []))
    monkeypatch.setattr(command, "load_extraction_rules", run_rules)
    monkeypatch.setattr(command, "OllamaChatModel", FakeOllama().factory())


def test_the_evaluate_command_exits_0_when_written_1_when_refused_2_without_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs)
    assert command.main(["run", "--code-revision", "rev1", "--all"]) == 0
    (run_dir,) = inputs.output_dir.iterdir()
    assert command.main(["evaluate", "--code-revision", "rev1", str(run_dir)]) == 0
    assert (run_dir / "metrics.json").exists()
    assert command.main(["evaluate", "--code-revision", "rev1", str(tmp_path / "no-such-run")]) == 2
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    (run_dir / "manifest.json").write_text(json.dumps({**manifest, "status": "running"}), encoding="utf-8")
    assert command.main(["evaluate", "--code-revision", "rev1", str(run_dir)]) == 1


def test_the_evaluate_command_needs_a_code_revision_and_a_run() -> None:
    for argv in (["evaluate", "somewhere"], ["evaluate", "--code-revision", "rev1"]):
        with pytest.raises(SystemExit) as stopped:
            command.main(argv)
        assert stopped.value.code == 2


# The sample evaluated (owner, 2026-10-14): extensions, equivalences, the perpetrator table, legacy by weapon type,
# the signed count differences, the owner's two review files.

ARMY, GANG, GROUP_X = (
    {"stable_id": s, "label": label} for s, label in (("A-2", "army"), ("A-4", "gang"), ("A-5", "groupX"))
)


def _reference_setup(tmp_path: Path, owner: dict[str, Any]) -> Setup:
    inputs = write_inputs(tmp_path, corpus())
    inputs["crosswalk_file"].write_text(json.dumps(owner), encoding="utf-8")
    return prepare(RunInputs(**inputs), run_rules(), ONTOLOGY_RULES, [])


def _extended() -> dict[str, Any]:
    """Soldiers (CHM: army) extended with gang; groupX and gang one actor."""
    owner = owner_crosswalk()
    extension = {"value": "Soldiers", "extends": True, "targets": [GANG], "origin": "owner"}
    owner["fields"]["intendedTarget"]["entries"].append(extension)
    return {**owner, "equivalent": {"groups": [[GROUP_X, GANG]]}}


def _reply(monkeypatch: pytest.MonkeyPatch, key: str, **fields: Any) -> None:
    monkeypatch.setitem(extraction_ollama.REPLIES, TEXTS[key], {**extraction_ollama.REPLIES[TEXTS[key]], **fields})


def test_extensions_and_equivalences_score_the_target_and_perpetrator_and_chms_entries_stay_chms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reply(monkeypatch, "R-2", perpetrator=answer("A-4", "An air strike"))  # reference Group X: A-5, one with A-4
    _reply(monkeypatch, "R-4", target=answer("A-4", "a shepherd"))  # reference Soldiers: army, extended with gang
    setup = _reference_setup(tmp_path, _extended())
    run_dir = _run_all(setup)
    evaluate(setup, [run_dir], "rev1")
    metrics = _metrics(run_dir)
    stratum = metrics["strata"]["all"]
    assert (stratum["fields"]["target"]["scored"], stratum["fields"]["target"]["accuracy"]) == (2, 1.0)  # R-1, R-4
    assert (stratum["chm_entries"]["target"]["scored"], stratum["chm_entries"]["target"]["accuracy"]) == (2, 0.5)
    assert stratum["fields"]["perpetrator"]["correct"]["count"] == 1  # R-2
    assert stratum["chm_entries"]["perpetrator"]["scored"] == 0  # R-2's Group X is the owner's entry
    assert stratum["target_confusion"] == [  # the extended entry's targets, then the answer
        {"reference": "A-2, A-5", "model": "A-2", "count": 1},
        {"reference": "A-2, A-5", "model": "A-5", "count": 1},
        {"reference": "A-2, A-5", "model": "unresolved", "count": 1},
    ]
    assert stratum["perpetrator_confusion"] == [  # R-1 Northern army; R-2, R-3 (failed), R-4 Group X
        {"reference": "A-3", "model": "unresolved", "count": 1},
        {"reference": "A-5", "model": "A-5", "count": 1},
        {"reference": "A-5", "model": "unresolved", "count": 2},
    ]
    assert metrics["reference"]["equivalent"] == [["A-5", "A-4"]]


def test_a_crosswalk_changed_since_the_run_does_not_block_evaluate_and_both_hashes_are_kept(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    setup.inputs.crosswalk_file.write_text(json.dumps(_extended()), encoding="utf-8")
    changed = prepare(setup.inputs, run_rules(), ONTOLOGY_RULES, [])
    evaluate(changed, [run_dir], "rev2")
    metrics = _metrics(run_dir)
    assert (metrics["reference"]["crosswalk_sha256"], metrics["reference"]["run_crosswalk_sha256"]) == (
        changed.hashes["crosswalk"],
        setup.hashes["crosswalk"],
    )
    assert changed.hashes["crosswalk"] != setup.hashes["crosswalk"]
    assert metrics["inputs_differ"] == ["crosswalk"]


def test_an_equivalence_problem_refuses_the_setup(tmp_path: Path) -> None:
    owner = {**owner_crosswalk(), "equivalent": {"groups": [[ARMY, {"stable_id": "A-3", "label": "armyNorth"}]]}}
    with pytest.raises(RunRefused) as refused:
        _reference_setup(tmp_path, owner)
    assert [p.kind for p in refused.value.problems] == ["equivalent_parents_differ"]


def test_legacy_ordnance_is_split_by_the_reference_weapon_type(evaluated: tuple[Path, dict[str, Any], Setup]) -> None:
    _, metrics, _ = evaluated
    none = {"yes": 0, "no": 0, "unclear": 0}
    # R-1 IED: no, no; R-3 IED: no, failed; R-2 Air strike: no, no; R-4 Mine: yes, yes.
    assert metrics["strata"]["all"]["legacy_ordnance_by_weapon_type"] == {
        "E-4": {"yes": none, "no": {"yes": 0, "no": 1, "unclear": 0}},
        "E-5": {"yes": none, "no": {"yes": 0, "no": 1, "unclear": 1}},
        "E-8": {"yes": {"yes": 1, "no": 0, "unclear": 0}, "no": none},
    }
    assert metrics["strata"]["mine"]["legacy_ordnance_by_weapon_type"].keys() == {"E-8"}


def test_wrong_counts_and_totals_give_their_signed_differences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one = {**extraction_ollama.REFERENCES["R-1"], "civiliansKilled": 0, "armedKilled": 3}
    four = {**extraction_ollama.REFERENCES["R-4"], "civiliansInjured": 0, "armedInjured": 0}
    monkeypatch.setitem(extraction_ollama.REFERENCES, "R-1", one)
    monkeypatch.setitem(extraction_ollama.REFERENCES, "R-4", four)
    _reply(monkeypatch, "R-1", killed_total=answer(2, "killed two soldiers"))
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    evaluate(setup, [run_dir], "rev1")
    fields = _metrics(run_dir)["strata"]["all"]["fields"]
    assert fields["armed_killed"]["wrong_differences"] == {"-1": 1}  # R-1: the model 2, the reference 3
    assert fields["killed_total"]["wrong_differences"] == {"-1": 1}  # R-1: 2 against 0 + 3
    assert fields["civilians_injured"]["wrong_differences"] == {"+1": 1}  # R-4: 1 against 0
    assert fields["civilians_killed"]["wrong_differences"] == {}  # R-1: the model null


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_review_csv_holds_legacy_no_answered_yes_and_every_wrong_perpetrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _reply(monkeypatch, "R-1", legacy_ordnance=answer("yes", "A roadside bomb"), perpetrator=answer("A-4", "soldiers"))
    _reply(monkeypatch, "R-2", perpetrator=answer("A-4", "An air strike", "low"))  # Group X: one with gang, correct
    setup = _reference_setup(tmp_path, _extended())
    run_dir = _run_all(setup)
    with caplog.at_level("INFO", "landrelease_llm.extraction.evaluate"):
        evaluate(setup, [run_dir], "rev1")
    rows = _rows(run_dir / "review.csv")
    assert [(r["event_id"], r["stratum"], r["field"], r["reference"], r["model"]) for r in rows] == [
        ("R-1", "all; other", "perpetrator", "A-3 armyNorth", "A-5 groupX"),  # gang, one with groupX
        ("R-1", "all; other", "legacy_ordnance", "no", "yes"),
    ]
    assert [(r["confidence"], r["reference_weapon_type"], r["evidence"]) for r in rows] == [
        ("high", "E-5", "soldiers"),
        ("high", "E-5", "A roadside bomb"),
    ]
    assert (rows[0]["source"], list(rows[0])[:8]) == (SOURCE, list(REVIEW_COLUMNS))
    assert _metrics(run_dir)["owner_files"] == {"review.csv": 2, "no_match_places.csv": 0}
    assert all(word not in caplog.text for word in ("roadside", "soldiers", "armyNorth"))


def test_no_match_places_csv_counts_each_place_and_province_as_written_that_matched_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reply(monkeypatch, "R-4", place_as_written=answer("shepherd", "shepherd"))  # Southland still resolves
    _reply(monkeypatch, "R-2", province_as_written=answer("Harbour", "Harbour"))  # a district, not a province
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    evaluate(setup, [run_dir], "rev1")
    rows = _rows(run_dir / "no_match_places.csv")
    assert [(r["field"], r["as_written"], r["count"]) for r in rows] == [
        ("place_as_written", "shepherd", "1"),
        ("province_as_written", "Harbour", "1"),
    ]
    assert (rows[0]["source"], _metrics(run_dir)["owner_files"]["no_match_places.csv"]) == (SOURCE, 2)


def test_the_same_text_matching_nothing_is_counted_once_with_its_records(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    written = {"place_as_written": {"value": "Atlantis"}, "province_as_written": {"value": "Northland"}}
    lines = [{"status": "extracted", "fields": written}] * 2 + [{"status": "failed", "fields": {}}]
    lines.append({"status": "extracted", "fields": {"place_as_written": {"value": "Old Town"}}})
    assert no_match_counts(lines, setup.context.gazetteer) == {("place_as_written", "Atlantis"): 2}


def test_a_rules_file_changed_since_the_run_is_named_in_inputs_differ_and_not_refused(tmp_path: Path) -> None:
    """VX.85 (owner, 2026-10-15): the rules file's SHA-256 now and the run's, as for the crosswalk."""
    setup = _setup(tmp_path)
    run_dir = _run_all(setup)
    evaluate(setup, [run_dir], "rev2")
    same = _metrics(run_dir)
    assert "rules" not in same["inputs_differ"]
    assert same["reference"]["rules_sha256"] == same["reference"]["run_rules_sha256"] == rules_sha256(setup.rules)
    changed_rules = {**setup.rules, "keep_alive": "10m"}
    changed = prepare(setup.inputs, changed_rules, ONTOLOGY_RULES, [])
    evaluate(changed, [run_dir], "rev2")
    metrics = _metrics(run_dir)
    assert "rules" in metrics["inputs_differ"]
    assert metrics["reference"]["rules_sha256"] == rules_sha256(changed_rules)
    assert metrics["reference"]["run_rules_sha256"] == rules_sha256(setup.rules)
