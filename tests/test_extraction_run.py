# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A run (P5b, group 3), end to end on made-up inputs against a made-up Ollama: the outputs read back, no geometry
or coordinate in any, the attribution and the workbook hashes in each, the per-call token counts, `--all`, the sample,
`--resume` with its refusals, and a stop that loses at most the record in progress. No request leaves the test."""

import csv
import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from extraction_fixture import ONTOLOGY_RULES, record, save_book, write_corpus, write_inputs
from extraction_ollama import DIGEST, FIRST_PROMPT, LATER_PROMPT, POINT, TEXTS, FakeOllama, corpus, run_rules

from landrelease_llm.answer.llm import ChatUnavailable
from landrelease_llm.extraction import __main__ as command
from landrelease_llm.extraction import paths, prompt
from landrelease_llm.extraction.client import ModelNotPinned
from landrelease_llm.extraction.corpus import draw_sample
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.extraction.run import all_selection, resume_run, sample_selection, start_run
from landrelease_llm.extraction.setup import RunInputs, Setup, prepare

COLUMNS = [
    "event_id",
    "run_id",
    "status",
    "weapon_type",
    "activation",
    "target",
    "perpetrator",
    "weapon_type_stable_id",
    "activation_stable_id",
    "target_stable_id",
    "perpetrator_stable_id",
    "weapon_type_label",
    "activation_label",
    "target_label",
    "perpetrator_label",
    "legacy_ordnance",
    "civilians_killed",
    "civilians_injured",
    "armed_killed",
    "armed_injured",
    "killed_total",
    "injured_total",
    "event_class",
    "place_status",
    "place_reason",
    "area_id",
    "area_name",
    "area_level",
    "province",
    "weapon_type_confidence",
    "activation_confidence",
    "target_confidence",
    "perpetrator_confidence",
    "legacy_ordnance_confidence",
    "civilians_killed_confidence",
    "civilians_injured_confidence",
    "armed_killed_confidence",
    "armed_injured_confidence",
    "killed_total_confidence",
    "injured_total_confidence",
    "event_class_confidence",
    "place_confidence",
    "source",
    "ontology_sha256",
]
SOURCE = "Source: Action on Armed Violence (AOAV), explosive violence data"


def _inputs(tmp_path: Path, features: list[dict[str, Any]] | None = None) -> RunInputs:
    return RunInputs(**write_inputs(tmp_path, corpus() if features is None else features))


def _setup(inputs: RunInputs, **changes: Any) -> Setup:
    return prepare(inputs, run_rules(**changes), ONTOLOGY_RULES, [])


def _run_all(tmp_path: Path, fake: FakeOllama | None = None) -> tuple[Path, FakeOllama, Setup]:
    fake = fake or FakeOllama()
    setup = _setup(_inputs(tmp_path))
    return start_run(setup, all_selection(setup), "rev1", fake.factory()), fake, setup


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _rows(run_dir: Path) -> dict[str, dict[str, str]]:
    with (run_dir / "extraction.csv").open(encoding="utf-8", newline="") as handle:
        return {row["event_id"]: row for row in csv.DictReader(handle)}


def _workbooks(tmp_path: Path) -> dict[str, str]:
    tree = tmp_path / "tree"
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(tree.glob("*.xlsx"))}


# The outputs


def test_a_run_writes_every_output_into_its_own_directory(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    assert run_dir.parent == tmp_path / "runs"
    assert run_dir.name.endswith("-rev1")
    names = {"manifest.json", "replies.jsonl", "evidence.jsonl", "extraction.csv", "areas.json"}
    assert {path.name for path in run_dir.iterdir()} == names
    assert not list(run_dir.glob("*.geojson"))


def test_extraction_csv_has_the_columns_in_order_one_row_per_record_and_empty_cells_for_null(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    with (run_dir / "extraction.csv").open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == COLUMNS
    rows = _rows(run_dir)
    assert sorted(rows) == ["R-1", "R-2", "R-3", "R-4"]
    first = rows["R-1"]
    assert [first[c] for c in ("weapon_type", "weapon_type_stable_id", "weapon_type_label")] == [
        "t-event:ied",
        "E-5",
        "ied",
    ]
    assert [first[c] for c in ("target", "target_stable_id", "target_label")] == ["t-actor:army", "A-2", "army"]
    assert [first[c] for c in ("activation", "activation_stable_id", "activation_label")] == ["unresolved", "", ""]
    assert [first[c] for c in ("armed_killed", "civilians_killed", "legacy_ordnance", "event_class")] == [
        "2",
        "",
        "no",
        "use",
    ]
    place = ("place_status", "place_reason", "area_id", "area_name", "area_level", "province", "place_confidence")
    assert [first[c] for c in place] == ["resolved", "", "D-1", "Old Town", "ADM2", "P-N", "medium"]
    assert (first["run_id"], first["status"]) == (run_dir.name, "extracted")


def test_the_checks_shape_each_row(tmp_path: Path) -> None:
    rows = _rows(_run_all(tmp_path)[0])
    strike, mine = rows["R-2"], rows["R-4"]
    assert [strike[c] for c in ("weapon_type", "activation", "killed_total", "area_id", "event_class")] == [
        "t-event:airStrike",
        "unresolved",  # not_ied
        "",  # vague
        "D-3",
        "use",
    ]
    assert [mine[c] for c in ("legacy_ordnance", "civilians_injured", "event_class", "area_id", "area_level")] == [
        "yes",
        "1",
        "victim_activated",
        "P-S",
        "ADM1",
    ]
    assert mine["area_name"] == "Al Southland"


def test_a_failed_record_keeps_its_row_and_its_raw_reply(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    failed = _rows(run_dir)["R-3"]
    columns = ("status", "weapon_type", "legacy_ordnance", "place_status", "place_reason", "event_class")
    assert [failed[c] for c in columns] == ["failed", "unresolved", "unclear", "unresolved", "", ""]
    reply = next(line for line in _lines(run_dir / "replies.jsonl") if line["event_id"] == "R-3")
    assert (reply["error"], reply["content"]) == ("ReplyInvalid", "This is not JSON.")
    evidence = next(line for line in _lines(run_dir / "evidence.jsonl") if line["event_id"] == "R-3")
    assert (evidence["status"], evidence["error"]) == ("failed", "ReplyInvalid")


def test_evidence_jsonl_holds_per_field_the_evidence_offsets_numbers_checks_and_both_confidences(
    tmp_path: Path,
) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    line = next(line for line in _lines(run_dir / "evidence.jsonl") if line["event_id"] == "R-1")
    killed = line["fields"]["armed_killed"]
    assert killed == {
        "value": 2,
        "reason": None,
        "evidence": "killed two soldiers",
        "start": 16,
        "end": 35,
        "numbers": [2],
        "model_confidence": "high",
        "cap": "high",
        "confidence": "high",
    }
    weapon = line["fields"]["weapon_type"]
    assert (weapon["value"], weapon["interim_id"], weapon["stable_id"], weapon["label"]) == (
        "E-5",
        "t-event:ied",
        "E-5",
        "ied",
    )
    assert line["fields"]["activation"]["reason"] == "model_unresolved"
    assert (line["place"]["area_id"], line["place"]["cap"], line["event_class"]) == ("D-1", "medium", "use")
    assert TEXTS["R-1"][16:35] == "killed two soldiers"


def test_areas_json_lists_each_area_used_and_its_counts_sum_to_the_resolved_records(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    areas = json.loads((run_dir / "areas.json").read_text(encoding="utf-8"))
    assert areas["areas"] == [
        {"area_id": "D-1", "name": "Old Town", "level": "ADM2", "province": "P-N", "records": 1},
        {"area_id": "D-3", "name": "Harbour", "level": "ADM2", "province": "P-S", "records": 1},
        {"area_id": "P-S", "name": "Al Southland", "level": "ADM1", "province": "P-S", "records": 1},
    ]
    resolved = sum(1 for row in _rows(run_dir).values() if row["place_status"] == "resolved")
    assert sum(area["records"] for area in areas["areas"]) == resolved == 3


def test_no_output_holds_a_geometry_or_a_coordinate(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    for path in run_dir.iterdir():
        text = path.read_text(encoding="utf-8")
        assert "coordinates" not in text and "geometry" not in text, path.name
        assert str(POINT[0]) not in text and str(POINT[1]) not in text, path.name


def test_every_output_carries_the_attribution_and_every_workbooks_hash(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    workbooks = _workbooks(tmp_path)
    assert sorted(workbooks) == ["Mines.xlsx", "Pairing.xlsx", "Synonyms.xlsx", "Tree.xlsx"]
    for name in ("manifest.json", "areas.json"):
        data = json.loads((run_dir / name).read_text(encoding="utf-8"))
        assert (data["source"], data["workbooks"]) == (SOURCE, workbooks), name
    for name in ("replies.jsonl", "evidence.jsonl"):
        for line in _lines(run_dir / name):
            assert (line["source"], line["workbooks"]) == (SOURCE, workbooks), name
    joined = ";".join(f"{name}={sha}" for name, sha in workbooks.items())
    for row in _rows(run_dir).values():
        assert (row["source"], row["ontology_sha256"]) == (SOURCE, joined)


def test_the_manifest_holds_every_item(tmp_path: Path) -> None:
    run_dir, _, setup = _run_all(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["code_revision"] == "rev1"
    assert manifest["model"] == {
        "name": "gemma4-26b:q4km",
        "digest": DIGEST,
        "quantisation": "Q4_K_M",
        "context_length": None,
        "ollama_version": "0.0-test",
    }
    assert manifest["think"] is False
    assert manifest["options"]["num_predict"] == 1024 and manifest["options"]["temperature"] == 0
    assert manifest["keep_alive"] == "30m"
    assert manifest["thinking_choice"] == {"think": False, "pilot": None}
    assert manifest["prompt_version"] == prompt.PROMPT_VERSION
    assert len(manifest["schema_sha256"]) == 64
    inputs = manifest["inputs"]
    assert sorted(inputs) == ["adm1", "adm2", "concepts", "corpus", "crosswalk", "districts", "rules", "workbooks"]
    assert inputs["corpus"] == hashlib.sha256((tmp_path / "corpus.geojson").read_bytes()).hexdigest()
    assert inputs["workbooks"] == _workbooks(tmp_path)
    assert manifest["selection"] == {"mode": "all", "ids": "all"}
    assert manifest["seeds"] == {"options": 20261013, "sample": 20261014, "pilot": setup.rules["pilot"]["seed"]}
    assert manifest["counts"] == {"extracted": 3, "failed": 1}
    assert manifest["status"] == "complete"
    assert manifest["started"] <= manifest["ended"]


def test_replies_jsonl_keeps_the_raw_reply_and_the_per_call_token_counts(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    lines = _lines(run_dir / "replies.jsonl")
    assert [line["call"] for line in lines] == [1, 2, 3, 4]
    assert [line["prompt_eval_count"] for line in lines] == [FIRST_PROMPT, LATER_PROMPT, LATER_PROMPT, LATER_PROMPT]
    first = lines[0]
    assert json.loads(first["content"])["weapon_type"]["value"] == "E-5"
    assert first["done_reason"] == "stop" and first["eval_count"] == 40
    assert first["durations_ns"]["prompt_eval_duration"] == 900_000_000
    assert first["seconds"] >= 0 and first["error"] is None
    assert "thinking" not in first  # thinking off


def test_with_thinking_on_the_thinking_text_is_kept_beside_the_reply(tmp_path: Path) -> None:
    fake = FakeOllama()
    setup = _setup(_inputs(tmp_path), think=True)
    run_dir = start_run(setup, all_selection(setup), "rev1", fake.factory())
    assert {line["thinking"] for line in _lines(run_dir / "replies.jsonl")} == {"Made-up thinking."}
    assert all(body["think"] is True for body in fake.chat_bodies())


def test_the_model_is_sent_the_description_only(tmp_path: Path) -> None:
    _, fake, _ = _run_all(tmp_path)
    bodies = fake.chat_bodies()
    assert [body["messages"][-1]["content"] for body in bodies] == list(TEXTS.values())
    for body in bodies:
        text = json.dumps(body)
        assert "Northern army" not in text and "Group X" not in text and "Not reported" not in text


def test_the_warm_up_comes_first_with_the_runs_options(tmp_path: Path) -> None:
    _, fake, _ = _run_all(tmp_path)
    assert fake.bodies[0]["messages"] == []
    assert fake.bodies[0]["options"] == fake.bodies[1]["options"]


# Selection


def test_the_sample_run_takes_the_sample_and_records_it_per_stratum(tmp_path: Path) -> None:
    fake = FakeOllama()
    setup = _setup(_inputs(tmp_path))
    run_dir = start_run(setup, sample_selection(setup), "rev1", fake.factory())
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    sample = draw_sample(setup.records, setup.rules)
    assert manifest["selection"] == {
        "mode": "sample",
        "seed": sample.seed,
        "strata": {"mine": list(sample.mine), "random": list(sample.random)},
    }
    assert sorted(_rows(run_dir)) == ["R-4"]


# Refusals before anything runs


def test_a_model_whose_digest_does_not_match_writes_nothing(tmp_path: Path) -> None:
    setup = _setup(_inputs(tmp_path))
    with pytest.raises(ModelNotPinned):
        start_run(setup, all_selection(setup), "rev1", FakeOllama(digest="0" * 64).factory())
    assert list((tmp_path / "runs").iterdir()) == []


def test_an_uncovered_aoav_value_refuses_the_run(tmp_path: Path) -> None:
    features = [*corpus(), record("R-5", "Made up.", explosiveWeapon1="Rocket", perpetratorGroup="Group X")]
    with pytest.raises(RunRefused, match="uncovered: explosiveWeapon1 'Rocket'"):
        _setup(_inputs(tmp_path, features))


def test_a_run_needs_a_code_revision() -> None:
    with pytest.raises(SystemExit) as stopped:
        command.main(["run"])
    assert stopped.value.code == 2


def test_a_code_revision_that_cannot_name_a_directory_is_refused(tmp_path: Path) -> None:
    setup = _setup(_inputs(tmp_path))
    with pytest.raises(ValueError, match="code revision"):
        start_run(setup, all_selection(setup), "../up", FakeOllama().factory())


# Resume and stop


def _cut_to_first_record(run_dir: Path) -> None:
    for name in ("replies.jsonl", "evidence.jsonl"):
        path = run_dir / name
        path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")


def test_resume_skips_the_records_already_replied_and_completes_the_outputs(tmp_path: Path) -> None:
    run_dir, _, setup = _run_all(tmp_path)
    _cut_to_first_record(run_dir)
    fake = FakeOllama()
    assert resume_run(setup, run_dir, "rev1", fake.factory()) == run_dir
    assert [body["messages"][-1]["content"] for body in fake.chat_bodies()] == [
        TEXTS["R-2"],
        TEXTS["R-3"],
        TEXTS["R-4"],
    ]
    assert sorted(_rows(run_dir)) == ["R-1", "R-2", "R-3", "R-4"]
    assert [line["event_id"] for line in _lines(run_dir / "replies.jsonl")] == ["R-1", "R-2", "R-3", "R-4"]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"extracted": 3, "failed": 1}


def test_resume_refuses_another_code_revision(tmp_path: Path) -> None:
    run_dir, _, setup = _run_all(tmp_path)
    with pytest.raises(RunRefused, match="resume_differs: code_revision"):
        resume_run(setup, run_dir, "rev2", FakeOllama().factory())


def test_resume_refuses_a_changed_workbook(tmp_path: Path) -> None:
    run_dir, _, _ = _run_all(tmp_path)
    header = ["main_device", "alt_name", "alt_kind", "ref_link", "certainty"]
    row = ["Mine M-1", "M-ONE", "designation_variant", "https://example.org/s2", "medium"]
    save_book(tmp_path / "tree" / "Synonyms.xlsx", {"SheetA": [header, row]})
    setup = _setup(_inputs_of(tmp_path))
    with pytest.raises(RunRefused, match="resume_differs: inputs.workbooks"):
        resume_run(setup, run_dir, "rev1", FakeOllama().factory())


def test_resume_refuses_another_rules_file_prompt_version_or_model_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, _, setup = _run_all(tmp_path)
    changed = _setup(_inputs_of(tmp_path), keep_alive="10m")
    with pytest.raises(RunRefused, match="resume_differs: inputs.rules"):
        resume_run(changed, run_dir, "rev1", FakeOllama().factory())
    with pytest.raises(RunRefused, match="resume_differs: model.digest"):
        resume_run(setup, run_dir, "rev1", FakeOllama(digest="001e5dafc3c7" + "c" * 52).factory())
    monkeypatch.setattr(prompt, "PROMPT_VERSION", "another")
    with pytest.raises(RunRefused, match="resume_differs: prompt_version"):
        resume_run(setup, run_dir, "rev1", FakeOllama().factory())


def test_a_stop_loses_at_most_the_record_in_progress_and_resume_finishes_the_run(tmp_path: Path) -> None:
    setup = _setup(_inputs(tmp_path))
    with pytest.raises(ChatUnavailable):
        start_run(setup, all_selection(setup), "rev1", FakeOllama(unavailable=(TEXTS["R-2"],)).factory())
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert [line["event_id"] for line in _lines(run_dir / "replies.jsonl")] == ["R-1"]
    assert json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["status"] == "running"
    resume_run(setup, run_dir, "rev1", FakeOllama().factory())
    assert sorted(_rows(run_dir)) == ["R-1", "R-2", "R-3", "R-4"]


def _inputs_of(tmp_path: Path) -> RunInputs:
    """The inputs already written in `tmp_path`, without writing them again."""
    return RunInputs(
        ontology_dir=tmp_path / "tree",
        concepts_file=tmp_path / "concepts.json",
        crosswalk_file=tmp_path / "crosswalk.json",
        corpus_file=write_corpus(tmp_path / "corpus.geojson", corpus()),
        adm1_file=tmp_path / "adm1.geojson",
        adm2_file=tmp_path / "adm2.geojson",
        districts_file=tmp_path / "districts.json",
        output_dir=tmp_path / "runs",
    )


# The commands


def _command(monkeypatch: pytest.MonkeyPatch, inputs: RunInputs, fake: FakeOllama) -> None:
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
    monkeypatch.setattr(command, "OllamaChatModel", fake.factory())


def test_the_run_command_runs_every_record_then_resumes_with_exit_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _inputs(tmp_path)
    _command(monkeypatch, inputs, FakeOllama())
    assert command.main(["run", "--code-revision", "rev1", "--all"]) == 0
    (run_dir,) = inputs.output_dir.iterdir()
    assert sorted(_rows(run_dir)) == ["R-1", "R-2", "R-3", "R-4"]
    assert command.main(["run", "--code-revision", "rev1", "--resume", str(run_dir)]) == 0


def test_the_run_command_records_the_pilots_report_with_the_thinking_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _inputs(tmp_path)
    (tmp_path / "pilot.json").write_text(json.dumps({"pilot_id": "pilot-x", "passes": []}), encoding="utf-8")
    _command(monkeypatch, inputs, FakeOllama())
    assert command.main(["run", "--code-revision", "rev1", "--pilot", str(tmp_path / "pilot.json")]) == 0
    (run_dir,) = inputs.output_dir.iterdir()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["thinking_choice"] == {"think": False, "pilot": {"pilot_id": "pilot-x", "passes": []}}
    assert manifest["selection"]["mode"] == "sample"


def test_the_commands_exit_1_when_refused_3_when_the_model_stops_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    features = [*corpus(), record("R-5", "Made up.", explosiveWeapon1="Rocket", perpetratorGroup="Group X")]
    _command(monkeypatch, _inputs(tmp_path / "a", features), FakeOllama())
    assert command.main(["run", "--code-revision", "rev1"]) == 1
    assert "uncovered: explosiveWeapon1 'Rocket'" in caplog.text
    _command(monkeypatch, _inputs(tmp_path / "b"), FakeOllama(digest="0" * 64))
    assert command.main(["pilot", "--code-revision", "rev1"]) == 3


def test_the_pilot_command_writes_the_pilot_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _inputs(tmp_path)
    _command(monkeypatch, inputs, FakeOllama())
    assert command.main(["pilot", "--code-revision", "rev1"]) == 0
    (pilot_dir,) = inputs.output_dir.iterdir()
    assert sorted(path.name for path in pilot_dir.iterdir()) == ["off-1", "off-2", "on", "pilot.json"]


def test_the_pilot_command_runs_the_passes_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _inputs(tmp_path)
    _command(monkeypatch, inputs, FakeOllama())
    assert command.main(["pilot", "--code-revision", "rev1", "--passes", "off-1", "off-2"]) == 0
    (pilot_dir,) = inputs.output_dir.iterdir()
    assert sorted(path.name for path in pilot_dir.iterdir()) == ["off-1", "off-2", "pilot.json"]


def test_all_and_resume_exclude_each_other() -> None:
    with pytest.raises(SystemExit) as stopped:
        command.main(["run", "--code-revision", "rev1", "--all", "--resume", "somewhere"])
    assert stopped.value.code == 2


def test_a_new_runs_manifest_carries_the_rules_source_key_beside_the_attribution_line(tmp_path: Path) -> None:
    """VX.84 (owner, 2026-10-15): the source is named by a short fixed key; the attribution line is display text."""
    run_dir, _, setup = _run_all(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert setup.rules["corpus"]["source_key"] == "aoav"
    assert (manifest["source_key"], manifest["source"]) == ("aoav", setup.source)


# M-29 (Phase 10e): a record ID reaches the terminal escaped


def test_a_record_id_is_logged_with_its_control_characters_escaped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The corpus check refuses such an ID (M-29); the log escapes it as well, for a record that comes another way."""
    setup = _setup(_inputs(tmp_path))
    marked = tuple(replace(r, event_id=f"{r.event_id}\x1b]52;c;eA==\x07\x9b2J") for r in setup.records)
    hostile = replace(setup, records=marked)
    with caplog.at_level(logging.INFO, "landrelease_llm.extraction.run"):
        start_run(hostile, all_selection(hostile), "rev1", FakeOllama().factory())
    lines = [m for m in caplog.messages if m.startswith("record ")]
    assert len(lines) == len(setup.records)
    assert all("\\x1b]52;c;eA==\\x07\\x9b2J" in line for line in lines)
    assert not any(char in "".join(caplog.messages) for char in "\x1b\x07\x9b")
