# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The run's figures (P5b, Gate 1 package B2, owner, 2026-10-15): the files per selection, the numbers and labels
from the run's files only, the missing inputs, the stale files, the command's exit codes, `evaluate` drawing them
after `metrics.json` (exit 4 when they fail), and a `figures/` directory changing nothing in resume or `evaluate`.

Synthetic runs only, with fixture IDs and labels; `MPLCONFIGDIR` is set to a temporary directory by `conftest.py`.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from extraction_fixture import ONTOLOGY_RULES, write_inputs
from extraction_ollama import FakeOllama, corpus, run_rules

from landrelease_llm.extraction import __main__ as command
from landrelease_llm.extraction import figure_data as data
from landrelease_llm.extraction import figures, paths
from landrelease_llm.extraction.evaluate import evaluate
from landrelease_llm.extraction.figures import NotEvaluated, known, write_figures
from landrelease_llm.extraction.outputs import COLUMNS
from landrelease_llm.extraction.run import all_selection, resume_run, start_run
from landrelease_llm.extraction.setup import RunInputs, prepare

RUN_ID = "20261015T120000Z-rev1"
SOURCE = "Source: a made-up corpus"
PNG = b"\x89PNG\r\n\x1a\n"
RULES = {"evaluation": {"suicide_attack": {"values": {"Yes": "Attack", "No": "No attack"}}}}
STEMS = ("f1_outcomes", "f2_confidence", "f3_weapon_confusion", "f5_killed_suicide")
OUTCOME_FIELDS = (
    "weapon_type",
    "activation",
    "target",
    "perpetrator",
    "legacy_ordnance",
    "province",
    "killed_total",
    "injured_total",
)


def _field(n: int = 10, no_reference: int = 2, scored: int = 6, outcome: tuple[int, int, int] = (3, 2, 1)) -> dict:
    correct, general, wrong = outcome
    level = {"n": 12, "correct": 9, "accuracy": 0.75}
    return {
        "n": n,
        "scored": scored,
        "correct": {"count": correct},
        "more_general": {"count": general},
        "wrong": {"count": wrong},
        "no_reference": {"count": no_reference, "by_reason": {"compound": 1}},
        "by_confidence": {"high": level, "medium": {**level, "n": 4}, "low": level},
        "null": {"reference_0": {"not_stated": 1}},
    }


def _stratum(n: int = 10) -> dict[str, Any]:
    buckets = dict.fromkeys(("equal", "-1", "below_by_more", "above"), 1)
    return {
        "n": n,
        "fields": {name: _field(n) for name in OUTCOME_FIELDS},
        "chm_entries": {"target": _field(8, 0), "perpetrator": _field(8, 0)},
        "weapon_type_confusion": {
            "uxo_block": [
                {"reference": "W-10 kappa", "model": "W-10 kappa", "count": 2},
                {"reference": "W-10 kappa", "model": "unresolved", "count": 1},
            ],
            "other": [
                {"reference": "W-2 beta", "model": "W-2 beta", "count": 3},
                {"reference": "W-2 beta", "model": "W-10 kappa", "count": 1},
                {"reference": "W-1 alpha, W-3 gamma", "model": "W-3 gamma", "count": 1},
            ],
        },
        "legacy_ordnance_by_weapon_type": {
            "W-10": {"yes": {"yes": 1, "no": 0, "unclear": 0}, "no": {"yes": 0, "no": 2, "unclear": 1}}
        },
        "casualties_by_suicide_attack": {
            "field": "attackFlag",
            "killed_total": {"No": buckets, "Yes": {**buckets, "-1": 5}, "Other": buckets, "null": buckets},
            "armed_killed": {},
        },
    }


def _metrics(selection: str = "all", strata: tuple[str, ...] = ("all",)) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "selection": selection,
        "source": SOURCE,
        "reference": {
            "fields": {"legacy_ordnance": "leftOver", "killed_total": ["deadA", "deadB"]},
            "chm_crosswalk": {"file": "Sheet book.xlsx", "sheet": "S1"},
            "reports": {"uxo_block": "W-10 kappa"},
        },
        "strata": {name: _stratum() for name in strata},
    }


def _run_dir(tmp_path: Path, metrics: dict[str, Any] | None = None, rows: int = 3) -> Path:
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": RUN_ID, "model": {"name": "model-x"}}))
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with (run_dir / "extraction.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        for index, (event_class, level) in enumerate([("use", "ADM2"), ("victim_activated", ""), ("", "ADM1")][:rows]):
            writer.writerow({"event_id": f"R-{index}", "event_class": event_class, "area_level": level})
    return run_dir


def _names(paths_written: list[Path]) -> list[str]:
    return sorted(path.name for path in paths_written)


# The files per selection


def test_a_run_of_every_record_gets_one_file_per_figure_each_a_png(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path, _metrics())
    written = write_figures(run_dir, RULES)
    assert _names(written) == sorted(["f0_delivered.png", *(f"{stem}.png" for stem in STEMS)])
    assert all(path.parent == run_dir / "figures" and path.read_bytes().startswith(PNG) for path in written)
    assert not any(path.name.startswith("f4") for path in written)


def test_a_sample_gets_its_figures_per_stratum_and_f0_once(tmp_path: Path) -> None:
    written = write_figures(_run_dir(tmp_path, _metrics("sample", ("mine", "random"))), RULES)
    expected = ["f0_delivered.png", *(f"{stem}_{name}.png" for stem in STEMS for name in ("mine", "random"))]
    assert _names(written) == sorted(expected)


def test_a_pilot_gets_one_file_per_figure(tmp_path: Path) -> None:
    written = write_figures(_run_dir(tmp_path, _metrics("pilot", ("pilot",))), RULES)
    assert _names(written) == sorted(["f0_delivered.png", *(f"{stem}.png" for stem in STEMS)])


# The numbers and labels


def test_f1_bars_are_the_records_with_a_reference_and_their_outcomes() -> None:
    bars = data.outcomes(_stratum())
    assert [bar.name for bar in bars] == [name for name, _, _ in data.OUTCOME_ROWS]
    weapon, chm_target = bars[0], bars[3]
    assert (weapon.n, weapon.counts()) == (8, (3, 2, 1, 2))  # 10 records, 2 without a reference, 6 scored
    assert (chm_target.n, chm_target.counts()) == (8, (3, 2, 1, 2))


def test_f1_leaves_out_a_missing_field_and_logs_it(caplog: pytest.LogCaptureFixture) -> None:
    stratum = _stratum()
    del stratum["fields"]["activation"]
    with caplog.at_level(logging.WARNING):
        bars = data.outcomes(stratum)
    assert "Activation (IEDs)" not in [bar.name for bar in bars] and "fields.activation" in caplog.text


def test_f2_leaves_out_a_level_with_fewer_than_10_records() -> None:
    (name, levels), *_ = data.confidence(_stratum())
    assert name == "Weapon type"
    assert [level and (level.level, level.n, level.accuracy) for level in levels] == [
        ("high", 12, 0.75),
        None,
        ("low", 12, 0.75),
    ]


def test_f2_names_the_uxo_block_by_its_label_from_metrics_and_the_reference_field() -> None:
    sentence = data.uxo_sentence(_metrics(), _stratum())
    assert sentence is not None and "'leftOver' is set for only 1 of 4 records" in sentence and "kappa" in sentence


def test_f3_orders_rows_and_columns_by_stable_id_with_no_answer_always_last() -> None:
    matrix = data.weapon_matrix(_stratum())
    assert matrix.rows == ("W-1 alpha, W-3 gamma", "W-2 beta", "W-10 kappa")  # numeric order: W-2 before W-10
    assert matrix.columns == ("W-2 beta", "W-3 gamma", "W-10 kappa", "unresolved")
    assert matrix.counts == ((0, 1, 0, 0), (3, 0, 1, 0), (0, 0, 2, 1))
    assert [data.label_of(row) for row in matrix.rows] == ["alpha, gamma", "beta", "kappa"]
    assert data.label_of("unresolved") == "no answer"
    assert (matrix.row_n(1), matrix.n) == (4, 8)


def test_f5_rows_take_the_rules_names_first_then_the_other_values_as_written() -> None:
    rows = data.suicide_rows(_stratum(), RULES["evaluation"]["suicide_attack"]["values"])
    assert rows == [
        ("Attack", (1, 5, 1, 1)),
        ("No attack", (1, 1, 1, 1)),
        ("Other", (1, 1, 1, 1)),
        ("null", (1, 1, 1, 1)),
    ]


def test_every_footer_holds_the_run_the_source_line_and_n() -> None:
    assert data.footer(_metrics(), 1234, "more").splitlines() == [f"Run {RUN_ID} | {SOURCE} | n = 1,234", "more"]


def test_f0_counts_every_row_by_event_class_and_place_level() -> None:
    rows = [{"event_class": "use", "area_level": "ADM2"}, {"event_class": "", "area_level": ""}]
    delivered = data.delivered(rows)
    assert (delivered.n, delivered.event_class, delivered.area_level) == (2, {"use": 1, "": 1}, {"ADM2": 1, "": 1})


def test_the_figure_texts_hold_the_runs_labels_and_no_description(tmp_path: Path) -> None:
    drawn = figures._drawn(_run_dir(tmp_path), _metrics(), "model-x", RULES["evaluation"]["suicide_attack"]["values"])
    texts = {
        stem: [text.get_text() for text in figure.findobj(lambda a: hasattr(a, "get_text"))]
        for stem, figure in drawn.items()
        if figure
    }
    assert any("kappa" in text for text in texts["f3_weapon_confusion"])
    assert any("model-x, local" in text and "Sheet book, S1" in text for text in texts["f1_outcomes"])
    assert all(any(f"Run {RUN_ID} | {SOURCE} | n = " in text for text in found) for found in texts.values())


# Missing inputs and old files


def test_without_metrics_json_nothing_is_written(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    with pytest.raises(NotEvaluated, match="evaluate first"):
        write_figures(run_dir, RULES)
    assert not (run_dir / "figures").exists()


def test_without_extraction_csv_only_f0_is_left_out(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    run_dir = _run_dir(tmp_path, _metrics())
    (run_dir / "extraction.csv").unlink()
    with caplog.at_level(logging.WARNING):
        written = write_figures(run_dir, RULES)
    assert _names(written) == sorted(f"{stem}.png" for stem in STEMS) and "f0 left out" in caplog.text


def test_metrics_from_before_b1_and_b2_leave_out_f5_and_the_uxo_sentence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    metrics = _metrics()
    del metrics["reference"]["reports"]
    del metrics["strata"]["all"]["casualties_by_suicide_attack"]
    with caplog.at_level(logging.WARNING):
        written = write_figures(_run_dir(tmp_path, metrics), RULES)
    assert "f5_killed_suicide.png" not in _names(written) and "f2_confidence.png" in _names(written)
    assert "before B1" in caplog.text and "before B2" in caplog.text
    assert data.uxo_sentence(metrics, metrics["strata"]["all"]) is None


def test_files_of_the_known_names_not_written_this_time_are_removed_and_others_kept(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path, _metrics())
    (run_dir / "figures").mkdir()
    for name in ("f5_killed_suicide.png", "f1_outcomes_mine.png", "f4_perpetrator_named.png", "notes.txt"):
        (run_dir / "figures" / name).write_bytes(b"old")
    metrics = _metrics()
    del metrics["strata"]["all"]["casualties_by_suicide_attack"]
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    write_figures(run_dir, RULES)
    left = sorted(path.name for path in (run_dir / "figures").iterdir())
    assert "f5_killed_suicide.png" not in left and "f1_outcomes_mine.png" not in left
    assert {"f4_perpetrator_named.png", "notes.txt", "f1_outcomes.png"} <= set(left)
    assert (known("f3_weapon_confusion_random.png"), known("f4_perpetrator_named.png"), known("f1_outcomes.txt")) == (
        True,
        False,
        False,
    )


# The commands


def test_the_figures_command_exits_0_written_1_without_metrics_2_without_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(command, "load_extraction_rules", lambda: RULES)
    monkeypatch.setattr(command, "read_env_file", lambda: pytest.fail("figures reads no .env"))
    run_dir = _run_dir(tmp_path, _metrics())
    assert command.main(["figures", str(run_dir)]) == 0
    (run_dir / "metrics.json").unlink()
    assert command.main(["figures", str(run_dir)]) == 1
    (run_dir / "metrics.json").write_text(json.dumps(_metrics()), encoding="utf-8")
    (run_dir / "manifest.json").unlink()
    assert command.main(["figures", str(run_dir)]) == 2


def _setup(tmp_path: Path):
    return prepare(RunInputs(**write_inputs(tmp_path, corpus())), run_rules(), ONTOLOGY_RULES, [])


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


def test_evaluate_draws_the_figures_after_metrics_json_and_exits_4_when_they_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs)
    assert command.main(["run", "--code-revision", "rev1", "--all"]) == 0
    (run_dir,) = inputs.output_dir.iterdir()
    assert command.main(["evaluate", "--code-revision", "rev1", str(run_dir)]) == 0
    assert {"f0_delivered.png", "f1_outcomes.png", "f3_weapon_confusion.png"} <= {
        path.name for path in (run_dir / "figures").iterdir()
    }
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    shown = metrics["reference"]["reports"]["uxo_block"]
    assert shown.split(" ", 1)[0] == json.loads(inputs.concepts_file.read_text())["reports"]["uxo_block"]["stable_id"]

    def failing(run_dir: Path, rules: Any) -> list[Path]:
        raise ValueError("a figure failed")

    monkeypatch.setattr(command, "write_figures", failing)
    (run_dir / "metrics.json").unlink()
    assert command.main(["evaluate", "--code-revision", "rev1", str(run_dir)]) == 4
    assert (run_dir / "metrics.json").exists()


def _without(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "evaluated"}


def test_a_figures_directory_changes_nothing_in_resume_or_evaluate(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = start_run(setup, all_selection(setup), "rev1", FakeOllama().factory())
    for name in ("replies.jsonl", "evidence.jsonl"):
        path = run_dir / name
        path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    (run_dir / "figures").mkdir()
    (run_dir / "figures" / "f1_outcomes.png").write_bytes(b"old")
    assert resume_run(setup, run_dir, "rev1", FakeOllama().factory()) == run_dir
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert (manifest["status"], manifest["counts"]) == ("complete", {"extracted": 3, "failed": 1})
    evaluate(setup, [run_dir], "rev2")
    first = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    write_figures(run_dir, setup.rules)
    evaluate(setup, [run_dir], "rev2")
    second = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert _without(first) == _without(second) and first["replay"]["differ"] == []
