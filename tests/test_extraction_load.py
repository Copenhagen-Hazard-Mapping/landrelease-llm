# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`load` and `ingest` (P5b, Gate 1 package C, owner, 2026-10-15): VX.72 to VX.76, VX.83 and VX.84.

Without a database: what a load reads, the refusals found in the files, the records as stored (an empty cell NULL, a
failed record as `extraction.csv` writes it), the source key and where it comes from, the command's exit 2 before
connecting, and `ingest` stopping at the first failing step with the commands to continue. Marked `db`: loads into
the test database at revision 0006, each on a freshly created database.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command as alembic_command
from alembic.config import Config
from extraction_fixture import ONTOLOGY_RULES, write_inputs
from extraction_ollama import TEXTS, FakeOllama, corpus, run_rules
from test_migrations import _rows

from landrelease_llm.database import DEV_URL_KEY
from landrelease_llm.extraction import __main__ as command
from landrelease_llm.extraction import load, paths
from landrelease_llm.extraction.load import (
    RECORD_COLUMNS,
    Option,
    file_problems,
    load_command,
    read_plan,
    record_values,
)
from landrelease_llm.extraction.run import all_selection, sample_selection, start_run
from landrelease_llm.extraction.setup import RunInputs, Setup, prepare

NO_OPTIONS: frozenset[Option] = frozenset()
CURRENT = frozenset({Option.CURRENT})
REPLACE = frozenset({Option.REPLACE})


def _setup(tmp_path: Path) -> Setup:
    return prepare(RunInputs(**write_inputs(tmp_path, corpus())), run_rules(), ONTOLOGY_RULES, [])


def _run(setup: Setup, revision: str = "rev1") -> Path:
    """Every record, R-3 failed (the made-up Ollama's reply for it is refused)."""
    return start_run(setup, all_selection(setup), revision, FakeOllama().factory())


def _manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _csv_rows(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "extraction.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _rewrite_csv(run_dir: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with (run_dir / "extraction.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _kinds(run_dir: Path, rules: dict[str, Any], options: frozenset[Option] = NO_OPTIONS) -> list[str]:
    return [problem.kind for problem in file_problems(read_plan(run_dir, rules), options)]


def _named(row: tuple[Any, ...]) -> dict[str, Any]:
    return dict(zip(("run_id", "source_key", *RECORD_COLUMNS), row, strict=True))


def _expected(column: str, value: str) -> int | str | None:
    """A CSV cell as stored: empty is NULL, a count an integer."""
    if value == "":
        return None
    return int(value) if column in load.COUNT_FIELDS else value


# Without a database


def test_a_complete_run_has_no_file_problem_and_its_records_are_the_csvs_rows(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    plan = read_plan(run_dir, setup.rules)
    assert file_problems(plan, CURRENT) == []
    rows = {row[2]: _named(row) for row in record_values(plan)}
    assert sorted(rows) == ["R-1", "R-2", "R-3", "R-4"]
    for csv_row in _csv_rows(run_dir):
        stored = rows[csv_row["event_id"]]
        expected = {column: _expected(column, csv_row[column]) for column in RECORD_COLUMNS}
        assert {column: stored[column] for column in RECORD_COLUMNS} == expected


def test_the_stored_columns_leave_out_the_interim_ids_the_attribution_and_the_workbook_hashes() -> None:
    for left_out in ("run_id", "weapon_type", "activation", "target", "perpetrator", "source", "ontology_sha256"):
        assert left_out not in RECORD_COLUMNS
    assert {"weapon_type_stable_id", "weapon_type_label", "status", "place_confidence"} <= set(RECORD_COLUMNS)


def test_a_failed_record_is_stored_with_status_failed_and_every_value_null(tmp_path: Path) -> None:
    """VX.83: as `extraction.csv` writes it (`outputs.failed_line`, `csv_row`)."""
    setup = _setup(tmp_path)
    plan = read_plan(_run(setup), setup.rules)
    (failed,) = [_named(row) for row in record_values(plan) if row[2] == "R-3"]
    assert (failed["status"], failed["legacy_ordnance"], failed["place_status"]) == ("failed", "unclear", "unresolved")
    written = ("event_id", "status", "legacy_ordnance", "place_status")
    others = {column for column in RECORD_COLUMNS if column not in written}
    assert {column: failed[column] for column in others} == dict.fromkeys(others)


def test_the_source_key_is_the_manifests_or_for_an_older_manifest_the_rules_files(tmp_path: Path) -> None:
    """VX.84."""
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    plan = read_plan(run_dir, {"corpus": {"source_key": "rules_key"}})
    assert (plan.source_key, plan.key_from) == ("aoav", load.FROM_MANIFEST)
    manifest = _manifest(run_dir)
    del manifest["source_key"]
    _write_manifest(run_dir, manifest)
    plan = read_plan(run_dir, {"corpus": {"source_key": "rules_key"}})
    assert (plan.source_key, plan.key_from) == ("rules_key", load.FROM_RULES)


def test_the_file_problems_are_found_and_listed_together(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    rows = _csv_rows(run_dir)
    columns = list(rows[0])
    _rewrite_csv(run_dir, [*rows, rows[0], {**rows[1], "run_id": "another"}], columns[:-1])
    _write_manifest(run_dir, {**_manifest(run_dir), "status": "running"})
    assert _kinds(run_dir, setup.rules) == [
        "run_incomplete",
        "columns_differ",
        "row_count",
        "repeated_event_id",
        "run_id_differs",
    ]
    (run_dir / "extraction.csv").unlink()
    assert _kinds(run_dir, setup.rules) == ["run_incomplete", "no_extraction_csv"]


def test_current_is_refused_for_a_run_whose_selection_is_not_all(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    run_dir = start_run(setup, sample_selection(setup), "rev1", FakeOllama().factory())
    assert _kinds(run_dir, setup.rules, CURRENT) == ["current_not_all"]
    assert _kinds(run_dir, setup.rules) == []


def test_file_problems_refuse_before_connecting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    (run_dir / "extraction.csv").unlink()
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: pytest.fail("connected"))
    assert load_command("postgresql://u@localhost:5433/x_test", run_dir, setup.rules, NO_OPTIONS) == 1


def _command(monkeypatch: pytest.MonkeyPatch, inputs: RunInputs, **extra: str) -> None:
    env = {
        paths.ONTOLOGY_DIR_KEY: str(inputs.ontology_dir),
        paths.CONCEPTS_KEY: str(inputs.concepts_file),
        paths.CROSSWALK_KEY: str(inputs.crosswalk_file),
        paths.CORPUS_KEY: str(inputs.corpus_file),
        paths.ADM1_KEY: str(inputs.adm1_file),
        paths.ADM2_KEY: str(inputs.adm2_file),
        paths.DISTRICTS_KEY: str(inputs.districts_file),
        paths.OUTPUT_DIR_KEY: str(inputs.output_dir),
        **extra,
    }
    monkeypatch.setattr(command, "read_env_file", lambda: env)
    monkeypatch.setattr(command, "load_rules", lambda: (ONTOLOGY_RULES, []))
    monkeypatch.setattr(command, "load_extraction_rules", run_rules)
    monkeypatch.setattr(command, "OllamaChatModel", FakeOllama().factory())


@pytest.mark.parametrize(
    "url", [None, "postgresql://u@localhost:5432/landrelease_llm_dev", "postgresql://u@db.example:5433/x_test"]
)
def test_the_load_command_exits_2_before_connecting_without_a_local_dev_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    """VX.75."""
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs, **({DEV_URL_KEY: url} if url else {}))
    assert command.main(["run", "--code-revision", "rev1", "--all"]) == 0
    (run_dir,) = inputs.output_dir.iterdir()
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: pytest.fail("connected"))
    assert command.main(["load", str(run_dir), "--current"]) == 2
    assert command.main(["load", str(tmp_path / "no-such-run")]) == 2


def test_ingest_stops_at_load_without_a_dev_url_and_logs_the_command_to_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """VX.76: check, run and evaluate done; load exits 2."""
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs)
    with caplog.at_level(logging.INFO):
        assert command.main(["ingest", "--code-revision", "rev1", "--all"]) == 2
    (run_dir,) = inputs.output_dir.iterdir()
    assert (run_dir / "metrics.json").exists() and (run_dir / "figures" / "f1_outcomes.png").exists()
    assert "ingest stopped at load, exit 2" in caplog.text
    assert f"landrelease_llm.extraction load {run_dir} --current)" in caplog.text


def test_ingest_stops_at_run_when_the_model_stops_it_and_logs_resume_evaluate_load_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs)
    monkeypatch.setattr(command, "OllamaChatModel", FakeOllama(unavailable=(TEXTS["R-4"],)).factory())  # the sample
    with caplog.at_level(logging.INFO):
        assert command.main(["ingest", "--code-revision", "rev1"]) == 3
    (run_dir,) = inputs.output_dir.iterdir()
    later = [line for line in caplog.text.splitlines() if "landrelease_llm.extraction " in line]
    assert [line.split("extraction ", 1)[1].split()[0] for line in later] == ["run", "evaluate", "load"]
    assert f"--resume {run_dir}" in later[0] and "--current" not in later[2]


def test_ingest_stops_at_check_with_its_exit_code_and_writes_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs)
    monkeypatch.setattr(command, "run_check", lambda *a: 1)
    assert command.main(["ingest", "--code-revision", "rev1", "--all"]) == 1
    assert list(inputs.output_dir.iterdir()) == []


def test_ingest_exits_4_when_the_figures_fail_and_logs_figures_then_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs)

    def failing(run_dir: Path, rules: Any) -> list[Path]:
        raise ValueError("a figure failed")

    monkeypatch.setattr(command, "write_figures", failing)
    with caplog.at_level(logging.INFO):
        assert command.main(["ingest", "--code-revision", "rev1", "--all"]) == 4
    later = [
        line.split("extraction ", 1)[1].split()[0]
        for line in caplog.text.splitlines()
        if "extraction figures" in line or "extraction load" in line
    ]
    assert later == ["figures", "load"]


# Against the test database at revision 0006


@pytest.fixture
def at_0006(empty_database_url: str, alembic_config: Config) -> str:
    alembic_command.upgrade(alembic_config, "0006")
    return empty_database_url


def _counts(url: str) -> tuple[int, int, int]:
    (row,) = _rows(
        url,
        "SELECT (SELECT count(*) FROM extraction.runs), (SELECT count(*) FROM extraction.records), "
        "(SELECT count(*) FROM extraction.current)",
    )
    return row


@pytest.mark.db
def test_a_load_stores_the_run_and_one_record_per_row_equal_to_the_csv(at_0006: str, tmp_path: Path) -> None:
    """VX.72, VX.83."""
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    (run_dir / "metrics.json").unlink(missing_ok=True)
    assert load_command(at_0006, run_dir, setup.rules, NO_OPTIONS) == 0
    manifest = _manifest(run_dir)
    assert _rows(
        at_0006,
        "SELECT run_id, source_key, attribution, model, model_digest, selection, counts, metrics IS NULL, "
        "input_hashes FROM extraction.runs",
    ) == [
        (
            run_dir.name,
            "aoav",
            manifest["source"],
            manifest["model"]["name"],
            manifest["model"]["digest"],
            "all",
            manifest["counts"],
            True,
            manifest["inputs"],
        )
    ]
    columns = ", ".join(RECORD_COLUMNS)
    stored = _rows(at_0006, f"SELECT run_id, source_key, {columns} FROM extraction.records ORDER BY event_id")
    assert stored == sorted(record_values(read_plan(run_dir, setup.rules)), key=lambda row: row[2])
    failed = _rows(at_0006, "SELECT event_id, status FROM extraction.records WHERE status = 'failed'")
    assert failed == [("R-3", "failed")]


@pytest.mark.db
def test_a_reload_is_refused_with_nothing_changed_and_replace_replaces_it(at_0006: str, tmp_path: Path) -> None:
    """VX.73, VX.74."""
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    assert load_command(at_0006, run_dir, setup.rules, CURRENT) == 0
    before = _rows(at_0006, "SELECT loaded_at FROM extraction.runs")
    assert load_command(at_0006, run_dir, setup.rules, NO_OPTIONS) == 1
    assert _rows(at_0006, "SELECT loaded_at FROM extraction.runs") == before and _counts(at_0006) == (1, 4, 1)

    rows = _csv_rows(run_dir)
    changed = [{**row, "killed_total": "7"} if row["event_id"] == "R-1" else row for row in rows]
    _rewrite_csv(run_dir, changed, list(rows[0]))
    assert load_command(at_0006, run_dir, setup.rules, REPLACE) == 0
    assert _rows(at_0006, "SELECT killed_total FROM extraction.records WHERE event_id = 'R-1'") == [(7,)]
    assert _counts(at_0006) == (1, 4, 1)
    assert _rows(at_0006, "SELECT run_id FROM extraction.current") == [(run_dir.name,)]


@pytest.mark.db
def test_current_switches_between_two_runs_of_one_source_and_the_view_follows(at_0006: str, tmp_path: Path) -> None:
    """VX.74."""
    setup = _setup(tmp_path)
    first, second = _run(setup, "rev1"), _run(setup, "rev2")
    assert load_command(at_0006, first, setup.rules, CURRENT) == 0
    assert load_command(at_0006, second, setup.rules, NO_OPTIONS) == 0
    assert _rows(at_0006, "SELECT DISTINCT run_id FROM extraction.records_current") == [(first.name,)]
    assert load_command(at_0006, second, setup.rules, frozenset({Option.CURRENT, Option.REPLACE})) == 0
    assert _rows(at_0006, "SELECT DISTINCT run_id FROM extraction.records_current") == [(second.name,)]
    assert _rows(at_0006, "SELECT source_key, run_id FROM extraction.current") == [("aoav", second.name)]


@pytest.mark.db
def test_a_refusal_writes_nothing(at_0006: str, tmp_path: Path) -> None:
    """VX.73: --current on a sample."""
    setup = _setup(tmp_path)
    run_dir = start_run(setup, sample_selection(setup), "rev1", FakeOllama().factory())
    assert load_command(at_0006, run_dir, setup.rules, CURRENT) == 1
    assert _counts(at_0006) == (0, 0, 0)


@pytest.mark.db
def test_a_database_error_rolls_the_whole_load_back_and_exits_4(
    at_0006: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """VX.73: the last record breaks a check, after the run's row and the other records were sent."""
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    rows = _csv_rows(run_dir)
    _rewrite_csv(run_dir, [*rows[:-1], {**rows[-1], "legacy_ordnance": "maybe"}], list(rows[0]))
    with caplog.at_level(logging.ERROR):
        assert load_command(at_0006, run_dir, setup.rules, CURRENT) == 4
    assert _counts(at_0006) == (0, 0, 0)
    assert "CheckViolation" in caplog.text and "maybe" not in caplog.text


@pytest.mark.db
def test_a_manifest_without_source_key_is_loaded_with_the_rules_key_and_logged(
    at_0006: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """VX.84."""
    setup = _setup(tmp_path)
    run_dir = _run(setup)
    manifest = _manifest(run_dir)
    del manifest["source_key"]
    _write_manifest(run_dir, manifest)
    with caplog.at_level(logging.INFO):
        assert load_command(at_0006, run_dir, setup.rules, CURRENT) == 0
    assert "manifest has no source_key; using the rules file's 'aoav'" in caplog.text
    assert _rows(at_0006, "SELECT DISTINCT source_key FROM extraction.records") == [("aoav",)]


@pytest.mark.db
def test_a_whole_ingest_loads_its_run_as_current(at_0006: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """VX.76: check, run, evaluate and load through the command."""
    inputs = RunInputs(**write_inputs(tmp_path, corpus()))
    _command(monkeypatch, inputs, **{DEV_URL_KEY: at_0006})
    assert command.main(["ingest", "--code-revision", "rev1", "--all"]) == 0
    (run_dir,) = inputs.output_dir.iterdir()
    assert _rows(at_0006, "SELECT run_id, metrics IS NOT NULL FROM extraction.runs") == [(run_dir.name, True)]
    assert _rows(at_0006, "SELECT source_key, run_id FROM extraction.current") == [("aoav", run_dir.name)]
