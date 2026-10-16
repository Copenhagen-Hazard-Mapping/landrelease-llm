# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The two-page app (P5b, Gate 1 package D, owner, 2026-10-15): `ui/entry.py`, the Extraction page
`ui/extraction_page.py` and its pure functions `ui/extraction_view.py`, run with Streamlit's own test runner. VX.77 to
VX.80, VX.86 to VX.94, VX.96.

No server, no browser, no model. The run directories are synthetic, in `tmp_path`, with fixture IDs and tiny PNGs; the
`.env` and the database connection are stand-ins set on the modules the page imports, as in `test_ui_app.py`.
Marked `db`: the status against the test database with a loaded run. How the page looks is the owner's run.
"""

import base64
import csv
import datetime
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any, Self

import psycopg
import pytest
import streamlit as st
from alembic import command as alembic_command
from alembic.config import Config
from extraction_fixture import ONTOLOGY_RULES, write_inputs
from extraction_ollama import FakeOllama, corpus, run_rules
from psycopg import errors
from streamlit.testing.v1 import AppTest
from test_repository_rules import INTERIM_ID, STABLE_ID
from test_run_ui import FAKE_GIT, FAKE_PYTHON  # the stand-ins for git and `.venv/bin/python`

from landrelease_llm import database
from landrelease_llm.database import DEV_URL_KEY
from landrelease_llm.extraction import evaluate, figures, load, run
from landrelease_llm.extraction.load import RECORD_COLUMNS, Option, load_command
from landrelease_llm.extraction.outputs import COLUMNS
from landrelease_llm.extraction.setup import RunInputs, prepare
from landrelease_llm.ui import extraction_page
from landrelease_llm.ui import extraction_view as view

REPO = Path(__file__).resolve().parents[1]
UI = REPO / "src" / "landrelease_llm" / "ui"
PAGE, ENTRY = UI / "extraction_page.py", UI / "entry.py"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
DEV_URL = "postgresql://u@127.0.0.1:5433/landrelease_llm_dev"
SOURCE = "Source: a made-up corpus"
FIELDS = ("weapon_type", "target", "perpetrator", "legacy_ordnance", "killed_total")
LOADED = datetime.datetime(2026, 10, 15, 12, 0, tzinfo=datetime.UTC)


def _figures_of(scored: int) -> dict[str, Any]:
    return {
        "n": 4,
        "scored": scored,
        "accuracy": 0.75,
        "correct": {"count": 3},
        "more_general": {"count": 0},
        "more_general_at_top": 0,
        "wrong": {"count": 1},
        "unresolved": {"count": 0, "by_reason": {}},
        "no_reference": {"count": 0, "by_reason": {}},
    }


def _metrics(selection: str = "all", strata: tuple[str, ...] = ("all",)) -> dict[str, Any]:
    stratum = {
        "n": 4,
        "fields": {name: _figures_of(4) for name in FIELDS},
        "chm_entries": {"target": _figures_of(2), "perpetrator": _figures_of(3)},
    }
    return {"run_id": "x", "selection": selection, "source": SOURCE, "strata": {name: stratum for name in strata}}


def _manifest(run_id: str, started: str | None, selection: str = "all") -> dict[str, Any]:
    manifest = {
        "run_id": run_id,
        "status": "complete",
        "selection": {"mode": selection},
        "model": {"name": "model-x", "digest": "d" * 64},
        "prompt_version": "p1",
        "code_revision": "rev1",
        "counts": {"extracted": 3, "failed": 1},
        "started": started,
        "ended": started,
        "source": SOURCE,
    }
    return manifest if started else {key: value for key, value in manifest.items() if key != "started"}


ROWS = (  # event_id, status, event_class, weapon label, province
    ("R-1", "extracted", "use", "alpha", "North"),
    ("R-2", "extracted", "victim_activated", "beta", ""),
    ("R-3", "failed", "", "", ""),
    ("R-4", "extracted", "use", "alpha", "South"),
)


def _write_csv(path: Path, columns: tuple[str, ...] = COLUMNS) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="", extrasaction="ignore")
        writer.writeheader()
        for event_id, status, event_class, label, province in ROWS:
            stable = "W-1" if label else ""
            writer.writerow(
                {
                    "event_id": event_id,
                    "status": status,
                    "event_class": event_class,
                    "weapon_type_stable_id": stable,
                    "weapon_type_label": label,
                    "weapon_type": "scheme-list:secretNode",  # an interim ID: never shown
                    "province": province,
                    "legacy_ordnance": "unclear",
                    "place_status": "unresolved",
                    "source": SOURCE,
                    "ontology_sha256": "book.xlsx=abc",
                }
            )


def _run_dir(root: Path, name: str, started: str | None = "2026-10-15T10:00:00Z", **parts: Any) -> Path:
    """A run directory; `parts` turns off `metrics`, `csv` or `figures`, or gives a manifest or a selection."""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    selection = parts.get("selection", "all")
    manifest = parts.get("manifest", _manifest(run_dir.name, started, selection))
    (run_dir / "manifest.json").write_text(json.dumps(manifest) if isinstance(manifest, dict) else manifest)
    if parts.get("metrics", True):
        strata = ("mine", "random") if selection == "sample" else (selection,)
        metrics = parts.get("metrics_data") or _metrics(selection, strata)
        (run_dir / "metrics.json").write_text(json.dumps(metrics))
    if parts.get("csv", True):
        _write_csv(run_dir / "extraction.csv", parts.get("columns", COLUMNS))
    if parts.get("figures", True):
        (run_dir / "figures").mkdir()
        stems = ["f0_delivered", *parts.get("figure_stems", ["f1_outcomes", "f3_weapon_confusion"])]
        for stem in stems:
            (run_dir / "figures" / f"{stem}.png").write_bytes(PNG)
    return run_dir


class Connection:
    """A stand-in connection: what the status asked of it."""

    def __init__(self, row: Any = None, error: Exception | None = None) -> None:
        self.row, self.error = row, error
        self.read_only = False
        self.queries: list[str] = []
        self.transactions: list[bool] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def transaction(self) -> "Connection":
        self.transactions.append(self.read_only)
        return self

    def execute(self, query: str, params: Any = None) -> "Connection":
        self.queries.append(query)
        if self.error:
            raise self.error
        return self

    def fetchone(self) -> Any:
        return self.row


@pytest.fixture
def output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`EXTRACT_OUTPUT_DIR` outside the repository; no database configured; every command a stand-in that fails."""
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(database, "read_env_file", lambda: {"EXTRACT_OUTPUT_DIR": str(root)})
    for module, name in ((run, "start_run"), (run, "resume_run"), (evaluate, "evaluate"), (figures, "write_figures")):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("the page called a command"))
    monkeypatch.setattr(load, "load_command", lambda *a, **k: pytest.fail("the page loaded"))
    st.cache_data.clear()
    return root


def _page() -> AppTest:
    return AppTest.from_file(str(PAGE), default_timeout=30).run()


def _texts(elements: Any) -> list[str]:
    return [element.value for element in elements]


def _snapshot(root: Path) -> dict[str, float]:
    return {str(path): path.stat().st_mtime for path in sorted(root.rglob("*"))}


# The runs and the summary


def test_the_runs_are_listed_newest_first_pilot_passes_included(output: Path) -> None:
    _run_dir(output, "20261014T100000Z-rev1", "2026-10-14T10:00:00Z")
    _run_dir(output, "20261015T100000Z-rev2", "2026-10-15T10:00:00Z")
    _run_dir(output, "pilot-20261013T100000Z-rev0/off-1", "2026-10-13T10:00:00Z", selection="pilot")
    page = _page()
    assert not page.exception
    assert page.selectbox[0].options == [
        "20261015T100000Z-rev2 · all · complete",
        "20261014T100000Z-rev1 · all · complete",
        "pilot-20261013T100000Z-rev0/off-1 · pilot · complete",
    ]


def test_the_summary_shows_the_manifests_values(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-rev1")
    summary = _texts(_page().markdown)[1]  # [0] is the introduction
    for part in ("**Model:** model-x", "**Prompt version:** p1", "**Code revision:** rev1", "**Selection:** all"):
        assert part in summary
    assert "**Extracted:** 3" in summary and "**Failed:** 1" in summary and f"**Digest:** {'d' * 64}" in summary


def test_a_manifest_without_a_key_shows_a_dash_and_a_run_without_started_sorts_last(output: Path) -> None:
    """VX.86."""
    manifest = {key: value for key, value in _manifest("20261016T100000Z-old", None).items() if key != "model"}
    _run_dir(output, "20261016T100000Z-old", None, manifest=manifest)
    _run_dir(output, "20261015T100000Z-rev1")
    page = _page()
    assert page.selectbox[0].options[-1].startswith("20261016T100000Z-old")
    page = page.selectbox[0].select_index(1).run()
    summary = _texts(page.markdown)[1]
    assert "**Model:** —" in summary and "**Started:** —" in summary and "**Digest:** —" in summary
    assert not page.exception


def test_an_unreadable_manifest_lists_the_run_with_dashes_and_no_traceback(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-bad", manifest="{not json")
    page = _page()
    assert not page.exception
    assert page.selectbox[0].options == ["20261015T100000Z-bad · — · —"]


# Figures, headline table, records


def _tabs(page: AppTest) -> list[tuple[str, int]]:
    """Each tab's label and how many images it holds."""
    return [(tab.label, len(tab.get("image"))) for tab in page.tabs]


def test_one_image_per_png_in_the_order_f0_f1_f3(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-rev1", figure_stems=["f3_weapon_confusion", "f1_outcomes"])
    page = _page()
    images = page.get("image")
    assert len(images) == 3
    assert [path.name for path in view.figure_files(output / "20261015T100000Z-rev1")] == [
        "f0_delivered.png",
        "f1_outcomes.png",
        "f3_weapon_confusion.png",
    ]
    assert _tabs(page) == [("Delivered", 1), ("Outcomes", 1), ("Weapon confusion", 1)]


def test_one_tab_per_png_in_the_order_f0_f1_f2_f3_f5_with_the_owners_labels(output: Path) -> None:
    """VX.93: the five figures, written out of order."""
    stems = ["f5_killed_suicide", "f3_weapon_confusion", "f2_confidence", "f1_outcomes"]
    _run_dir(output, "20261015T100000Z-rev1", figure_stems=stems)
    page = _page()
    assert _tabs(page) == [
        ("Delivered", 1),
        ("Outcomes", 1),
        ("Confidence", 1),
        ("Weapon confusion", 1),
        ("Casualties by suicide attack", 1),
    ]
    assert len(page.get("image")) == 5 and not page.exception


def test_a_sample_run_shows_one_strata_figures_under_a_stratum_choice(output: Path) -> None:
    stems = ["f1_outcomes_mine", "f1_outcomes_random"]
    _run_dir(output, "20261015T100000Z-rev1", selection="sample", figure_stems=stems)
    page = _page()
    assert page.selectbox[1].label == "Stratum" and page.selectbox[1].options == ["mine", "random"]
    assert len(page.get("image")) == 2  # f0 and f1 of mine
    assert _tabs(page) == [("Delivered", 1), ("Outcomes", 1)]
    captions = [image.proto.imgs[0].caption for tab in page.tabs for image in tab.get("image")]
    assert captions == ["f0_delivered.png", "f1_outcomes_mine.png"]
    page = page.selectbox[1].select("random").run()
    assert len(page.get("image")) == 2 and _tabs(page) == [("Delivered", 1), ("Outcomes", 1)]
    captions = [image.proto.imgs[0].caption for tab in page.tabs for image in tab.get("image")]
    assert captions == ["f0_delivered.png", "f1_outcomes_random.png"]


def test_the_headline_table_has_the_gate_1_columns_and_the_chm_only_rows(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-rev1")
    table = _page().dataframe[0].value
    assert list(table.columns) == list(view.figure_data.HEADLINE_COLUMNS)
    assert list(table["Field"]) == [
        "weapon type",
        "target",
        "target, CHM only",
        "perpetrator",
        "perpetrator, CHM only",
        "legacy ordnance",
        "killed total",
    ]
    assert list(table["Scored"])[2] == "2" and list(table["More general (at root)"])[5] == "—"
    assert set(table["Accuracy"]) == {"0.7500"}


def test_the_records_table_has_the_stored_columns_and_no_evidence_interim_id_or_source(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-rev1")
    page = _page()
    records = page.dataframe[1].value
    assert list(records.columns) == list(RECORD_COLUMNS)
    for absent in ("evidence", "weapon_type", "target", "source", "ontology_sha256", "run_id"):
        assert absent not in records.columns
    assert "scheme-list:secretNode" not in records.to_string()
    assert f"4 of 4 records · {SOURCE}" in _texts(page.caption)


@pytest.mark.parametrize(
    ("label", "choice", "kept"),
    [
        ("Event class (empty: all)", ["none"], ["R-3"]),
        ("Weapon type (empty: all)", ["alpha"], ["R-1", "R-4"]),
        ("Province (empty: all)", ["none"], ["R-2", "R-3"]),
        ("Status (empty: all)", ["failed"], ["R-3"]),
    ],
)
def test_each_filter_reduces_the_rows(output: Path, label: str, choice: list[str], kept: list[str]) -> None:
    _run_dir(output, "20261015T100000Z-rev1")
    page = _page()
    (box,) = [box for box in page.multiselect if box.label == label]
    page = box.set_value(choice).run()
    assert list(page.dataframe[1].value["event_id"]) == kept


def test_the_filters_offer_none_and_unresolved_for_empty_cells() -> None:
    rows = [{"event_class": "", "weapon_type_label": "", "province": "", "status": "failed"}]
    assert view.filter_options(rows) == {
        "Event class": ["none"],
        "Weapon type": ["unresolved"],
        "Province": ["none"],
        "Status": ["failed"],
    }


# Edge cases


def test_without_runs_the_page_says_so(output: Path) -> None:
    assert _texts(_page().info) == ["No runs in EXTRACT_OUTPUT_DIR"]


@pytest.mark.parametrize("env", [{}, {"EXTRACT_OUTPUT_DIR": str(REPO / "runs")}])
def test_an_output_directory_unset_or_inside_the_repository_is_an_error_on_this_page(
    output: Path, monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    monkeypatch.setattr(database, "read_env_file", lambda: env)
    page = _page()
    assert "EXTRACT_OUTPUT_DIR" in page.error[0].value and not page.exception


def test_without_figures_metrics_or_csv_the_page_says_which_and_shows_the_rest(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-rev1", metrics=False, csv=False, figures=False)
    page = _page()
    assert _texts(page.info) == [view.NO_FIGURES, view.NOT_EVALUATED, view.NO_CSV]
    assert "**Model:** model-x" in _texts(page.markdown)[1] and not page.exception
    assert len(page.tabs) == 0 and len(page.get("image")) == 0


def test_an_older_csv_column_set_replaces_filters_and_table_and_keeps_summary_and_figures(output: Path) -> None:
    """VX.87: the 43-column `extraction.csv` from before `status`."""
    _run_dir(output, "20261015T100000Z-old", columns=tuple(column for column in COLUMNS if column != "status"))
    page = _page()
    assert _texts(page.warning) == ["extraction.csv has an older column set; missing: status"]
    assert len(page.multiselect) == 0 and len(page.dataframe) == 1  # the headline table only
    assert len(page.get("image")) == 3 and "**Model:** model-x" in _texts(page.markdown)[1]
    assert not page.exception


def test_an_older_metrics_json_replaces_the_headline_table_and_keeps_summary_and_figures(output: Path) -> None:
    """VX.87: a key the table needs is missing."""
    metrics = _metrics()
    del metrics["strata"]["all"]["fields"]["target"]["accuracy"]
    _run_dir(output, "20261015T100000Z-old", metrics_data=metrics)
    page = _page()
    assert view.OLDER_METRICS in _texts(page.info)
    assert len(page.dataframe) == 1 and len(page.get("image")) == 3 and not page.exception


def test_a_metrics_json_without_strata_is_older_too() -> None:
    assert view.headline({"run_id": "x"}, None) == view.OLDER_METRICS
    assert view.headline(None, None) == view.NOT_EVALUATED


# The database status


def test_the_status_without_a_database_url_is_not_configured(output: Path) -> None:
    _run_dir(output, "20261015T100000Z-rev1")
    assert "Database not configured" in _texts(_page().caption)


def test_a_url_that_is_not_local_is_not_configured_and_nothing_connects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: pytest.fail("connected"))
    status = view.database_status({DEV_URL_KEY: "postgresql://u@db.example:5433/landrelease_llm_dev"}, "r")
    assert status.startswith("Database not configured:")


@pytest.mark.parametrize(
    ("connection", "expected"),
    [
        (Connection(("aoav", LOADED, True)), "Loaded 2026-10-15T12:00+00:00; the current run of source aoav"),
        (Connection(("aoav", LOADED, False)), "Loaded 2026-10-15T12:00+00:00; not the current run of source aoav"),
        (Connection(None), "Not loaded into the database"),
        (Connection(error=errors.UndefinedTable("no relation")), "Schema extraction not applied"),
        (Connection(error=psycopg.OperationalError("refused")), "Database not reachable: OperationalError"),
    ],
)
def test_the_status_is_one_query_in_one_read_only_transaction(
    monkeypatch: pytest.MonkeyPatch, connection: Connection, expected: str
) -> None:
    """VX.88: read-only at the connection, set before the transaction begins."""
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: connection)
    assert view.database_status({DEV_URL_KEY: DEV_URL}, "20261015T100000Z-rev1") == expected
    assert connection.transactions == [True]
    assert connection.queries == [view.STATUS_QUERY]


def test_the_page_shows_the_status_from_the_stand_in(output: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run_dir(output, "20261015T100000Z-rev1")
    monkeypatch.setattr(database, "read_env_file", lambda: {"EXTRACT_OUTPUT_DIR": str(output), DEV_URL_KEY: DEV_URL})
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Connection(("aoav", LOADED, True)))
    assert "Loaded 2026-10-15T12:00+00:00; the current run of source aoav" in _texts(_page().caption)


# Nothing written, nothing called


def test_the_page_writes_nothing_and_calls_no_command(output: Path) -> None:
    """VX.80: the commands are stand-ins that fail when called (the `output` fixture)."""
    _run_dir(output, "20261015T100000Z-rev1")
    _run_dir(output, "20261014T100000Z-rev0", "2026-10-14T10:00:00Z", selection="sample")
    before = _snapshot(output)
    page = _page()
    page = page.selectbox[0].select_index(1).run()
    page = page.multiselect[0].set_value(["use"]).run()
    assert not page.exception
    assert _snapshot(output) == before


# The entry file


def test_the_entry_file_has_ask_on_app_py_by_default_and_extraction_on_the_new_page(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VX.77: the Ask page runs `app.py` unchanged and keeps its own refusals (here: no code revision)."""
    monkeypatch.delenv("LANDRELEASE_CODE_REVISION", raising=False)
    page = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    assert not page.exception
    assert page.title[0].value == "LandRelease Assistant"
    assert "LANDRELEASE_CODE_REVISION" in page.error[0].value
    page = page.switch_page("extraction_page.py").run()
    assert page.title[0].value == "Extraction" and not page.exception


def test_the_entry_file_declares_exactly_the_two_pages() -> None:
    text = ENTRY.read_text(encoding="utf-8")
    assert 'st.Page("app.py", title="Ask", default=True)' in text
    assert 'st.Page("extraction_page.py", title="Extraction")' in text


# Against the test database


@pytest.mark.db
def test_the_status_against_the_test_database(empty_database_url: str, alembic_config: Config, tmp_path: Path) -> None:
    """VX.79, VX.88: before 0006, a run not loaded, then loaded and current."""
    env = {DEV_URL_KEY: empty_database_url}
    alembic_command.upgrade(alembic_config, "0005")
    assert view.database_status(env, "x") == view.NOT_APPLIED
    alembic_command.upgrade(alembic_config, "0006")
    setup = prepare(RunInputs(**write_inputs(tmp_path, corpus())), run_rules(), ONTOLOGY_RULES, [])
    run_dir = run.start_run(setup, run.all_selection(setup), "rev1", FakeOllama().factory())
    assert view.database_status(env, run_dir.name) == "Not loaded into the database"
    assert load_command(empty_database_url, run_dir, setup.rules, frozenset({Option.CURRENT})) == 0
    status = view.database_status(env, run_dir.name)
    assert status.startswith("Loaded ") and status.endswith("; the current run of source aoav")


def test_run_app_sh_starts_the_entry_file_from_the_repository_with_the_revision(tmp_path: Path) -> None:
    """VX.77: as `run_ui.sh`, with stand-ins for git and for `.venv/bin/python` (the pattern of `test_run_ui.py`)."""
    root = tmp_path / "repo"
    for path, text in (
        (root / "scripts" / "run_app.sh", (REPO / "scripts" / "run_app.sh").read_text()),
        (root / ".venv" / "bin" / "python", FAKE_PYTHON),
        (tmp_path / "bin" / "git", FAKE_GIT),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    record = tmp_path / "record.txt"
    environ = {key: value for key, value in os.environ.items() if key != "HF_HUB_OFFLINE"}
    environ |= {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "FAKE_RECORD": str(record), "FAKE_GIT_STATUS": " M x"}
    result = subprocess.run(
        ["/bin/bash", str(root / "scripts" / "run_app.sh")],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,  # asserted below
    )
    assert result.returncode == 0, result.stderr
    assert dict(line.split("=", 1) for line in record.read_text().splitlines()) == {
        "cwd": str(root.resolve()),
        "LANDRELEASE_CODE_REVISION": "abc1234-dirty",
        "HF_HUB_OFFLINE": "1",
        "args": "-m streamlit run src/landrelease_llm/ui/entry.py",
    }


# Owner decisions after D (2026-10-15)


def _varied_stratum() -> dict[str, Any]:
    """Every field of f1 with its own counts, so a row taken from the wrong field would show."""
    names = ("weapon_type", "activation", "target", "perpetrator", "legacy_ordnance", "province")
    fields = {}
    for index, name in enumerate((*names, "killed_total", "injured_total")):
        entry = _figures_of(10 + index)
        entry |= {"n": 40 + index, "correct": {"count": 5 + index}, "more_general": {"count": 2 + index}}
        entry |= {"wrong": {"count": 1 + index}, "more_general_at_top": index}
        fields[name] = entry
    chm = {name: {**fields[name], "correct": {"count": 90 + len(name)}} for name in ("target", "perpetrator")}
    return {"n": 50, "fields": fields, "chm_entries": chm}


def test_the_headline_tables_correct_more_general_and_wrong_are_f1s() -> None:
    """VX.92: one function, `figure_data.outcome`, for both."""
    stratum = _varied_stratum()
    table = {row["Field"]: row for row in view.figure_data.headline_rows(stratum)}
    for (_, where, field), bar in zip(view.figure_data.OUTCOME_ROWS, view.figure_data.outcomes(stratum), strict=True):
        name = field.replace("_", " ") if where == "fields" else f"{field}, CHM only"
        row = table[name]
        assert (row["Correct"], row["Wrong"]) == (f"{bar.correct:,}", f"{bar.wrong:,}")
        if field in view.figure_data.HIERARCHY:
            assert row["More general (at root)"].split(" ")[0] == f"{bar.more_general:,}"


def test_accuracy_is_padded_to_four_places_and_never_rounded_again() -> None:
    """VX.78 note, VX.91: 345/542 is 0.6365 in `metrics.json`; `round(0.6365, 3)` would give 0.636."""
    four = view.figure_data.four_places
    assert (four(0.6365), four(1.0), four(0.5), four(0.0), four(None)) == ("0.6365", "1.0000", "0.5000", "0.0000", "—")
    assert view.figure_data.HEADLINE_COLUMNS[3] == "More general (at root)"


def test_extraction_is_wide_and_ask_is_centered_again_after_a_switch(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VX.89: the calls each run makes, in order; `ui/app.py`'s own call sets no layout."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(st, "set_page_config", lambda **kwargs: calls.append(kwargs))
    monkeypatch.delenv("LANDRELEASE_CODE_REVISION", raising=False)
    page = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    assert calls == [{"layout": "centered"}, {"page_title": "LandRelease Assistant"}]
    calls.clear()
    page = page.switch_page("extraction_page.py").run()
    assert calls == [{"layout": "centered"}, {"page_title": "Extraction", "layout": "wide"}]
    calls.clear()
    page.switch_page("app.py").run()
    assert calls == [{"layout": "centered"}, {"page_title": "LandRelease Assistant"}]


def test_tables_use_the_container_width_figures_900_px_and_the_headline_table_shows_every_row(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VX.89, VX.90, VX.93, VX.94: each image stretches inside a container of 900 px, one per figure."""
    seen: list[tuple[str, dict[str, Any]]] = []
    image, dataframe, container = st.image, st.dataframe, st.container
    monkeypatch.setattr(st, "image", lambda *a, **k: (seen.append(("image", k)), image(*a, **k))[1])
    monkeypatch.setattr(st, "dataframe", lambda *a, **k: (seen.append(("dataframe", k)), dataframe(*a, **k))[1])
    monkeypatch.setattr(st, "container", lambda *a, **k: (seen.append(("container", k)), container(*a, **k))[1])
    _run_dir(output, "20261015T100000Z-rev1")
    assert not _page().exception
    assert all(kwargs["width"] == "stretch" for kind, kwargs in seen if kind in ("dataframe", "image"))
    headline, records = [kwargs for kind, kwargs in seen if kind == "dataframe"]
    assert headline["height"] == "content" and "height" not in records
    width = extraction_page.FIGURE_WIDTH_PX
    figures = [kind for kind, kwargs in seen if kind == "image" or kwargs.get("width") == width]
    assert figures == ["container", "image"] * 3 and width == 900


def test_each_tab_holds_one_container_holding_one_image(output: Path) -> None:
    """VX.94: the container, not the image, is in the tab."""
    _run_dir(output, "20261015T100000Z-rev1")
    page = _page()
    for tab in page.tabs:
        (block,) = tab.children.values()
        assert block.type == "flex_container" and len(block.get("image")) == 1


def test_the_page_uses_no_custom_html_css_or_javascript() -> None:
    """VX.94: Streamlit's own API only."""
    source = PAGE.read_text(encoding="utf-8")
    for name in ("unsafe_allow_html", "st.html", "components", "<style", "<script"):
        assert name not in source


# The introduction (VX.96)


def _top_level(page: AppTest) -> list[str]:
    """The main area's elements in order, by type."""
    return [node.type for node in page.main.children.values()]


@pytest.mark.parametrize(
    "state",
    ["a run", "no runs", "output directory unset", "output directory inside the repository", "a bare run"],
)
def test_the_introduction_is_shown_once_under_the_title_in_every_state(
    output: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    if state == "a run":
        _run_dir(output, "20261015T100000Z-rev1")
    if state == "a bare run":
        _run_dir(output, "20261015T100000Z-rev1", metrics=False, csv=False, figures=False)
    if state.startswith("output directory"):
        env = {} if state.endswith("unset") else {"EXTRACT_OUTPUT_DIR": str(REPO / "runs")}
        monkeypatch.setattr(database, "read_env_file", lambda: env)
    page = _page()
    assert not page.exception
    texts = _texts(page.markdown)
    assert texts[0] == extraction_page.INTRODUCTION and texts.count(extraction_page.INTRODUCTION) == 1
    assert _top_level(page)[:2] == ["title", "markdown"]
    if state in ("a run", "a bare run"):
        assert _top_level(page).index("selectbox") > 1


def test_the_introduction_is_two_paragraphs_with_ingest_as_code_and_typographic_apostrophes() -> None:
    text = extraction_page.INTRODUCTION
    first, second = text.split("\n\n")
    assert first.startswith("This page shows how a language model") and first.endswith("necessarily a model error.")
    assert second.startswith("These results were produced") and second.endswith("as they arrive.")
    assert "\n" not in first + second and "  " not in text
    assert "A single command, `ingest`, checks the input" in second and text.count("`") == 2
    assert text.count("’") == 5 and "'" not in text
    assert "translated through our crosswalk where needed" in first
    assert "The extraction sends no data to an external service." in second
    assert not STABLE_ID.search(text) and not INTERIM_ID.search(text)
