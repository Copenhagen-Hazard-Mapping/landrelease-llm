# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Revision 0006: schema `extraction` — `runs`, `records`, `current` and the view `records_current` (P5b, Gate 1
package C, owner, 2026-10-15). VX.71, and the refusals of VX.83 and VX.84 at the database.

Tests marked `db` run against the owner's local test container, each on a freshly created database.
"""

from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from psycopg import errors
from test_migrations import _execute, _rows, _snapshot

from landrelease_llm.extraction.load import RECORD_COLUMNS

RUN_ID, KEY, DIGEST = "20261015T120000Z-rev1", "src", "0123456789abcdef" * 4
RUN = {
    "run_id": RUN_ID,
    "source_key": KEY,
    "attribution": "Source: a made-up corpus",
    "code_revision": "rev1",
    "prompt_version": "p1",
    "model": "model-x",
    "model_digest": DIGEST,
    "selection": "all",
    "started": "2026-10-15T12:00:00Z",
    "ended": "2026-10-15T12:01:00Z",
    "counts": '{"extracted": 1, "failed": 0}',
    "input_hashes": "{}",
    "manifest": "{}",
}
EXTRACTED = {
    "run_id": RUN_ID,
    "source_key": KEY,
    "event_id": "R-1",
    "status": "extracted",
    "weapon_type_stable_id": "W-1",
    "weapon_type_label": "alpha",
    "legacy_ordnance": "yes",
    "killed_total": 2,
    "event_class": "use",
    "place_status": "resolved",
    "area_id": "D-1",
    "area_name": "District one",
    "area_level": "ADM2",
    "weapon_type_confidence": "high",
}
FAILED = {
    "run_id": RUN_ID,
    "source_key": KEY,
    "event_id": "R-2",
    "status": "failed",
    "legacy_ordnance": "unclear",
    "place_status": "unresolved",
}


def _literal(value: Any) -> str:
    if value is None:
        return "NULL"
    return str(value) if isinstance(value, int) else "'" + str(value).replace("'", "''") + "'"


def _insert(table: str, row: dict[str, Any]) -> str:
    values = ", ".join(_literal(value) for value in row.values())
    return f"INSERT INTO extraction.{table} ({', '.join(row)}) VALUES ({values})"


def _at_0006(alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0006")


def test_revision_0006_follows_0005_and_is_the_head(alembic_config: Config) -> None:
    scripts = ScriptDirectory.from_config(alembic_config)

    assert scripts.get_current_head() == "0006"
    assert scripts.get_revision("0006").down_revision == "0005"


@pytest.mark.db
def test_the_schema_holds_the_three_tables_and_the_view_with_the_records_columns_of_the_csv(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0006(alembic_config)

    relations = _rows(
        empty_database_url,
        "SELECT c.relname, c.relkind::text FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'extraction' AND c.relkind IN ('r', 'v') ORDER BY 1",
    )
    assert relations == [("current", "r"), ("records", "r"), ("records_current", "v"), ("runs", "r")]
    columns = _rows(
        empty_database_url,
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'extraction' AND table_name = 'records' ORDER BY ordinal_position",
    )
    assert [name for name, _ in columns] == ["run_id", "source_key", *RECORD_COLUMNS]
    counts = {"civilians_killed", "civilians_injured", "armed_killed", "armed_injured", "killed_total", "injured_total"}
    assert {name for name, kind in columns if kind == "integer"} == counts
    assert {kind for name, kind in columns if name not in counts} == {"text"}
    every = _rows(
        empty_database_url, "SELECT column_name FROM information_schema.columns WHERE table_schema = 'extraction'"
    )
    for word in ("geom", "coord", "lon", "lat", "evidence", "description", "interim"):
        assert not [name for (name,) in every if word in name]


@pytest.mark.db
def test_an_extracted_and_a_failed_record_are_stored_and_the_view_follows_current(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0006(alembic_config)

    _execute(empty_database_url, _insert("runs", RUN), _insert("records", EXTRACTED), _insert("records", FAILED))
    assert _rows(empty_database_url, "SELECT count(*) FROM extraction.records_current") == [(0,)]
    _execute(empty_database_url, _insert("current", {"source_key": KEY, "run_id": RUN_ID}))

    assert _rows(
        empty_database_url, "SELECT event_id, status, legacy_ordnance FROM extraction.records_current ORDER BY 1"
    ) == [("R-1", "extracted", "yes"), ("R-2", "failed", "unclear")]


@pytest.mark.db
@pytest.mark.parametrize(
    "changes",
    [
        {"model_digest": "sha256:" + DIGEST},
        {"model_digest": DIGEST.upper()},
        {"model_digest": DIGEST[:63]},
        {"run_id": "run-1"},
        {"source_key": "AOAV"},
        {"selection": "some"},
        {"ended": "2026-10-15T11:00:00Z"},
    ],
)
def test_a_run_outside_its_domain_is_refused(
    empty_database_url: str, alembic_config: Config, changes: dict[str, str]
) -> None:
    _at_0006(alembic_config)

    with pytest.raises(errors.CheckViolation):
        _execute(empty_database_url, _insert("runs", {**RUN, **changes}))


@pytest.mark.db
def test_the_full_runs_digest_form_and_a_pilot_pass_id_are_accepted(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0006(alembic_config)

    pilot = {**RUN, "run_id": "pilot-20261014T103517Z-040b2e6-off-1", "selection": "pilot"}
    _execute(empty_database_url, _insert("runs", RUN), _insert("runs", pilot))

    assert _rows(empty_database_url, "SELECT count(*) FROM extraction.runs") == [(2,)]


@pytest.mark.db
@pytest.mark.parametrize(
    "changes",
    [
        {"status": "partial"},
        {"legacy_ordnance": "maybe"},
        {"killed_total": -1},
        {"event_class": "other"},
        {"place_status": "found"},
        {"area_level": "ADM3"},
        {"weapon_type_confidence": "certain"},
        {"weapon_type_label": None},
        {"area_id": None, "area_name": None, "area_level": None},
        {"area_name": None},
    ],
)
def test_an_extracted_record_outside_its_domain_is_refused(
    empty_database_url: str, alembic_config: Config, changes: dict[str, Any]
) -> None:
    _at_0006(alembic_config)
    _execute(empty_database_url, _insert("runs", RUN))

    with pytest.raises(errors.CheckViolation):
        _execute(empty_database_url, _insert("records", {**EXTRACTED, **changes}))


@pytest.mark.db
@pytest.mark.parametrize(
    "changes",
    [
        {"weapon_type_stable_id": "W-1", "weapon_type_label": "alpha"},
        {"killed_total": 1},
        {"event_class": "use"},
        {"place_confidence": "low"},
        {"legacy_ordnance": "yes"},
        {"place_reason": "not_stated"},
    ],
)
def test_a_failed_record_with_a_value_is_refused_by_the_failed_record_check(
    empty_database_url: str, alembic_config: Config, changes: dict[str, Any]
) -> None:
    """VX.83: a failed row holds no concept, count, event class or confidence, as `extraction.csv` writes it."""
    _at_0006(alembic_config)
    _execute(empty_database_url, _insert("runs", RUN))

    with pytest.raises(errors.CheckViolation, match="records_failed_check"):
        _execute(empty_database_url, _insert("records", {**FAILED, **changes}))


@pytest.mark.db
def test_a_record_or_a_current_row_naming_another_source_key_is_refused(
    empty_database_url: str, alembic_config: Config
) -> None:
    """VX.84: the source key is part of the composite foreign keys."""
    _at_0006(alembic_config)
    _execute(empty_database_url, _insert("runs", RUN))

    with pytest.raises(errors.ForeignKeyViolation):
        _execute(empty_database_url, _insert("records", {**EXTRACTED, "source_key": "other"}))
    with pytest.raises(errors.ForeignKeyViolation):
        _execute(empty_database_url, _insert("current", {"source_key": "other", "run_id": RUN_ID}))


@pytest.mark.db
def test_a_current_run_cannot_be_deleted_and_deleting_another_run_deletes_its_records(
    empty_database_url: str, alembic_config: Config
) -> None:
    _at_0006(alembic_config)
    other = "20261015T130000Z-rev2"
    _execute(
        empty_database_url,
        _insert("runs", RUN),
        _insert("records", EXTRACTED),
        _insert("runs", {**RUN, "run_id": other}),
        _insert("records", {**EXTRACTED, "run_id": other}),
        _insert("current", {"source_key": KEY, "run_id": RUN_ID}),
    )

    # ON DELETE RESTRICT refuses with 23001 (restrict_violation) on newer PostgreSQL, 23503 on older (VX.71, note).
    with pytest.raises(errors.IntegrityError) as refused:
        _execute(empty_database_url, f"DELETE FROM extraction.runs WHERE run_id = '{RUN_ID}'")
    assert refused.value.sqlstate in {"23001", "23503"}
    _execute(empty_database_url, f"DELETE FROM extraction.runs WHERE run_id = '{other}'")

    assert _rows(empty_database_url, "SELECT run_id FROM extraction.records") == [(RUN_ID,)]


def _rag_extraction_tables(snapshot: dict[str, list[tuple[str, ...]]]) -> dict[str, list[tuple[str, ...]]]:
    return {
        part: [row for row in rows if row[0] == "rag" and len(row) > 1 and row[1].startswith("extraction")]
        for part, rows in snapshot.items()
    }


@pytest.mark.db
def test_downgrade_0006_drops_schema_extraction_only_and_a_second_upgrade_matches_the_first(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0005")
    at_0005 = _snapshot(empty_database_url)
    command.upgrade(alembic_config, "0006")
    at_0006 = _snapshot(empty_database_url)
    assert _rag_extraction_tables(at_0006) == _rag_extraction_tables(at_0005)  # the 0003 tables unchanged
    assert ("extraction",) in at_0006["schemas"]

    command.downgrade(alembic_config, "0005")
    assert _snapshot(empty_database_url) == at_0005

    command.upgrade(alembic_config, "0006")
    assert _snapshot(empty_database_url) == at_0006
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        version = conn.execute("SELECT version_num FROM rag.alembic_version").fetchall()
    assert version == [("0006",)]
