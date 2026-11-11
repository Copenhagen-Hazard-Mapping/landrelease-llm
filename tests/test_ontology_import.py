# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Importing the ontology into the database: first import, re-import, renames, disappearing concepts,
and the tagging flags written after an import.

Synthetic workbooks only, written to a temporary directory; the database is the test database at
revision 0003.
"""

import hashlib
from pathlib import Path

import openpyxl
import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.ontology.importer import import_ontology, load_ontology
from landrelease_llm.ontology.tagging import apply_tagging

pytestmark = pytest.mark.db

LANG = "en"
RULES = {
    "language": LANG,
    "workbooks": {"ikmaa": "Tree.xlsx", "landmine": "Mines.xlsx", "synonyms": "Synonyms.xlsx"},
    "ikmaa_trees": {
        "Happening_Sheet": {
            "scheme": "t-event",
            "title": "Test events",
            "kind": "event",
            "levels": 3,
            "grouping": [],
            "description_column": "Note text",
        }
    },
    "landmine": {
        "sheet": "DeviceList",
        "scheme": "t-mine",
        "title": "Test mines",
        "levels": 3,
        "leaf_kind": "item_model",
        "class_kind": "entity",
        "facet_columns": ["Aim group"],
        "attrs_columns": {},
        "source_url_column": "Reference link",
        "confidence_column": "Certainty",
    },
    "synonyms": {
        "sheet": "SheetA",
        "scheme": "t-mine-synonyms",
        "title": "Test mine synonyms",
        "match_kind": "item_model",
        "canonical": "main_device",
        "label": "alt_name",
        "type": "alt_kind",
        "source_url": "ref_link",
        "confidence": "certainty",
        "path_columns": {},
        "facet_columns": {},
    },
}


def _save(path: Path, sheet: str, header: list[str], rows: list[list[object]]) -> None:
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = sheet
    ws.append(header)
    for row in rows:
        ws.append(row)
    book.save(path)


def _workbooks(
    directory: Path,
    *,
    event_leaf: str = "incident",
    mine_leaf: str = "PMN-2 Mine",
    synonyms: tuple[str, ...] = ("PMN2",),
) -> Path:
    _save(
        directory / "Tree.xlsx",
        "Happening_Sheet",
        ["Level 1", "Level 2", "Level 3", "Note text"],
        [["event", None, None, None], [None, event_leaf, None, "An incident."]],
    )
    _save(
        directory / "Mines.xlsx",
        "DeviceList",
        ["Level 1", "Level 2", "Level 3", "Aim group", "Reference link", "Certainty"],
        [
            ["DeviceList", None, None, None, None, None],
            [None, "AP Mine", None, None, None, None],
            [None, None, mine_leaf, "Personnel", "https://example.org/m", "high"],
        ],
    )
    _save(
        directory / "Synonyms.xlsx",
        "SheetA",
        ["main_device", "alt_name", "alt_kind", "ref_link", "certainty"],
        [[mine_leaf, label, "designation_variant", "https://example.org/s", "medium"] for label in synonyms],
    )
    return directory


def _import(url: str, directory: Path) -> dict[str, int]:
    ontology = load_ontology(directory, RULES, [])
    with psycopg.connect(url, connect_timeout=5) as conn:
        return import_ontology(conn, ontology)


def _rows(url: str, query: str) -> list[tuple]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(query).fetchall()


DUMP = {
    "scheme": "SELECT id, title, source_file, version FROM ontology.scheme ORDER BY id",
    "concept": "SELECT id, scheme_id, kind, pref_label_en, path, depth, status, source_url, confidence, attrs "
    "FROM ontology.concept ORDER BY id",
    "label": "SELECT concept_id, label, label_norm, lang, label_type, source_url, confidence "
    "FROM ontology.concept_label ORDER BY concept_id, label_norm",
    "broader": "SELECT concept_id, broader_id FROM ontology.concept_broader ORDER BY 1, 2",
    "facet": "SELECT concept_id, facet, value FROM ontology.concept_facet ORDER BY 1, 2, 3",
    "definition": "SELECT concept_id, lang, definition FROM ontology.concept_definition ORDER BY 1, 2",
}


def _dump(url: str) -> dict[str, list[tuple]]:
    return {table: _rows(url, query) for table, query in DUMP.items()}


@pytest.fixture
def ontology_database(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "0003")
    return empty_database_url


def test_first_import_creates_schemes_concepts_labels_facets_definitions_and_broader_links(
    ontology_database: str, tmp_path: Path
) -> None:
    counts = _import(ontology_database, _workbooks(tmp_path))
    dump = _dump(ontology_database)

    assert [row[0] for row in dump["scheme"]] == ["t-event", "t-mine", "t-mine-synonyms"]
    assert [(r[0], r[2], r[5], r[6]) for r in dump["concept"]] == [
        ("t-event:event", "grouping", 1, "draft"),
        ("t-event:incident", "event", 2, "draft"),
        ("t-mine:devicelist", "entity", 1, "draft"),
        ("t-mine:devicelist|ap mine", "entity", 2, "draft"),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "item_model", 3, "draft"),
    ]
    assert (
        "t-mine:devicelist|ap mine|pmn 2 mine",
        "PMN2",
        "pmn2",
        LANG,
        "designation_variant",
        "https://example.org/s",
        "medium",
    ) in dump["label"]
    assert dump["broader"] == [
        ("t-event:incident", "t-event:event"),
        ("t-mine:devicelist|ap mine", "t-mine:devicelist"),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "t-mine:devicelist|ap mine"),
    ]
    assert dump["facet"] == [("t-mine:devicelist|ap mine|pmn 2 mine", "Aim group", "Personnel")]
    assert dump["definition"] == [("t-event:incident", LANG, "An incident.")]
    assert counts["concepts_inserted"] == 5


def test_a_second_import_of_the_same_workbooks_changes_no_row(ontology_database: str, tmp_path: Path) -> None:
    directory = _workbooks(tmp_path)
    _import(ontology_database, directory)
    before = _dump(ontology_database)

    counts = _import(ontology_database, directory)

    assert _dump(ontology_database) == before
    assert set(counts.values()) == {0}


def test_a_change_of_case_or_spacing_keeps_the_id_and_updates_the_label(ontology_database: str, tmp_path: Path) -> None:
    _import(ontology_database, _workbooks(tmp_path))

    _import(ontology_database, _workbooks(tmp_path, mine_leaf="PMN-2  mine"))

    assert _rows(
        ontology_database, "SELECT id, pref_label_en, status FROM ontology.concept WHERE kind = 'item_model'"
    ) == [("t-mine:devicelist|ap mine|pmn 2 mine", "PMN-2  mine", "draft")]


def test_a_real_rename_gives_a_new_interim_id_and_deprecates_the_old_concept(
    ontology_database: str, tmp_path: Path
) -> None:
    _import(ontology_database, _workbooks(tmp_path))

    counts = _import(ontology_database, _workbooks(tmp_path, event_leaf="incidentRenamed"))

    assert _rows(
        ontology_database, "SELECT id, status FROM ontology.concept WHERE scheme_id = 't-event' ORDER BY id"
    ) == [
        ("t-event:event", "draft"),
        ("t-event:incident", "deprecated"),
        ("t-event:incidentRenamed", "draft"),
    ]
    assert (counts["concepts_inserted"], counts["concepts_deprecated"]) == (1, 1)


def test_a_concept_missing_from_the_next_workbook_is_deprecated_not_deleted(
    ontology_database: str, tmp_path: Path
) -> None:
    _import(ontology_database, _workbooks(tmp_path))
    _save(
        tmp_path / "Tree.xlsx",
        "Happening_Sheet",
        ["Level 1", "Level 2", "Level 3", "Note text"],
        [["event", None, None, None]],
    )

    _import(ontology_database, tmp_path)

    assert _rows(ontology_database, "SELECT status FROM ontology.concept WHERE id = 't-event:incident'") == [
        ("deprecated",)
    ]
    assert _rows(
        ontology_database, "SELECT count(*) FROM ontology.concept_label WHERE concept_id = 't-event:incident'"
    ) == [(1,)]


def test_each_scheme_records_its_workbook_file_name_and_checksum(ontology_database: str, tmp_path: Path) -> None:
    directory = _workbooks(tmp_path)
    _import(ontology_database, directory)

    tree = hashlib.sha256((directory / "Tree.xlsx").read_bytes()).hexdigest()
    mines = hashlib.sha256((directory / "Mines.xlsx").read_bytes()).hexdigest()
    synonyms = hashlib.sha256((directory / "Synonyms.xlsx").read_bytes()).hexdigest()
    assert _rows(ontology_database, "SELECT id, source_file, version FROM ontology.scheme ORDER BY id") == [
        ("t-event", "Tree.xlsx", tree),
        ("t-mine", "Mines.xlsx", mines),
        ("t-mine-synonyms", "Synonyms.xlsx", synonyms),
    ]


ALLOWLIST = [{"label": "PMN", "concept": "t-mine:devicelist|ap mine|pmn 2 mine"}]
LABEL_FLAGS = "SELECT concept_id, label, use_for_tagging FROM ontology.concept_label"


DENYLIST = [
    {"label": "PMN", "concept": "t-mine:devicelist|ap mine|pmn 2 mine"},
    {"label": "PMN2", "concept": "t-mine:devicelist|ap mine|pmn 2 mine"},
]


def _tagging(url: str) -> tuple[int, list[dict[str, str]], list[str]]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        result = apply_tagging(conn, ["t-event", "t-mine"], ALLOWLIST, 4)
    return result.updated, result.excluded, result.allowlist_issues


def _denied_tagging(url: str) -> tuple[int, list[dict[str, str]], list[str]]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        result = apply_tagging(conn, ["t-event", "t-mine"], ALLOWLIST, 4, DENYLIST)
    return result.updated, result.excluded, result.denylist_issues


def test_tagging_follows_length_numeric_ambiguity_grouping_and_the_allowlist(
    ontology_database: str, tmp_path: Path
) -> None:
    _import(ontology_database, _workbooks(tmp_path, event_leaf="AP Mine", synonyms=("PMN2", "PMN", "AP", "1234")))

    updated, excluded, issues = _tagging(ontology_database)

    flags = sorted(_rows(ontology_database, LABEL_FLAGS))
    assert flags == [
        ("t-event:AP Mine", "AP Mine", False),
        ("t-event:event", "event", False),
        ("t-mine:devicelist", "DeviceList", True),
        ("t-mine:devicelist|ap mine", "AP Mine", False),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "1234", False),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "AP", False),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "PMN", True),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "PMN-2 Mine", True),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "PMN2", True),
    ]
    assert sorted((e["concept_id"], e["label"], e["reason"]) for e in excluded) == [
        ("t-event:AP Mine", "AP Mine", "ambiguous"),
        ("t-event:event", "event", "grouping concept"),
        ("t-mine:devicelist|ap mine", "AP Mine", "ambiguous"),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "1234", "purely numeric"),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "AP", "shorter than 4 characters"),
    ]
    assert (updated, issues) == (4, [])


def test_every_excluded_label_is_not_taggable_and_a_second_run_changes_nothing(
    ontology_database: str, tmp_path: Path
) -> None:
    _import(ontology_database, _workbooks(tmp_path, event_leaf="AP Mine", synonyms=("PMN2", "PMN", "AP")))
    _, excluded, _ = _tagging(ontology_database)

    updated, excluded_again, _ = _tagging(ontology_database)

    flags = {(cid, label): flag for cid, label, flag in _rows(ontology_database, LABEL_FLAGS)}
    assert all(flags[(e["concept_id"], e["label"])] is False for e in excluded)
    assert (updated, excluded_again) == (0, excluded)


def test_a_denylisted_label_stops_tagging_even_when_allowlisted_and_a_second_run_changes_nothing(
    ontology_database: str, tmp_path: Path
) -> None:
    _import(ontology_database, _workbooks(tmp_path, event_leaf="AP Mine", synonyms=("PMN2", "PMN")))
    _tagging(ontology_database)

    updated, excluded, issues = _denied_tagging(ontology_database)

    flags = {(cid, label): flag for cid, label, flag in _rows(ontology_database, LABEL_FLAGS)}
    pmn2 = "t-mine:devicelist|ap mine|pmn 2 mine"
    assert (flags[(pmn2, "PMN")], flags[(pmn2, "PMN2")], flags[(pmn2, "PMN-2 Mine")]) == (False, False, True)
    assert sorted((e["label"], e["reason"]) for e in excluded if e["reason"] == "denylisted") == [
        ("PMN", "denylisted"),
        ("PMN2", "denylisted"),
    ]
    assert (updated, issues) == (2, [])
    assert _denied_tagging(ontology_database)[0] == 0
