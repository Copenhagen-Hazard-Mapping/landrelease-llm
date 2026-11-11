# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading CHM's ontology workbooks into concepts, labels, facets and definitions.

Synthetic rows and workbooks only, built here; no CHM content. No database.
"""

import hashlib
from dataclasses import astuple
from pathlib import Path

import openpyxl
import pytest

from landrelease_llm.database import ConfigError
from landrelease_llm.ontology.importer import load_ontology
from landrelease_llm.ontology.parse import (
    OntologyRowError,
    attach_synonyms,
    normalise,
    parse_ikmaa_tree,
    parse_landmine,
)
from landrelease_llm.ontology.rules import load_rules
from landrelease_llm.ontology.workbook import ontology_dir, read_workbook

LANG = "xx"  # the language comes from the rules; any registered code will do here

EVENT_RULE = {
    "scheme": "t-event",
    "title": "Test events",
    "kind": "event",
    "levels": 4,
    "grouping": ["byClass"],
    "description_column": "Note text",
}
LANDMINE_RULE = {
    "scheme": "t-mine",
    "title": "Test mines",
    "levels": 3,
    "leaf_kind": "item_model",
    "class_kind": "entity",
    "facet_columns": ["Aim group", "Shape group"],
    "attrs_columns": {"Origin group": "origin_group"},
    "source_url_column": "Reference link",
    "confidence_column": "Certainty",
}
SYNONYM_RULE = {
    "match_kind": "item_model",
    "canonical": "main_device",
    "label": "alt_name",
    "type": "alt_kind",
    "source_url": "ref_link",
    "confidence": "certainty",
    "path_columns": {"Level 2": 1},
    "facet_columns": {"aim_group": "Aim group"},
}


def _tree(levels: int, *nodes: tuple[int, str], **extra: list[object]) -> list[dict[str, object]]:
    """Rows of a tree sheet: one (level, name) per row, plus extra columns given per row."""
    rows = []
    for index, (level, name) in enumerate(nodes):
        row: dict[str, object] = {f"Level {n}": None for n in range(1, levels + 1)}
        row[f"Level {level}"] = name
        row.update({column: values[index] for column, values in extra.items()})
        rows.append(row)
    return rows


def _mine_rows(*nodes: tuple[int, str]) -> list[dict[str, object]]:
    blank = [None] * len(nodes)
    return _tree(
        3,
        *nodes,
        **{
            "Aim group": blank,
            "Shape group": blank,
            "Origin group": blank,
            "Reference link": blank,
            "Certainty": blank,
        },
    )


def test_normalise_folds_case_and_unifies_hyphens_underscores_and_spaces() -> None:
    assert normalise("  PMN-2  Mine_x ") == "pmn 2 mine x"


def test_ikmaa_tree_gives_one_node_per_row_with_path_parent_kind_and_definition() -> None:
    rows = _tree(
        4,
        (1, "event"),
        (2, "incident"),
        (3, "byClass"),
        (4, "leafA"),
        (2, "other"),
        **{"Note text": [None, "An incident.", None, None, None]},
    )

    parsed = parse_ikmaa_tree("Happening_Sheet", rows, EVENT_RULE, LANG)

    assert [(c.id, c.kind, c.path, c.depth, c.parent_id) for c in parsed.concepts] == [
        ("t-event:event", "grouping", ("event",), 1, None),
        ("t-event:incident", "event", ("event", "incident"), 2, "t-event:event"),
        ("t-event:byClass", "grouping", ("event", "incident", "byClass"), 3, "t-event:incident"),
        ("t-event:leafA", "event", ("event", "incident", "byClass", "leafA"), 4, "t-event:byClass"),
        ("t-event:other", "event", ("event", "other"), 2, "t-event:event"),
    ]
    assert all(c.attrs["interim_id"] is True for c in parsed.concepts)
    assert [(d.concept_id, d.lang, d.definition) for d in parsed.definitions] == [
        ("t-event:incident", LANG, "An incident.")
    ]
    assert [(lb.concept_id, lb.label, lb.label_type, lb.lang) for lb in parsed.labels][:2] == [
        ("t-event:event", "event", "pref", LANG),
        ("t-event:incident", "incident", "pref", LANG),
    ]


def test_landmine_ids_are_scheme_and_normalised_path_and_only_the_last_level_is_an_item_model() -> None:
    rows = _mine_rows((1, "DeviceList"), (2, "AP Mine"), (3, "PMN-2 Mine"))
    rows[2].update(
        {
            "Aim group": "Personnel",
            "Shape group": "round; cased",
            "Origin group": "manual",
            "Reference link": "https://example.org/pmn",
            "Certainty": "high",
        }
    )

    parsed = parse_landmine(rows, LANDMINE_RULE, [], LANG)

    assert [(c.id, c.kind, c.parent_id) for c in parsed.concepts] == [
        ("t-mine:devicelist", "entity", None),
        ("t-mine:devicelist|ap mine", "entity", "t-mine:devicelist"),
        ("t-mine:devicelist|ap mine|pmn 2 mine", "item_model", "t-mine:devicelist|ap mine"),
    ]
    leaf = parsed.concepts[2]
    assert (leaf.source_url, leaf.confidence, leaf.attrs["origin_group"]) == (
        "https://example.org/pmn",
        "high",
        "manual",
    )
    assert [(f.facet, f.value) for f in parsed.facets] == [
        ("Aim group", "Personnel"),
        ("Shape group", "round"),
        ("Shape group", "cased"),
    ]


def test_rows_without_a_level_are_skipped_and_counted() -> None:
    rows = _mine_rows((1, "DeviceList"), (2, "AP Mine"))
    rows.insert(1, {**rows[0], "Level 1": None})

    parsed = parse_landmine(rows, LANDMINE_RULE, [], LANG)

    assert parsed.skipped == 1
    assert len(parsed.concepts) == 2


EXCEPTION = {"sheet": "DeviceList", "levels": {"Level 2": "AV Mine", "Level 3": "AV blast"}}


def _two_level_row() -> dict[str, object]:
    row = _mine_rows((2, "AV Mine"))[0]
    row["Level 3"] = "AV blast"
    return row


def test_exception_row_gives_two_nodes_when_its_upper_level_has_no_row_of_its_own() -> None:
    rows = [*_mine_rows((1, "DeviceList")), _two_level_row(), *_mine_rows((3, "AV blast 2"))]

    parsed = parse_landmine(rows, LANDMINE_RULE, [EXCEPTION], LANG)

    assert [(c.id, c.parent_id) for c in parsed.concepts] == [
        ("t-mine:devicelist", None),
        ("t-mine:devicelist|av mine", "t-mine:devicelist"),
        ("t-mine:devicelist|av mine|av blast", "t-mine:devicelist|av mine"),
        ("t-mine:devicelist|av mine|av blast 2", "t-mine:devicelist|av mine"),
    ]
    assert parsed.issues == ["exception applied: 'AV Mine' / 'AV blast' read as two nodes"]


def test_exception_row_gives_only_the_lower_node_when_its_upper_level_has_a_row_of_its_own() -> None:
    rows = [*_mine_rows((1, "DeviceList"), (2, "AV Mine")), _two_level_row()]

    parsed = parse_landmine(rows, LANDMINE_RULE, [EXCEPTION], LANG)

    assert [(c.id, c.parent_id) for c in parsed.concepts] == [
        ("t-mine:devicelist", None),
        ("t-mine:devicelist|av mine", "t-mine:devicelist"),
        ("t-mine:devicelist|av mine|av blast", "t-mine:devicelist|av mine"),
    ]
    assert parsed.issues == ["exception applied: 'AV Mine' / 'AV blast' read as one node under the existing 'AV Mine'"]


def test_exception_that_matches_no_row_is_reported_not_an_error() -> None:
    parsed = parse_landmine(_mine_rows((1, "DeviceList")), LANDMINE_RULE, [EXCEPTION], LANG)

    assert parsed.issues == ["exception matched no row: 'AV Mine' / 'AV blast'"]


def test_any_other_row_with_more_than_one_level_stops_the_import_naming_its_values() -> None:
    row = _mine_rows((2, "Other"))[0]
    row["Level 3"] = "Child"

    with pytest.raises(OntologyRowError) as excinfo:
        parse_landmine([*_mine_rows((1, "DeviceList")), row], LANDMINE_RULE, [EXCEPTION], LANG)

    assert "'Other'" in str(excinfo.value)
    assert "'Child'" in str(excinfo.value)


def _synonym(canonical: str, label: str, kind: str, **extra: object) -> dict[str, object]:
    return {
        "main_device": canonical,
        "alt_name": label,
        "alt_kind": kind,
        "ref_link": "https://example.org/s",
        "certainty": "medium",
        "Level 2": "AP Mine",
        "aim_group": "Personnel",
        **extra,
    }


def test_synonyms_keep_their_type_verbatim_and_skip_a_repeat_of_the_pref_label() -> None:
    rows = _mine_rows((1, "DeviceList"), (2, "AP Mine"), (3, "PMN-2 Mine"))
    rows[2]["Aim group"] = "Personnel"
    mines = parse_landmine(rows, LANDMINE_RULE, [], LANG)

    parsed = attach_synonyms(
        mines,
        [
            _synonym("PMN-2 Mine", "PMN-2", "some_type_chm_uses"),
            _synonym("PMN-2 Mine", "pmn-2  mine", "canonical_label"),
            _synonym("PMN-2 Mine", "PMN 2", "another_type"),
        ],
        SYNONYM_RULE,
        LANG,
    )

    synonyms = [
        (lb.label, lb.label_type, lb.source_url, lb.confidence) for lb in parsed.labels if lb.label_type != "pref"
    ]
    assert synonyms == [("PMN-2", "some_type_chm_uses", "https://example.org/s", "medium")]
    assert parsed.issues == ["label 'PMN 2' of 't-mine:devicelist|ap mine|pmn 2 mine' repeats 'PMN-2' once normalised"]


def test_a_canonical_name_matching_no_concept_or_several_is_reported_never_guessed() -> None:
    mines = parse_landmine(
        _mine_rows((1, "DeviceList"), (2, "AP Mine"), (3, "Twin"), (2, "AT Mine"), (3, "Twin")), LANDMINE_RULE, [], LANG
    )

    parsed = attach_synonyms(mines, [_synonym("Nowhere", "NW", "t"), _synonym("Twin", "TW", "t")], SYNONYM_RULE, LANG)

    assert [lb for lb in parsed.labels if lb.label_type != "pref"] == []
    assert parsed.issues == [
        "canonical name 'Nowhere' matches no concept; its synonym 'NW' is not attached",
        "canonical name 'Twin' matches 2 concepts; its synonym 'TW' is not attached",
    ]


def test_synonym_columns_that_disagree_with_the_tree_are_reported() -> None:
    rows = _mine_rows((1, "DeviceList"), (2, "AP Mine"), (3, "PMN-2 Mine"))
    rows[2]["Aim group"] = "Personnel"
    mines = parse_landmine(rows, LANDMINE_RULE, [], LANG)

    parsed = attach_synonyms(
        mines,
        [_synonym("PMN-2 Mine", "PMN-2", "t", **{"Level 2": "AT Mine", "aim_group": "Vehicle"})],
        SYNONYM_RULE,
        LANG,
    )

    assert parsed.issues == [
        "synonym row of 'PMN-2 Mine': 'Level 2' is 'AT Mine', the tree says 'AP Mine'",
        "synonym row of 'PMN-2 Mine': 'aim_group' is 'Vehicle', the tree says 'Personnel'",
    ]


def test_ontology_directory_comes_from_env_or_is_refused(tmp_path: Path) -> None:
    assert ontology_dir({"ONTOLOGY_DIR": str(tmp_path)}) == tmp_path
    with pytest.raises(ConfigError) as excinfo:
        ontology_dir({})
    assert "ONTOLOGY_DIR" in str(excinfo.value)


def test_read_workbook_gives_rows_by_header_file_name_and_checksum(tmp_path: Path) -> None:
    path = tmp_path / "Tree.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Happening_Sheet"
    sheet.append(["Level 1", "Level 2", "Note text"])
    sheet.append(["event", None, None])
    sheet.append([None, "incident", "An incident."])
    sheet.append([None, None, None])
    book.save(path)

    workbook = read_workbook(path)

    assert workbook.file_name == "Tree.xlsx"
    assert workbook.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert workbook.sheets["Happening_Sheet"] == [
        {"Level 1": "event", "Level 2": None, "Note text": None},
        {"Level 1": None, "Level 2": "incident", "Note text": "An incident."},
    ]


def test_the_rules_name_the_trees_the_grouping_branches_and_the_exception() -> None:
    """The rules and the exceptions from the synthetic private rules (M-13)."""
    rules, exceptions = load_rules()

    kinds = sorted(rule["kind"] for rule in rules["ikmaa_trees"].values())
    assert kinds == ["entity", "enum", "event", "feature_class"]
    assert rules["ikmaa_trees"]["Happening_Sheet"]["grouping"] == ["groupedHappenings"]
    assert (rules["landmine"]["leaf_kind"], rules["landmine"]["class_kind"]) == ("item_model", "entity")
    assert rules["synonyms"]["scheme"] == "t-mine-synonyms"
    assert exceptions == [{"sheet": "DeviceList", "levels": {"Level 2": "Ground device", "Level 3": "Pressure device"}}]


def _book(path: Path, sheet: str, rows: list[list[object]]) -> None:
    book = openpyxl.Workbook()
    book.active.title = sheet
    for row in rows:
        book.active.append(row)
    book.save(path)


def test_the_synonym_workbook_gets_a_scheme_row_of_its_own_with_file_name_and_checksum(tmp_path: Path) -> None:
    _book(tmp_path / "T.xlsx", "Happening_Sheet", [["Level 1", "Note text"], ["event", None]])
    _book(tmp_path / "M.xlsx", "DeviceList", [["Level 1", "Level 2", "Level 3"], ["DeviceList", None, None]])
    _book(tmp_path / "S.xlsx", "SheetA", [["main_device", "alt_name", "alt_kind"]])
    rules = {
        "language": LANG,
        "workbooks": {"ikmaa": "T.xlsx", "landmine": "M.xlsx", "synonyms": "S.xlsx"},
        "ikmaa_trees": {"Happening_Sheet": {**EVENT_RULE, "levels": 1}},
        "landmine": {**LANDMINE_RULE, "sheet": "DeviceList"},
        "synonyms": {**SYNONYM_RULE, "sheet": "SheetA", "scheme": "t-mine-synonyms", "title": "Test mine synonyms"},
    }

    ontology = load_ontology(tmp_path, rules, [])

    checksum = hashlib.sha256((tmp_path / "S.xlsx").read_bytes()).hexdigest()
    assert astuple(ontology.schemes[-1]) == ("t-mine-synonyms", "Test mine synonyms", "S.xlsx", checksum)
    assert all(c.scheme_id != "t-mine-synonyms" for part in ontology.parts for c in part.concepts)


def test_an_exact_canonical_name_wins_over_names_that_only_coincide_once_normalised() -> None:
    mines = parse_landmine(
        _mine_rows((1, "DeviceList"), (2, "AP Mine"), (3, "PMN-2 Mine"), (2, "AT Mine"), (3, "PMN 2 mine")),
        LANDMINE_RULE,
        [],
        LANG,
    )
    plain = {"Level 2": None, "aim_group": None}

    parsed = attach_synonyms(
        mines,
        [
            _synonym("PMN-2 Mine", "PMN2", "t", **plain),
            _synonym("PMN 2 mine", "PMN two", "t", **plain),
            _synonym("pmn-2  MINE", "X2", "t", **plain),
        ],
        SYNONYM_RULE,
        LANG,
    )

    assert [(lb.concept_id, lb.label) for lb in parsed.labels if lb.label_type != "pref"] == [
        ("t-mine:devicelist|ap mine|pmn 2 mine", "PMN2"),
        ("t-mine:devicelist|at mine|pmn 2 mine", "PMN two"),
    ]
    assert parsed.issues == ["canonical name 'pmn-2  MINE' matches 2 concepts; its synonym 'X2' is not attached"]


def test_openpyxl_parses_the_workbooks_with_defusedxml() -> None:
    """Both workbook readers (`ontology/workbook.py`, `extraction/crosswalk.py`) open their files with openpyxl, which
    uses defusedxml once it is installed (M-09, Phase 1)."""
    assert openpyxl.xml.DEFUSEDXML is True
