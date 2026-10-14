# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Made-up inputs for the extraction's tests (P5b): a small tree with an ID column, the owner's concepts file and
crosswalk, a crosswalk sheet laid out as CHM's is, boundary squares and a few records. Every name, ID and value here
is invented; none comes from CHM, AOAV or a gazetteer.
"""

import copy
import json
from pathlib import Path
from typing import Any

import openpyxl

from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.extraction.concepts import Node, nodes_of, read_stable_ids
from landrelease_llm.ontology.importer import load_ontology
from landrelease_llm.ontology.workbook import read_workbook

ID_COLUMN = "Node ID"
LEVELS = [f"Level {n}" for n in range(1, 5)]
ONTOLOGY_RULES: dict[str, Any] = {
    "language": "en",
    "workbooks": {"ikmaa": "Tree.xlsx", "landmine": "Mines.xlsx", "synonyms": "Synonyms.xlsx"},
    "ikmaa_trees": {
        "DATASET": {
            "scheme": "t-event",
            "title": "Test events",
            "kind": "event",
            "levels": 4,
            "grouping": [],
            "description_column": "Short description",
        },
        "DATASET": {
            "scheme": "t-actor",
            "title": "Test actors",
            "kind": "entity",
            "levels": 4,
            "grouping": [],
            "description_column": "Short description",
        },
    },
    "landmine": {
        "sheet": "LandMine",
        "scheme": "t-mine",
        "title": "Test mines",
        "levels": 3,
        "leaf_kind": "item_model",
        "class_kind": "entity",
        "facet_columns": [],
        "attrs_columns": {},
        "source_url_column": "Source URL",
        "confidence_column": "Confidence",
    },
    "synonyms": {
        "sheet": "Ark1",
        "scheme": "t-mine-synonyms",
        "title": "Test mine synonyms",
        "match_kind": "item_model",
        "canonical": "canonical_mine",
        "label": "synonym_or_abbreviation",
        "type": "synonym_type",
        "source_url": "source_url",
        "confidence": "confidence",
        "path_columns": {},
        "facet_columns": {},
    },
}

# (level, label, stable ID); the order is the tree's.
EVENTS = [
    (1, "incident", "E-1"),
    (2, "humanIncident", "E-2"),
    (3, "blastIncident", "E-3"),
    (4, "airStrike", "E-4"),
    (3, "ied", "E-5"),
    (4, "victimOperated", "E-6"),
    (4, "remoteOperated", "E-7"),
    (3, "mineIncident", "E-8"),
    (2, "naturalIncident", "E-9"),
]
ACTORS = [(1, "actor", "A-1"), (2, "army", "A-2"), (3, "armyNorth", "A-3"), (2, "gang", "A-4"), (2, "groupX", "A-5")]


def save_book(path: Path, sheets: dict[str, list[list[object]]]) -> None:
    """A workbook with one sheet per entry, rows as given, the first row usually the header."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    book.save(path)


def _tree_rows(nodes: list[tuple[int, str, str | None]]) -> list[list[object]]:
    rows: list[list[object]] = [[*LEVELS, "Short description", ID_COLUMN]]
    for level, label, stable_id in nodes:
        cells: list[object] = [None] * len(LEVELS)
        cells[level - 1] = label
        rows.append([*cells, f"A made-up {label}.", stable_id])
    return rows


def write_tree(directory: Path, events: list | None = None, actors: list | None = None) -> Path:
    """The three workbooks the reader needs, in `directory`; `events`/`actors` replace the default nodes."""
    directory.mkdir(parents=True, exist_ok=True)
    save_book(
        directory / "Tree.xlsx",
        {"DATASET": _tree_rows(events or EVENTS), "DATASET": _tree_rows(actors or ACTORS)},
    )
    save_book(
        directory / "Mines.xlsx",
        {
            "LandMine": [
                ["Level 1", "Level 2", "Level 3", "Source URL", "Confidence"],
                ["Mine", None, None, None, None],
                [None, "AP", None, None, None],
                [None, None, "Mine M-1", "https://example.org/m", "high"],
            ]
        },
    )
    save_book(
        directory / "Synonyms.xlsx",
        {
            "Ark1": [
                ["canonical_mine", "synonym_or_abbreviation", "synonym_type", "source_url", "confidence"],
                ["Mine M-1", "M1", "designation_variant", "https://example.org/s", "medium"],
            ]
        },
    )
    return directory


LEVEL_COLUMNS = [f"Ontology level {n}" for n in range(1, 5)]
CHM_ROWS: list[list[object]] = [
    ["explosiveWeapon1", "Air  strike", None, "incident", "humanIncident", "blastIncident", "airStrike"],
    [None, "IED", None, "incident", "humanIncident", "ied", None],
    [None, "Mine", None, "incident", "humanIncident", "mineIncident", None],
    [None, "IED, Mine", None, "TO BE DISCUSSED: two weapons", None, None, None],
    [None, "Unknown weapon", None, None, None, None, None],
    ["perpetratorGroup", "Northern army", "armyNorth", None, None, None, None],
    [None, "Army or gang", "army, gang", None, None, None, None],
    [None, "Army or local gang", "army, localGang", None, None, None, None],
    [None, "Local gang", "localGang", None, None, None, None],
    [None, "unknown", None, None, None, None, None],
    ["intendedTarget", "Soldiers", "army", None, None, None, None],
    [None, "Not reported", None, None, None, None, None],
]


def write_chm_sheet(path: Path, rows: list[list[object]] | None = None, empty_columns: int = 0) -> Path:
    """A crosswalk sheet laid out as CHM's: a title, a blank row, then the header row; `empty_columns` empty columns
    before every row, as CHM's sheet has one."""
    header = ["Original type attributes", "Original values", "Ontology node", *LEVEL_COLUMNS]
    body = [["Made-up overview"], [None], header, *(CHM_ROWS if rows is None else rows)]
    save_book(path, {"Event(2)": [[None] * empty_columns + row for row in body]})
    return path


def concepts_file() -> dict[str, Any]:
    return {
        "id_column": ID_COLUMN,
        "lists": {
            "weapon_type": {
                "root": {"stable_id": "E-2", "label": "humanIncident"},
                "exclude": [
                    {"stable_id": "E-6", "label": "victimOperated"},
                    {"stable_id": "E-7", "label": "remoteOperated"},
                ],
                "expected_count": 5,
            },
            "activation": {
                "nodes": [
                    {"stable_id": "E-6", "label": "victimOperated"},
                    {"stable_id": "E-7", "label": "remoteOperated"},
                ],
                "expected_count": 2,
            },
            "actor": {
                "root": {"stable_id": "A-1", "label": "actor"},
                "used_by": ["target", "perpetrator"],
                "expected_count": 5,
            },
        },
        "activation_scope": {"at_or_below": {"stable_id": "E-5", "label": "ied"}},
        "event_class": {
            "victim_activated_when_any": {
                "legacy_ordnance_is": "yes",
                "activation_is_with_weapon_type_at_or_below": {
                    "activation": {"stable_id": "E-6", "label": "victimOperated"},
                    "weapon_type_at_or_below": {"stable_id": "E-5", "label": "ied"},
                },
                "weapon_type_at_or_below": {"stable_id": "E-8", "label": "mineIncident"},
            }
        },
        "chm_crosswalk": {
            "file": "Overview.xlsx",
            "sheet": "Event(2)",
            "header_starts_with": "Original type attributes",
            "values_column": "Original values",
            "level_columns": LEVEL_COLUMNS,
            "marked_prefix": "TO BE DISCUSSED",
            "fields": {"explosiveWeapon1": "path", "perpetratorGroup": "label", "intendedTarget": "label"},
        },
    }


# The pilot's air-strike report: the uxo block and the air strikes, named only in the run's inputs.
REPORTS = {
    "uxo_block": {"stable_id": "E-3", "label": "blastIncident"},
    "air_strike": {"stable_id": "E-4", "label": "airStrike"},
}


def owner_crosswalk() -> dict[str, Any]:
    return {
        "fields": {
            "perpetratorGroup": {
                "entries": [
                    {"value": "unknown", "target": "no_reference", "origin": "owner"},
                    {"value": "Group X", "target": {"stable_id": "A-5", "label": "groupX"}, "origin": "owner"},
                ]
            },
            "intendedTarget": {"entries": [{"value": "Not reported", "target": "no_reference", "origin": "owner"}]},
            "activationMethod": {
                "entries": [
                    {"value": "Victim-activated", "target": {"stable_id": "E-6", "label": "victimOperated"}},
                    {"value": "Unclear", "target": "no_reference"},
                ]
            },
            "unexploded": {"entries": [{"match": "filled", "target": "yes"}, {"match": "null", "target": "no"}]},
            "admin1": {
                "entries": [
                    {"value": "North", "target": "P-N"},
                    {"value": "South", "target": "P-S"},
                    {"value": "Somewhere", "target": "no_reference"},
                ]
            },
        },
        "target_fallbacks": {"entries": [{"chm_target": "localGang", "target": "no_reference", "origin": "owner"}]},
    }


def square(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def polygon(*rings: list[list[float]]) -> dict[str, Any]:
    return {"type": "Polygon", "coordinates": list(rings)}


def _feature(properties: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    return {"type": "Feature", "properties": properties, "geometry": geometry}


PROVINCES = [
    ("P-N", "Northland", polygon(square(0, 0, 10, 10))),
    ("P-S", "Al Southland", polygon(square(10, 0, 20, 10))),
]
# D-5 has one part in each province: its line at 25 % crosses the northern part, at 50 and 75 % the southern one.
DISTRICTS = [
    ("D-1", "Old Town", polygon(square(1, 1, 4, 4))),
    ("D-2", "Riverside", polygon(square(5, 5, 9, 9))),
    ("D-3", "Harbour", polygon(square(12, 1, 18, 4))),
    ("D-4", "Old Town", polygon(square(14, 6, 16, 9))),
    ("D-5", "Borderland", {"type": "MultiPolygon", "coordinates": [[square(6, 1, 9, 2)], [square(11, 2, 14, 3.5)]]}),
]
ALIASES = {"P-N": ["North Land"], "P-S": ["Southland Gov"]}
# The owner's district table: authoritative; D-5, which the shapes leave without a province, is put in P-S.
DISTRICT_TABLE = {
    "districts": {
        "D-1": {"name": "Old Town", "province": "P-N", "aliases": []},
        "D-2": {"name": "Riverside", "province": "P-N", "aliases": ["River Side Town", "Rivers"]},
        "D-3": {"name": "Harbour", "province": "P-S", "aliases": ["Harbor"]},
        "D-4": {"name": "Old Town", "province": "P-S", "aliases": []},
        "D-5": {"name": "Borderland", "province": "P-S", "aliases": []},
    }
}


def write_boundaries(directory: Path) -> tuple[Path, Path]:
    """ADM1 and ADM2 files: two province squares side by side, districts inside them and one across the border."""
    provinces = [_feature({"shapeISO": i, "shapeName": n}, g) for i, n, g in PROVINCES]
    districts = [_feature({"shapeID": i, "shapeName": n}, g) for i, n, g in DISTRICTS]
    adm1 = {"type": "FeatureCollection", "features": provinces}
    adm2 = {"type": "FeatureCollection", "features": districts}
    adm1_path, adm2_path = directory / "adm1.geojson", directory / "adm2.geojson"
    adm1_path.write_text(json.dumps(adm1), encoding="utf-8")
    adm2_path.write_text(json.dumps(adm2), encoding="utf-8")
    return adm1_path, adm2_path


def record(
    event_id: object,
    description: str = "A made-up event.",
    point: tuple[float, float] = (2.5, 2.5),
    **reference: object,
) -> dict[str, Any]:
    """A record whose point lies in D-1 and P-N unless `point` says otherwise."""
    properties = {"event_id": event_id, "eventDescription": description, **reference}
    return {"type": "Feature", "properties": properties, "geometry": {"type": "Point", "coordinates": list(point)}}


def write_corpus(path: Path, features: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return path


def extraction_rules(**changes: Any) -> dict[str, Any]:
    """The repository's rules file, with the made-up gazetteer's aliases and `changes`."""
    rules = copy.deepcopy(load_extraction_rules())
    rules["province_aliases"] = {rules["country"]: ALIASES}
    for key, value in changes.items():
        rules[key] = value
    return rules


def tree_nodes(directory: Path) -> dict[str, Node]:
    """The made-up tree's nodes with both IDs."""
    stable_ids, _ = read_stable_ids(read_workbook(directory / "Tree.xlsx"), ONTOLOGY_RULES, ID_COLUMN)
    return nodes_of(load_ontology(directory, ONTOLOGY_RULES, []), stable_ids)


NOTHING = {"value": None, "evidence": None, "confidence": "low"}
UNRESOLVED = {"value": "unresolved", "evidence": None, "confidence": "low"}


def model_reply(**changes: Any) -> dict[str, Any]:
    """A reply as the model would give it: every field unresolved, unclear or null unless `changes` set it."""
    reply: dict[str, Any] = {
        "weapon_type": UNRESOLVED,
        "activation": UNRESOLVED,
        "legacy_ordnance": {"value": "unclear", "evidence": None, "confidence": "low"},
        "target": UNRESOLVED,
        "perpetrator": UNRESOLVED,
        **{
            name: NOTHING
            for name in (
                "civilians_killed",
                "civilians_injured",
                "armed_killed",
                "armed_injured",
                "killed_total",
                "injured_total",
                "place_as_written",
                "province_as_written",
            )
        },
    }
    reply.update(changes)
    return reply


def answer(value: Any, evidence: str | None, confidence: str = "high") -> dict[str, Any]:
    return {"value": value, "evidence": evidence, "confidence": confidence}


def write_inputs(directory: Path, features: list[dict[str, Any]]) -> dict[str, Path]:
    """Every input a run reads, made up, in `directory`: the tree with CHM's sheet, the concepts file with the
    report's nodes, the owner's crosswalk, both boundary files, the district table and the corpus; and an empty output
    directory."""
    tree = write_tree(directory / "tree")
    write_chm_sheet(tree / "Overview.xlsx")
    concepts = {**concepts_file(), "reports": REPORTS}
    (directory / "concepts.json").write_text(json.dumps(concepts), encoding="utf-8")
    (directory / "crosswalk.json").write_text(json.dumps(owner_crosswalk()), encoding="utf-8")
    adm1, adm2 = write_boundaries(directory)
    (directory / "districts.json").write_text(json.dumps(DISTRICT_TABLE), encoding="utf-8")
    (directory / "runs").mkdir()
    return {
        "ontology_dir": tree,
        "concepts_file": directory / "concepts.json",
        "crosswalk_file": directory / "crosswalk.json",
        "corpus_file": write_corpus(directory / "corpus.geojson", features),
        "adm1_file": adm1,
        "adm2_file": adm2,
        "districts_file": directory / "districts.json",
        "output_dir": directory / "runs",
    }
