# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The crosswalk (P5b, group 2): a made-up sheet laid out as CHM's, the owner's file, gaps, fallbacks, refusals,
coverage and the compound values. Made-up values only."""

from collections import Counter
from pathlib import Path

import pytest
from extraction_fixture import (
    CHM_ROWS,
    ID_COLUMN,
    ONTOLOGY_RULES,
    concepts_file,
    extraction_rules,
    owner_crosswalk,
    save_book,
    write_chm_sheet,
    write_tree,
)

from landrelease_llm.extraction import crosswalk as xw
from landrelease_llm.extraction.concepts import Node, by_stable_id, concept_lists, nodes_of, read_stable_ids
from landrelease_llm.extraction.corpus import Record
from landrelease_llm.ontology.importer import load_ontology
from landrelease_llm.ontology.workbook import read_workbook

LAYOUT = concepts_file()["chm_crosswalk"]


@pytest.fixture
def nodes(tmp_path: Path) -> dict[str, Node]:
    directory = write_tree(tmp_path / "tree")
    stable_ids, _ = read_stable_ids(read_workbook(directory / "Tree.xlsx"), ONTOLOGY_RULES, ID_COLUMN)
    return nodes_of(load_ontology(directory, ONTOLOGY_RULES, []), stable_ids)


def _scopes(nodes: dict[str, Node]) -> dict[str, tuple[Node, ...]]:
    lists = concept_lists(concepts_file(), nodes)
    reference = extraction_rules()["reference"]
    return {aoav: lists[name].nodes for name, aoav in reference.items() if name in lists}


def _chm(nodes: dict[str, Node], tmp_path: Path, rows: list | None = None, owner: dict | None = None) -> tuple:
    sheet = xw.read_chm_sheet(write_chm_sheet(tmp_path / "Overview.xlsx", rows), LAYOUT)
    return xw.chm_entries(sheet, LAYOUT, nodes, _scopes(nodes), owner or owner_crosswalk())


def _by_value(entries: list[xw.Entry]) -> dict[str, xw.Entry]:
    return {entry.key: entry for entry in entries}


# CHM's sheet


def test_the_sheet_is_read_from_the_header_row_with_attributes_holding_downwards(tmp_path: Path) -> None:
    sheet = xw.read_chm_sheet(write_chm_sheet(tmp_path / "Overview.xlsx"), LAYOUT)
    assert len(sheet.rows) == len(CHM_ROWS)
    first_two = [(r.attribute, r.value) for r in sheet.rows[:2]]
    assert first_two == [("explosiveWeapon1", "Air strike"), ("explosiveWeapon1", "IED")]
    assert sheet.rows[5].attribute == "perpetratorGroup"
    assert sheet.rows[6].labels == ("army", "gang")
    assert sheet.rows[0].path == ("incident", "humanIncident", "blastIncident", "airStrike")
    assert [r.marked for r in sheet.rows].count(True) == 1
    assert len(sheet.sha256) == 64


@pytest.mark.parametrize("empty_columns", [1, 2])
def test_empty_leading_columns_shift_the_layout_and_change_nothing(tmp_path: Path, empty_columns: int) -> None:
    plain = xw.read_chm_sheet(write_chm_sheet(tmp_path / "plain.xlsx"), LAYOUT)
    shifted = xw.read_chm_sheet(write_chm_sheet(tmp_path / "shifted.xlsx", empty_columns=empty_columns), LAYOUT)
    assert shifted.rows == plain.rows
    assert shifted.rows[5].attribute == "perpetratorGroup"
    assert shifted.rows[6].labels == ("army", "gang")


def test_the_header_marker_counts_only_as_a_rows_first_filled_cell(tmp_path: Path) -> None:
    rows = [["note", "Original type attributes"], ["explosiveWeapon1", "IED", None, "incident", "humanIncident", "ied"]]
    path = tmp_path / "Overview.xlsx"
    save_book(path, {"Event(2)": rows})
    with pytest.raises(ValueError, match="no row starts with 'Original type attributes'"):
        xw.read_chm_sheet(path, LAYOUT)


def test_a_sheet_without_the_header_marker_or_a_column_is_refused(tmp_path: Path) -> None:
    path = write_chm_sheet(tmp_path / "Overview.xlsx")
    with pytest.raises(ValueError, match="no row starts with 'Original attributes'"):
        xw.read_chm_sheet(path, {**LAYOUT, "header_starts_with": "Original attributes"})
    with pytest.raises(ValueError, match="no column 'Ontology level 9'"):
        xw.read_chm_sheet(path, {**LAYOUT, "level_columns": ["Ontology level 9"]})
    with pytest.raises(ValueError, match="has no sheet 'Event'"):
        xw.read_chm_sheet(path, {**LAYOUT, "sheet": "Event"})


def test_paths_and_labels_resolve_to_interim_ids(nodes: dict[str, Node], tmp_path: Path) -> None:
    entries, _, problems = _chm(nodes, tmp_path)
    found = _by_value(entries)
    assert problems == []
    assert found["Air strike"].targets == ("t-event:airStrike",)
    assert found["IED"].targets == ("t-event:ied",)
    assert found["Northern army"].targets == ("t-actor:armyNorth",)
    assert found["Army or gang"].targets == ("t-actor:army", "t-actor:gang")
    assert found["Soldiers"].targets == ("t-actor:army",)
    assert {entry.origin for entry in entries} == {"chm"}


def test_marked_rows_and_empty_targets_are_gaps_not_entries(nodes: dict[str, Node], tmp_path: Path) -> None:
    found = _by_value(_chm(nodes, tmp_path)[0])
    assert {"IED, Mine", "Unknown weapon", "unknown", "Not reported"} & found.keys() == set()


def test_a_no_reference_fallback_drops_its_target_and_an_entry_left_with_none_is_no_reference(
    nodes: dict[str, Node], tmp_path: Path
) -> None:
    entries, applied, problems = _chm(nodes, tmp_path)
    found = _by_value(entries)
    assert problems == []
    assert found["Army or local gang"].targets == ("t-actor:army",)
    assert found["Local gang"].no_reference and found["Local gang"].targets == ()
    assert applied == [
        "perpetratorGroup 'Army or local gang': 'localGang' -> no_reference",
        "perpetratorGroup 'Local gang': 'localGang' -> no_reference",
    ]


def test_a_node_fallback_replaces_the_target(nodes: dict[str, Node], tmp_path: Path) -> None:
    owner = owner_crosswalk()
    gang = {"stable_id": "A-4", "label": "gang"}
    owner["target_fallbacks"]["entries"] = [{"chm_target": "localGang", "target": gang}]
    found = _by_value(_chm(nodes, tmp_path, owner=owner)[0])
    assert found["Local gang"].targets == ("t-actor:gang",)


def test_a_target_that_resolves_to_nothing_without_a_fallback_is_a_problem(
    nodes: dict[str, Node], tmp_path: Path
) -> None:
    owner = owner_crosswalk()
    owner["target_fallbacks"]["entries"] = []
    entries, _, problems = _chm(nodes, tmp_path, owner=owner)
    assert [(p.kind, p.subject) for p in problems] == [
        ("unresolved", "perpetratorGroup 'Army or local gang'"),
        ("unresolved", "perpetratorGroup 'Local gang'"),
    ]
    assert {"Army or local gang", "Local gang"} & _by_value(entries).keys() == set()


def test_a_path_that_matches_no_node_is_a_problem(nodes: dict[str, Node], tmp_path: Path) -> None:
    rows = [["explosiveWeapon1", "Rocket", None, "incident", "humanIncident", "rocketIncident", None]]
    _, _, problems = _chm(nodes, tmp_path, rows=rows)
    assert [str(p) for p in problems] == [
        "unresolved: explosiveWeapon1 'Rocket': target 'incident / humanIncident / rocketIncident' matches 0 nodes"
    ]


# The owner's file and the merge


def test_owner_entries_resolve_stable_ids_literals_and_matches(nodes: dict[str, Node]) -> None:
    entries, problems = xw.owner_entries(owner_crosswalk(), nodes, ("admin1", {"P-N", "P-S"}))
    found = {(e.field, e.key): e for e in entries}
    assert problems == []
    assert found[("perpetratorGroup", "Group X")].targets == ("t-actor:groupX",)
    assert found[("activationMethod", "Unclear")].no_reference
    assert found[("unexploded", xw.MATCH_FILLED)].literal == "yes"
    assert found[("unexploded", xw.MATCH_NULL)].literal == "no"
    assert found[("admin1", "North")].literal == "P-N"
    assert {e.origin for e in entries} == {"owner"}


def test_an_owner_target_missing_or_relabelled_is_a_problem(nodes: dict[str, Node]) -> None:
    owner = owner_crosswalk()
    owner["fields"]["perpetratorGroup"]["entries"] = [
        {"value": "A", "target": {"stable_id": "A-99", "label": "nobody"}},
        {"value": "B", "target": {"stable_id": "A-5", "label": "groupY"}},
    ]
    _, problems = xw.owner_entries(owner, nodes, None)
    assert [(p.kind, p.subject) for p in problems] == [("stable_id_missing", "A-99"), ("label_changed", "A-5")]


def test_an_owner_province_that_is_no_adm1_id_is_a_problem(nodes: dict[str, Node]) -> None:
    _, problems = xw.owner_entries(owner_crosswalk(), nodes, ("admin1", {"P-N"}))
    assert [(p.kind, p.subject) for p in problems] == [("province_unknown", "admin1 'South'")]


def test_an_owner_entry_for_a_chm_gap_is_no_conflict(nodes: dict[str, Node], tmp_path: Path) -> None:
    chm, _, _ = _chm(nodes, tmp_path)
    owner, _ = xw.owner_entries(owner_crosswalk(), nodes, None)
    merged, problems = xw.merge(chm, owner)
    assert problems == []
    assert merged.lookup("perpetratorGroup", "unknown").origin == "owner"
    assert merged.lookup("intendedTarget", "Not reported").no_reference


def test_a_value_in_both_files_is_a_problem(nodes: dict[str, Node], tmp_path: Path) -> None:
    owner_file = owner_crosswalk()
    owner_file["fields"]["perpetratorGroup"]["entries"].append({"value": "Northern  army", "target": "no_reference"})
    chm, _, _ = _chm(nodes, tmp_path)
    owner, _ = xw.owner_entries(owner_file, nodes, None)
    _, problems = xw.merge(chm, owner)
    assert [(p.kind, p.subject) for p in problems] == [("in_both_files", "perpetratorGroup 'Northern army'")]


def test_a_value_repeated_with_other_targets_is_a_problem_and_with_the_same_is_not(
    nodes: dict[str, Node], tmp_path: Path
) -> None:
    same = [["intendedTarget", "Soldiers", "army", None, None, None, None], [None, "Soldiers", "army"]]
    other = [["intendedTarget", "Soldiers", "army", None, None, None, None], [None, "Soldiers", "gang"]]
    assert xw.merge(_chm(nodes, tmp_path, rows=same)[0], [])[1] == []
    problems = xw.merge(_chm(nodes, tmp_path, rows=other)[0], [])[1]
    assert [(p.kind, p.subject) for p in problems] == [("repeated", "intendedTarget 'Soldiers'")]


def test_lookup_collapses_white_space_and_keeps_case(nodes: dict[str, Node], tmp_path: Path) -> None:
    merged, _ = xw.merge(_chm(nodes, tmp_path)[0], xw.owner_entries(owner_crosswalk(), nodes, None)[0])
    assert merged.lookup("perpetratorGroup", " Northern\tarmy ").targets == ("t-actor:armyNorth",)
    assert merged.lookup("perpetratorGroup", "northern army") is None
    assert merged.lookup("perpetratorGroup", "Unknown") is None  # only "unknown" is covered


# Coverage and the compound values


def _record(event_id: str, **reference: object) -> Record:
    return Record(event_id, "", reference, None)


def test_every_value_neither_file_covers_is_listed_with_its_count(nodes: dict[str, Node], tmp_path: Path) -> None:
    merged, _ = xw.merge(_chm(nodes, tmp_path)[0], xw.owner_entries(owner_crosswalk(), nodes, None)[0])
    records = [
        _record("1", explosiveWeapon1="IED", perpetratorGroup="Unknown", intendedTarget="Soldiers", admin1="North"),
        _record("2", explosiveWeapon1="IED, Mine", perpetratorGroup="Unknown", activationMethod="Timer"),
        _record("3", explosiveWeapon1=None, unexploded=None, admin1="North"),
    ]
    found = xw.uncovered(merged, records, extraction_rules())
    assert found == {
        "explosiveWeapon1": Counter({"null": 1}),
        "activationMethod": Counter({"null": 2, "Timer": 1}),
        "perpetratorGroup": Counter({"Unknown": 2, "null": 1}),
        "intendedTarget": Counter({"null": 2}),
        "admin1": Counter({"null": 1}),
    }
    problems = [str(problem) for problem in xw.uncovered_problems(found)]
    assert "uncovered: perpetratorGroup 'Unknown': 2 record(s); in neither file" in problems


def test_compound_values_are_those_with_a_comma_compared_with_chms_marked_rows(tmp_path: Path) -> None:
    sheet = xw.read_chm_sheet(write_chm_sheet(tmp_path / "Overview.xlsx"), LAYOUT)
    records = [
        _record("1", explosiveWeapon1="IED, Mine"),
        _record("2", explosiveWeapon1="IED,  Mine"),
        _record("3", explosiveWeapon1="Air strike, IED"),
        _record("4", explosiveWeapon1="IED"),
        _record("5", perpetratorGroup="Army, gang"),  # another field: no compound
    ]
    comparison = xw.compare_compound(records, sheet, extraction_rules())
    assert comparison == xw.CompoundComparison(2, 3, ("Air strike, IED",), ())


# Extensions and equivalences (owner, 2026-10-14)


def _extension(value: str, *targets: object) -> dict:
    return {"value": value, "extends": True, "targets": list(targets), "origin": "owner"}


GANG, GROUP_X = {"stable_id": "A-4", "label": "gang"}, {"stable_id": "A-5", "label": "groupX"}


def test_an_extension_adds_targets_to_chms_entry_and_is_no_conflict(nodes: dict[str, Node], tmp_path: Path) -> None:
    owner_file = owner_crosswalk()
    owner_file["fields"]["intendedTarget"]["entries"].append(_extension("Soldiers", GANG, GROUP_X))
    chm, _, _ = _chm(nodes, tmp_path)
    owner, owner_problems = xw.owner_entries(owner_file, nodes, None)
    merged, problems = xw.merge(chm, owner)
    assert owner_problems == problems == []
    entry, ids = merged.lookup("intendedTarget", "Soldiers"), by_stable_id(nodes)
    assert (entry.origin, entry.targets) == ("chm", (ids["A-2"].interim_id,))
    assert entry.extended == (ids["A-4"].interim_id, ids["A-5"].interim_id)
    assert entry.all_targets == (ids["A-2"].interim_id, ids["A-4"].interim_id, ids["A-5"].interim_id)
    assert merged.chm_only().lookup("intendedTarget", "Soldiers").all_targets == (ids["A-2"].interim_id,)


def test_an_extension_without_a_chm_entry_or_whose_target_is_no_node_is_a_problem(
    nodes: dict[str, Node], tmp_path: Path
) -> None:
    owner_file = owner_crosswalk()
    owner_file["fields"]["intendedTarget"]["entries"] += [
        _extension("Nobody", GANG),  # CHM's sheet has no such value
        _extension("Soldiers", "no_reference"),
        _extension("Soldiers ", {"stable_id": "A-4", "label": "localGang"}),
    ]
    owner_file["fields"]["perpetratorGroup"]["entries"].append(_extension("unknown", GANG))  # the owner's own entry
    chm, _, _ = _chm(nodes, tmp_path)
    owner, owner_problems = xw.owner_entries(owner_file, nodes, None)
    _, problems = xw.merge(chm, owner)
    assert [(p.kind, p.subject) for p in owner_problems] == [
        ("extension_not_node", "intendedTarget 'Soldiers'"),
        ("label_changed", "A-4"),
    ]
    assert [(p.kind, p.subject) for p in problems] == [
        ("extends_nothing", "perpetratorGroup 'unknown'"),
        ("extends_nothing", "intendedTarget 'Nobody'"),
    ]


def test_an_extension_given_twice_for_one_value_is_a_problem(nodes: dict[str, Node], tmp_path: Path) -> None:
    owner_file = owner_crosswalk()
    owner_file["fields"]["intendedTarget"]["entries"] += [_extension("Soldiers", GANG), _extension("Soldiers", GANG)]
    owner, _ = xw.owner_entries(owner_file, nodes, None)
    _, problems = xw.merge(_chm(nodes, tmp_path)[0], owner)
    assert [(p.kind, p.subject) for p in problems] == [("repeated", "intendedTarget 'Soldiers'")]


def _actors(nodes: dict[str, Node]) -> tuple[Node, ...]:
    return concept_lists(concepts_file(), nodes)["target"].nodes


def test_equivalent_nodes_map_to_their_groups_first(nodes: dict[str, Node]) -> None:
    groups, problems = xw.equivalence_groups({"equivalent": {"groups": [[GROUP_X, GANG]]}}, nodes, _actors(nodes))
    ids = by_stable_id(nodes)
    assert (problems, groups) == ([], ((ids["A-5"].interim_id, ids["A-4"].interim_id),))
    crosswalk = xw.Crosswalk(groups=groups)
    assert crosswalk.canonical(ids["A-4"].interim_id) == ids["A-5"].interim_id
    assert crosswalk.canonical(ids["A-2"].interim_id) == ids["A-2"].interim_id
    assert crosswalk.chm_only().canonical(ids["A-4"].interim_id) == ids["A-4"].interim_id
    assert xw.equivalence_groups(owner_crosswalk(), nodes, _actors(nodes)) == ((), [])


def test_an_equivalence_outside_the_actor_list_in_two_groups_or_across_parents_is_a_problem(
    nodes: dict[str, Node],
) -> None:
    groups = [
        [GANG, GROUP_X],
        [GANG, {"stable_id": "A-2", "label": "army"}],  # A-4 again
        [{"stable_id": "A-3", "label": "armyNorth"}, {"stable_id": "A-1", "label": "actor"}],  # parents differ
        [{"stable_id": "E-5", "label": "ied"}, {"stable_id": "E-8", "label": "mineIncident"}],  # not actors
        [{"stable_id": "A-9", "label": "nobody"}, "no_reference"],
    ]
    found, problems = xw.equivalence_groups({"equivalent": {"groups": groups}}, nodes, _actors(nodes))
    assert found == ()
    assert [(p.kind, p.subject) for p in problems] == [
        ("equivalent_repeated", "A-4"),
        ("equivalent_parents_differ", "A-3, A-1"),
        ("equivalent_not_in_list", "E-5"),
        ("equivalent_not_in_list", "E-8"),
        ("stable_id_missing", "A-9"),
        ("equivalent_not_node", "group 5"),
    ]
