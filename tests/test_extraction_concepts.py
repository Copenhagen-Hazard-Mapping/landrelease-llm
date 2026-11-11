# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Both IDs per node, the named nodes, the concept lists, the tree comparison and the reply schema (P5b, group 2).
A made-up tree only."""

import json
from pathlib import Path

import pytest
from extraction_fixture import ACTORS, EVENTS, ID_COLUMN, ONTOLOGY_RULES, concepts_file, write_tree
from pydantic import ValidationError

from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.extraction.concepts import (
    Node,
    concept_lists,
    named_node_problems,
    nodes_of,
    read_stable_ids,
    tree_diff,
)
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.extraction.schema import reply_model, schema_sha256
from landrelease_llm.ontology.importer import load_ontology
from landrelease_llm.ontology.parse import OntologyRowError
from landrelease_llm.ontology.workbook import read_workbook


def _nodes(directory: Path) -> dict[str, Node]:
    ontology = load_ontology(directory, ONTOLOGY_RULES, [])
    stable_ids, problems = read_stable_ids(read_workbook(directory / "Tree.xlsx"), ONTOLOGY_RULES, ID_COLUMN)
    assert problems == []
    return nodes_of(ontology, stable_ids)


@pytest.fixture
def nodes(tmp_path: Path) -> dict[str, Node]:
    return _nodes(write_tree(tmp_path / "tree"))


def test_each_node_carries_the_interim_id_and_the_stable_id_from_the_id_column(nodes: dict[str, Node]) -> None:
    ied = nodes["t-event:ied"]
    assert (ied.interim_id, ied.stable_id, ied.label, ied.scheme) == ("t-event:ied", "E-5", "ied", "t-event")
    assert ied.path == ("incident", "humanIncident", "ied")
    assert ied.parent_interim_id == "t-event:humanIncident"
    assert ied.description == "A made-up ied."
    assert nodes["t-mine:mine|ap|mine m 1"].stable_id is None  # the DeviceList tree has no stable IDs


def test_a_stable_id_used_twice_is_a_problem(tmp_path: Path) -> None:
    events = [*EVENTS[:-1], (2, "naturalIncident", "E-1")]
    directory = write_tree(tmp_path / "tree", events=events)
    _, problems = read_stable_ids(read_workbook(directory / "Tree.xlsx"), ONTOLOGY_RULES, ID_COLUMN)
    assert [(p.kind, p.subject) for p in problems] == [("stable_id_repeated", "E-1")]


def test_a_label_repeated_within_a_tree_sheet_stops_the_reader(tmp_path: Path) -> None:
    # Stable IDs are joined to nodes by label; the join is exact only because the reader refuses a repeated one.
    directory = write_tree(tmp_path / "tree", events=[*EVENTS[:5], (4, "airStrike", "E-10"), *EVENTS[5:]])
    with pytest.raises(OntologyRowError, match="two nodes would share the interim ID 't-event:airStrike'"):
        load_ontology(directory, ONTOLOGY_RULES, [])


def test_one_label_in_two_tree_sheets_gives_two_nodes_each_with_its_stable_id(tmp_path: Path) -> None:
    nodes = _nodes(write_tree(tmp_path / "tree", actors=[*ACTORS, (2, "ied", "A-9")]))
    assert (nodes["t-event:ied"].stable_id, nodes["t-actor:ied"].stable_id) == ("E-5", "A-9")


def test_the_lists_are_roots_minus_excluded_subtrees_or_explicit_nodes(nodes: dict[str, Node]) -> None:
    lists = concept_lists(concepts_file(), nodes)
    assert lists["weapon_type"].stable_ids == ("E-2", "E-3", "E-4", "E-5", "E-8")  # inner nodes included
    assert lists["activation"].stable_ids == ("E-6", "E-7")
    assert lists["target"].stable_ids == lists["perpetrator"].stable_ids == ("A-1", "A-2", "A-3", "A-4", "A-5")
    assert lists["target"] is lists["perpetrator"] or lists["target"] == lists["perpetrator"]


def test_a_named_stable_id_missing_from_the_tree_stops_the_run(tmp_path: Path) -> None:
    nodes = _nodes(write_tree(tmp_path / "tree", events=[e for e in EVENTS if e[2] != "E-7"]))
    assert [(p.kind, p.subject) for p in named_node_problems(concepts_file(), nodes)] == [
        ("stable_id_missing", "E-7"),
        ("stable_id_missing", "E-7"),
    ]
    with pytest.raises(RunRefused, match="stable_id_missing: E-7"):
        concept_lists(concepts_file(), nodes)


def test_a_changed_label_is_reported_and_stops_the_run(tmp_path: Path) -> None:
    events = [(lvl, "improvisedDevice" if sid == "E-5" else label, sid) for lvl, label, sid in EVENTS]
    nodes = _nodes(write_tree(tmp_path / "tree", events=events))
    problems = named_node_problems(concepts_file(), nodes)
    assert {(p.kind, p.subject, p.detail) for p in problems} == {
        ("label_changed", "E-5", "'ied' is now 'improvisedDevice'")
    }
    with pytest.raises(RunRefused, match="label_changed: E-5"):
        concept_lists(concepts_file(), nodes)


def test_the_crosswalk_layout_is_not_read_as_named_nodes(nodes: dict[str, Node]) -> None:
    concepts = concepts_file()
    concepts["chm_crosswalk"]["note"] = {"stable_id": "NOT-A-NODE", "label": "x"}
    assert named_node_problems(concepts, nodes) == []


def test_a_list_node_without_a_stable_id_stops_the_run(tmp_path: Path) -> None:
    events = [(lvl, label, None if sid == "E-4" else sid) for lvl, label, sid in EVENTS]
    nodes = _nodes(write_tree(tmp_path / "tree", events=events))
    with pytest.raises(RunRefused, match="stable_id_absent: t-event:airStrike: in list 'weapon_type'"):
        concept_lists(concepts_file(), nodes)


def test_tree_diff_lists_added_removed_relabelled_and_moved_by_stable_id(tmp_path: Path) -> None:
    old = _nodes(write_tree(tmp_path / "old"))
    events = [
        (1, "incident", "E-1"),
        (2, "humanIncident", "E-2"),
        (3, "blastIncident", "E-3"),
        (3, "ied", "E-5"),
        (4, "victimOperated", "E-6"),
        (4, "airStrike", "E-4"),  # moved under ied
        (4, "remoteDevice", "E-7"),  # relabelled
        (3, "mineIncident", "E-8"),
        (2, "fireIncident", "E-10"),  # added; E-9 removed
    ]
    new = _nodes(write_tree(tmp_path / "new", events=events, actors=ACTORS))
    diff = tree_diff(old, new)
    assert diff.added == ("E-10",)
    assert diff.removed == ("E-9",)
    assert diff.relabelled == (("E-7", "remoteOperated", "remoteDevice"),)
    assert diff.moved == (("E-4", "E-3", "E-5"),)


def test_tree_diff_refuses_a_tree_without_stable_ids(tmp_path: Path) -> None:
    old = _nodes(write_tree(tmp_path / "old"))
    bare_events = [(lvl, label, None) for lvl, label, _ in EVENTS]
    bare_actors = [(lvl, label, None) for lvl, label, _ in ACTORS]
    bare = _nodes(write_tree(tmp_path / "bare", events=bare_events, actors=bare_actors))
    with pytest.raises(RunRefused, match="no_stable_ids: second tree"):
        tree_diff(old, bare)


# The reply schema


def _reply(**changes: object) -> dict:
    answer = {"value": None, "evidence": None, "confidence": "low"}
    reply = {
        "weapon_type": {"value": "E-5", "evidence": "a roadside bomb", "confidence": "high"},
        "activation": {"value": "unresolved", "evidence": None, "confidence": "low"},
        "legacy_ordnance": {"value": "no", "evidence": "detonated", "confidence": "medium"},
        "target": {"value": "A-2", "evidence": "soldiers", "confidence": "high"},
        "perpetrator": {"value": "unresolved", "evidence": None, "confidence": "low"},
        "civilians_killed": {"value": 2, "evidence": "two civilians", "confidence": "high"},
        "civilians_injured": answer,
        "armed_killed": answer,
        "armed_injured": answer,
        "killed_total": answer,
        "injured_total": answer,
        "place_as_written": {"value": "Old Town", "evidence": "in Old Town", "confidence": "high"},
        "province_as_written": answer,
    }
    reply.update(changes)
    return reply


def test_the_schema_offers_each_concept_field_its_lists_stable_ids_and_unresolved(nodes: dict[str, Node]) -> None:
    schema = reply_model(concept_lists(concepts_file(), nodes)).model_json_schema()
    definitions = schema["$defs"]
    enums = {name: definitions[name]["properties"]["value"]["enum"] for name in ("WeaponType", "Activation", "Target")}
    assert enums == {
        "WeaponType": ["E-2", "E-3", "E-4", "E-5", "E-8", "unresolved"],
        "Activation": ["E-6", "E-7", "unresolved"],
        "Target": ["A-1", "A-2", "A-3", "A-4", "A-5", "unresolved"],
    }
    assert definitions["LegacyOrdnance"]["properties"]["value"]["enum"] == ["yes", "no", "unclear"]
    assert sorted(schema["required"]) == sorted(_reply())


def test_a_full_reply_validates(nodes: dict[str, Node]) -> None:
    model = reply_model(concept_lists(concepts_file(), nodes))
    reply = model.model_validate_json(json.dumps(_reply()))
    assert reply.weapon_type.value == "E-5"
    assert reply.civilians_injured.value is None


@pytest.mark.parametrize(
    "changes",
    [
        {"weapon_type": {"value": "E-6", "evidence": None, "confidence": "low"}},  # an activation node
        {"activation": {"value": "victimOperated", "evidence": None, "confidence": "low"}},  # a label, not an ID
        {"civilians_killed": {"value": -1, "evidence": "x", "confidence": "low"}},
        {"civilians_killed": {"value": 2.5, "evidence": "x", "confidence": "low"}},
        {"legacy_ordnance": {"value": "maybe", "evidence": None, "confidence": "low"}},
        {"target": {"value": "A-2", "evidence": "x", "confidence": "certain"}},
        {"target": {"value": "A-2", "confidence": "high"}},  # no evidence key
        {"extra_field": {"value": None, "evidence": None, "confidence": "low"}},
    ],
)
def test_a_reply_outside_the_schema_is_refused(nodes: dict[str, Node], changes: dict) -> None:
    model = reply_model(concept_lists(concepts_file(), nodes))
    with pytest.raises(ValidationError):
        model.model_validate_json(json.dumps(_reply(**changes)))


def test_a_reply_missing_a_field_is_refused(nodes: dict[str, Node]) -> None:
    reply = _reply()
    del reply["province_as_written"]
    with pytest.raises(ValidationError):
        reply_model(concept_lists(concepts_file(), nodes)).model_validate_json(json.dumps(reply))


def test_the_schema_hash_is_stable_and_changes_with_the_lists(nodes: dict[str, Node], tmp_path: Path) -> None:
    first = schema_sha256(reply_model(concept_lists(concepts_file(), nodes)))
    assert first == schema_sha256(reply_model(concept_lists(concepts_file(), nodes)))
    events = [*EVENTS[:8], (3, "rocketIncident", "E-11"), *EVENTS[8:]]  # under humanIncident
    other = _nodes(write_tree(tmp_path / "other", events=events))
    assert schema_sha256(reply_model(concept_lists(concepts_file(), other))) != first


def test_the_repositorys_rules_file_names_no_ontology_node() -> None:
    rules = load_extraction_rules()
    assert "stable_id" not in json.dumps(rules)
    assert {"lists", "activation_scope", "event_class", "chm_crosswalk", "id_column"} & rules.keys() == set()
