# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction prompt (P5b, group 3): the fixed part first and byte-identical across records, the description
last and alone, the actor list given once, the IED-only instruction, and no reference field in the request. A made-up
tree only; no request leaves the test."""

import json
from pathlib import Path

import pytest
from extraction_fixture import concepts_file, tree_nodes, write_tree

from landrelease_llm.extraction import prompt
from landrelease_llm.extraction.client import OllamaChatModel, OllamaSettings, load_extraction_rules
from landrelease_llm.extraction.concepts import ConceptList, Node, by_stable_id, concept_lists
from landrelease_llm.extraction.prompt import fixed_part, prompt_messages
from landrelease_llm.extraction.schema import reply_model


@pytest.fixture
def nodes(tmp_path: Path) -> dict[str, Node]:
    return tree_nodes(write_tree(tmp_path / "tree"))


def _fixed(nodes: dict[str, Node]) -> tuple[str, dict[str, ConceptList]]:
    lists = concept_lists(concepts_file(), nodes)
    return fixed_part(lists, by_stable_id(nodes)["E-5"]), lists


def test_the_prompt_has_a_version() -> None:
    assert isinstance(prompt.PROMPT_VERSION, str) and prompt.PROMPT_VERSION


def test_the_fixed_part_comes_first_and_the_description_last_and_alone(nodes: dict[str, Node]) -> None:
    fixed, _ = _fixed(nodes)
    messages = prompt_messages(fixed, "A made-up blast in Old Town.")
    assert [(m.role, m.content) for m in messages] == [("system", fixed), ("user", "A made-up blast in Old Town.")]


def test_two_records_request_bodies_share_the_whole_fixed_part(nodes: dict[str, Node]) -> None:
    fixed, lists = _fixed(nodes)
    model = OllamaChatModel(OllamaSettings.from_rules(load_extraction_rules()))
    schema = reply_model(lists)
    first = model.body(prompt_messages(fixed, "First made-up text."), schema)
    second = model.body(prompt_messages(fixed, "Second made-up text, longer."), schema)
    model.close()
    assert first["messages"][0] == second["messages"][0]
    assert first["messages"][-1]["content"] == "First made-up text."
    assert second["messages"][-1]["content"] == "Second made-up text, longer."
    assert {k: v for k, v in first.items() if k != "messages"} == {k: v for k, v in second.items() if k != "messages"}


def test_each_list_entry_gives_the_stable_id_the_label_and_the_short_description(nodes: dict[str, Node]) -> None:
    fixed, _ = _fixed(nodes)
    assert "- E-4: airStrike. A made-up airStrike." in fixed
    assert "- E-6: victimOperated. A made-up victimOperated." in fixed
    assert "- A-3: armyNorth. A made-up armyNorth." in fixed


def test_the_actor_list_is_given_once_and_named_by_target_and_perpetrator(nodes: dict[str, Node]) -> None:
    fixed, _ = _fixed(nodes)
    assert fixed.count("- A-3: armyNorth.") == 1
    assert "List actor, for target and perpetrator:" in fixed
    assert "List weapon_type, for weapon_type:" in fixed


def test_a_node_without_a_short_description_is_listed_without_one(tmp_path: Path) -> None:
    nodes = tree_nodes(write_tree(tmp_path / "tree"))
    nodes["t-actor:gang"] = Node("t-actor:gang", "A-4", "gang", "t-actor", ("actor", "gang"), "t-actor:actor", None)
    lists = concept_lists(concepts_file(), nodes)
    assert "\n- A-4: gang\n" in fixed_part(lists, by_stable_id(nodes)["E-5"])


def test_activation_is_asked_for_ieds_only(nodes: dict[str, Node]) -> None:
    fixed, _ = _fixed(nodes)
    assert (
        "activation applies only when weapon_type is E-5 (ied) or a concept below it; for any other weapon type give "
        '"unresolved".'
    ) in fixed


def test_the_fixed_part_names_every_field_and_no_reference_rule(nodes: dict[str, Node]) -> None:
    fixed, _ = _fixed(nodes)
    for field in ("weapon_type", "activation", "legacy_ordnance", "target", "perpetrator", "killed_total"):
        assert field in fixed
    assert "civilian unless" not in fixed  # AOAV's coding rule is not told to the model


def test_no_reference_field_reaches_the_request(nodes: dict[str, Node]) -> None:
    fixed, lists = _fixed(nodes)
    model = OllamaChatModel(OllamaSettings.from_rules(load_extraction_rules()))
    body = model.body(prompt_messages(fixed, "A made-up text."), reply_model(lists))
    model.close()
    text = json.dumps(body)
    for value in ("Reference-Weapon-Q", "Reference-Group-Q", "explosiveWeapon1", "admin1", "perpetratorGroup"):
        assert value not in text
