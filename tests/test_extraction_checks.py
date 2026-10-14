# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The checks after the reply (P5b, group 3): grounding with offsets, the list check, activation for IEDs only, the
number check with the totals beside the split fields, `legacy_ordnance`, the derived event class, the confidence
rule and the place. A made-up tree, gazetteer and texts only."""

import json
from typing import Any

import pytest
from extraction_fixture import (
    ALIASES,
    DISTRICT_TABLE,
    answer,
    concepts_file,
    extraction_rules,
    model_reply,
    tree_nodes,
    write_boundaries,
    write_tree,
)
from pydantic import BaseModel

from landrelease_llm.extraction.checks import CheckContext, Extraction, check_context, check_reply, ground, lower
from landrelease_llm.extraction.concepts import concept_lists
from landrelease_llm.extraction.gazetteer import ADM1, ADM2, build_gazetteer, read_units
from landrelease_llm.extraction.names import NameRules
from landrelease_llm.extraction.numbers import NumberRules
from landrelease_llm.extraction.schema import reply_model


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[CheckContext, type[BaseModel]]:
    directory = tmp_path_factory.mktemp("inputs")
    nodes = tree_nodes(write_tree(directory / "tree"))
    lists = concept_lists(concepts_file(), nodes)
    rules = extraction_rules()
    adm1, adm2 = write_boundaries(directory)
    names = NameRules.from_rules(rules)
    provinces, districts = read_units(adm1, ADM1, rules), read_units(adm2, ADM2, rules)
    gazetteer = build_gazetteer(districts, provinces, ALIASES, DISTRICT_TABLE, names)
    context = check_context(concepts_file(), nodes, lists, NumberRules.from_rules(rules), gazetteer)
    return context, reply_model(lists)


def _check(setup: tuple[CheckContext, type[BaseModel]], text: str, **changes: Any) -> Extraction:
    context, model = setup
    return check_reply(model.model_validate_json(json.dumps(model_reply(**changes))), text, context)


# Grounding


def test_evidence_is_found_after_collapsing_white_space_with_offsets_into_the_text() -> None:
    text = "A  roadside\nbomb killed two."
    assert ground("roadside bomb", text) == (3, 16)
    assert text[3:16] == "roadside\nbomb"
    assert ground("  killed   two. ", text) == (17, 28)


@pytest.mark.parametrize("evidence", [None, "", "   ", "Roadside bomb", "roadside mine"])
def test_evidence_that_is_missing_empty_or_not_in_the_text_exactly_is_not_found(evidence: str | None) -> None:
    assert ground(evidence, "A roadside bomb killed two.") is None


# Concept fields


def test_a_grounded_concept_in_its_list_carries_both_ids_the_offsets_and_its_confidence(setup: Any) -> None:
    found = _check(setup, "A roadside bomb.", weapon_type=answer("E-5", "roadside bomb", "medium"))
    weapon = found.fields["weapon_type"]
    assert (weapon.value, weapon.node.interim_id, weapon.node.stable_id, weapon.node.label) == (
        "E-5",
        "t-event:ied",
        "E-5",
        "ied",
    )
    assert (weapon.reason, weapon.span, weapon.cap, weapon.confidence) == (None, (2, 15), "high", "medium")


def test_a_concept_whose_evidence_is_not_found_is_unresolved_not_grounded(setup: Any) -> None:
    weapon = _check(setup, "A roadside bomb.", weapon_type=answer("E-5", "car bomb")).fields["weapon_type"]
    assert (weapon.value, weapon.reason, weapon.node, weapon.confidence) == ("unresolved", "not_grounded", None, None)
    assert (weapon.evidence, weapon.span, weapon.model_confidence) == (None, None, "high")


def test_the_models_unresolved_keeps_its_reason(setup: Any) -> None:
    target = _check(setup, "A blast.").fields["target"]
    assert (target.value, target.reason, target.confidence) == ("unresolved", "model_unresolved", None)


def test_an_id_outside_the_fields_list_is_unresolved_even_if_the_schema_let_it_pass(setup: Any) -> None:
    context, model = setup
    reply = model.model_validate_json(json.dumps(model_reply(weapon_type=answer("E-5", "bomb"))))
    reply.weapon_type.value = "E-6"  # an activation node, as if the server had not enforced the schema
    weapon = check_reply(reply, "A bomb.", context).fields["weapon_type"]
    assert (weapon.value, weapon.reason) == ("unresolved", "not_in_list")


# Activation for IEDs only


def test_an_activation_with_an_ied_weapon_type_is_kept(setup: Any) -> None:
    found = _check(
        setup,
        "A roadside bomb, set off by a wire.",
        weapon_type=answer("E-5", "roadside bomb"),
        activation=answer("E-7", "set off by a wire"),
    )
    assert (found.fields["activation"].value, found.fields["activation"].reason) == ("E-7", None)


@pytest.mark.parametrize("weapon", [answer("E-4", "air strike"), answer("unresolved", None)])
def test_an_activation_without_an_ied_weapon_type_is_unresolved_not_ied(setup: Any, weapon: dict) -> None:
    found = _check(
        setup, "An air strike, set off by a wire.", weapon_type=weapon, activation=answer("E-7", "set off by a wire")
    )
    activation = found.fields["activation"]
    assert (activation.value, activation.reason, activation.node, activation.confidence) == (
        "unresolved",
        "not_ied",
        None,
        None,
    )


# Casualties


def test_a_count_among_the_numbers_of_its_evidence_is_capped_high(setup: Any) -> None:
    killed = _check(setup, "It killed two soldiers.", armed_killed=answer(2, "killed two soldiers", "medium"))
    field = killed.fields["armed_killed"]
    assert (field.value, field.numbers, field.cap, field.confidence, field.span) == (2, (2,), "high", "medium", (3, 22))


def test_a_count_not_among_the_numbers_with_no_vague_form_stays_capped_low(setup: Any) -> None:
    field = _check(setup, "A father and his son died.", killed_total=answer(2, "A father and his son died")).fields[
        "killed_total"
    ]
    assert (field.value, field.numbers, field.reason, field.cap, field.confidence) == (2, (1,), None, "low", "low")


@pytest.mark.parametrize(
    ("text", "evidence"),
    [("Dozens of people died.", "Dozens of people died"), ("Dozens died and 3 fled.", "Dozens died and 3 fled")],
)
def test_a_count_with_a_vague_form_and_not_among_the_numbers_becomes_null_vague(
    setup: Any, text: str, evidence: str
) -> None:
    field = _check(setup, text, killed_total=answer(30, evidence)).fields["killed_total"]
    assert (field.value, field.reason, field.confidence) == (None, "vague", None)


def test_a_null_count_is_not_stated_and_an_ungrounded_one_is_null_not_grounded(setup: Any) -> None:
    found = _check(setup, "It killed two.", civilians_killed=answer(2, "killed three"))
    assert (found.fields["civilians_killed"].value, found.fields["civilians_killed"].reason) == (None, "not_grounded")
    assert (found.fields["civilians_injured"].value, found.fields["civilians_injured"].reason) == (None, "not_stated")


def test_a_total_and_part_of_the_split_are_both_kept(setup: Any) -> None:
    text = "The blast, killing five people, two of them soldiers."
    found = _check(
        setup,
        text,
        killed_total=answer(5, "killing five people"),
        armed_killed=answer(2, "two of them soldiers"),
    )
    assert (found.fields["killed_total"].value, found.fields["killed_total"].cap) == (5, "high")
    assert (found.fields["armed_killed"].value, found.fields["armed_killed"].cap) == (2, "high")
    assert found.fields["civilians_killed"].value is None


# legacy_ordnance


def test_legacy_ordnance_yes_or_no_needs_evidence(setup: Any) -> None:
    found = _check(setup, "An old mine went off.", legacy_ordnance=answer("yes", "An old mine", "medium"))
    legacy = found.fields["legacy_ordnance"]
    assert (legacy.value, legacy.cap, legacy.confidence, legacy.span) == ("yes", "high", "medium", (0, 11))
    ungrounded = _check(setup, "A blast.", legacy_ordnance=answer("no", "an air strike")).fields["legacy_ordnance"]
    assert (ungrounded.value, ungrounded.reason) == ("unclear", "not_grounded")


def test_legacy_ordnance_unclear_keeps_its_reason(setup: Any) -> None:
    legacy = _check(setup, "A blast.").fields["legacy_ordnance"]
    assert (legacy.value, legacy.reason, legacy.confidence) == ("unclear", "model_unclear", None)


# The derived event class


@pytest.mark.parametrize(
    ("changes", "event_class"),
    [
        ({"weapon_type": answer("E-4", "air strike"), "legacy_ordnance": answer("yes", "old")}, "victim_activated"),
        ({"weapon_type": answer("E-5", "bomb"), "activation": answer("E-6", "stepped on")}, "victim_activated"),
        ({"weapon_type": answer("E-8", "mine")}, "victim_activated"),
        ({"weapon_type": answer("E-4", "air strike"), "activation": answer("E-6", "stepped on")}, "use"),
        ({"weapon_type": answer("E-4", "air strike"), "legacy_ordnance": answer("no", "air strike")}, "use"),
        ({"legacy_ordnance": answer("no", "air strike")}, None),
    ],
    ids=["legacy yes", "victim-operated ied", "mine", "victim-operated outside ied", "use", "unresolved weapon"],
)
def test_the_event_class_is_derived_by_the_rule(setup: Any, changes: dict, event_class: str | None) -> None:
    text = "An air strike, a bomb or a mine; someone stepped on an old one."
    assert _check(setup, text, **changes).event_class == event_class


def test_the_event_class_confidence_is_the_lowest_of_the_resolved_fields_it_comes_from(setup: Any) -> None:
    found = _check(
        setup,
        "A bomb someone stepped on.",
        weapon_type=answer("E-5", "bomb", "high"),
        activation=answer("E-6", "stepped on", "medium"),
        legacy_ordnance=answer("no", "bomb", "high"),
    )
    assert (found.event_class, found.event_class_confidence) == ("victim_activated", "medium")
    assert _check(setup, "A blast.").event_class_confidence is None


# Confidence


@pytest.mark.parametrize(
    ("levels", "lowest"),
    [(("high", "high"), "high"), (("high", "medium"), "medium"), (("low", "high"), "low"), (("medium", None), None)],
)
def test_the_final_confidence_is_the_lower_of_the_levels(levels: tuple, lowest: str | None) -> None:
    assert lower(*levels) == lowest


# The place


@pytest.mark.parametrize(
    ("place", "province", "expected"),
    [
        (answer("Riverside", "Riverside"), None, ("resolved", None, "D-2", "ADM2", "P-N", "high")),
        (
            answer("Old Town", "Old Town"),
            answer("Northland", "Northland"),
            ("resolved", None, "D-1", "ADM2", "P-N", "medium"),
        ),
        (answer("Old Town", "Old Town"), None, ("unresolved", "ambiguous", None, None, None, None)),
        (None, answer("Southland", "Southland"), ("resolved", None, "P-S", "ADM1", "P-S", "high")),
        (answer("Harbor", "Harbor"), None, ("resolved", None, "D-3", "ADM2", "P-S", "high")),
        (answer("Atlantis", "Atlantis"), None, ("unresolved", "no_match", None, None, None, None)),
        (None, None, ("unresolved", "not_stated", None, None, None, None)),
        (answer("Old Town", "the old town"), None, ("unresolved", "not_grounded", None, None, None, None)),
        (
            answer("Old Town", "the old town"),
            answer("Southland", "Southland"),
            ("resolved", None, "P-S", "ADM1", "P-S", "high"),
        ),
    ],
    ids=[
        "one district",
        "province filter",
        "ambiguous",
        "province only",
        "alias",
        "no match",
        "not stated",
        "not grounded",
        "ungrounded place, grounded province",
    ],
)
def test_every_place_path_and_reason(setup: Any, place: dict | None, province: dict | None, expected: tuple) -> None:
    text = "Riverside, Old Town, Harbor, Atlantis, Northland, Southland."
    changes = {key: value for key, value in (("place_as_written", place), ("province_as_written", province)) if value}
    found = _check(setup, text, **changes).place
    assert (found.status, found.reason, found.area_id, found.area_level, found.province, found.confidence) == expected


def test_the_places_confidence_is_the_lower_of_the_cap_and_the_models(setup: Any) -> None:
    found = _check(setup, "In Riverside.", place_as_written=answer("Riverside", "Riverside", "low")).place
    assert (found.cap, found.confidence) == ("high", "low")


def test_an_ambiguous_place_counts_its_candidates(setup: Any) -> None:
    found = _check(setup, "In Old Town.", place_as_written=answer("Old Town", "Old Town")).place
    assert found.candidates == 2
