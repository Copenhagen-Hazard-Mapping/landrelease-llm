# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Scoring against the reference (P5b, group 4), on made-up records whose values are computed by hand in the
comments: correct, correct but more general (at the list's top counted), wrong, several targets, "no reference" by
reason, CHM's entries alone; activation only on IED records; `legacy_ordnance`'s table with recall and precision;
the counts and the totals; the province, in the district, the reference's own consistency; accuracy per confidence
level; the weapon-type confusion table with the uxo block apart."""

import json
from pathlib import Path
from typing import Any

from extraction_fixture import ONTOLOGY_RULES, answer, extraction_rules, model_reply, record, write_inputs

from landrelease_llm.extraction.checks import check_reply
from landrelease_llm.extraction.corpus import Record
from landrelease_llm.extraction.metrics import (
    casualties_by_suicide_attack,
    count_metrics,
    field_metrics,
    id_confusion,
    legacy_metrics,
    place_metrics,
    weapon_confusion,
)
from landrelease_llm.extraction.outputs import evidence_line, failed_line
from landrelease_llm.extraction.scoring import Item, ScoringContext, record_items, scoring_context
from landrelease_llm.extraction.setup import RunInputs, Setup, prepare

TEXT = (
    "Made up: the actor and the weapon; an old mine; three people, four people and dozens of people; "
    "Old Town, Northland, Riverside, Southland, Harbour, Atlantis."
)
IN_D1, IN_D3 = (2.5, 2.5), (15.0, 2.0)  # D-1 lies in P-N, D-3 in P-S
DEFAULTS = {
    "explosiveWeapon1": "IED",
    "perpetratorGroup": "Group X",
    "intendedTarget": "Soldiers",
    "activationMethod": "Unclear",
    "admin1": "North",
}
Case = tuple[dict[str, Any], dict[str, Any] | None]  # the reference fields, the model's reply (None: failed)


def _setup(tmp_path: Path, cases: dict[str, Case], points: dict[str, tuple[float, float]]) -> Setup:
    features = [record(key, TEXT, points.get(key, IN_D1), **{**DEFAULTS, **ref}) for key, (ref, _) in cases.items()]
    return prepare(RunInputs(**write_inputs(tmp_path, features)), extraction_rules(), ONTOLOGY_RULES, [])


def _line(setup: Setup, event_id: str, reply: dict[str, Any] | None) -> dict[str, Any]:
    if reply is None:
        line = failed_line(event_id, "run-1", "ReplyInvalid")
    else:
        parsed = setup.reply_model.model_validate(model_reply(**reply))
        line = evidence_line(event_id, "run-1", check_reply(parsed, TEXT, setup.context))
    return json.loads(json.dumps(line))


def _scored(
    tmp_path: Path, cases: dict[str, Case], points: dict[str, tuple[float, float]] | None = None
) -> tuple[list[Item], list[dict[str, Any]], ScoringContext, Setup]:
    setup = _setup(tmp_path, cases, points or {})
    context, records = scoring_context(setup), {r.event_id: r for r in setup.records}
    lines = [_line(setup, key, reply) for key, (_, reply) in cases.items()]
    items = [item for line in lines for item in record_items(line, records[line["event_id"]], context)]
    return items, lines, context, setup


def _of(items: list[Item], field: str) -> list[Item]:
    return [item for item in items if item.field == field]


def _actor(stable_id: str, confidence: str = "high", evidence: str = "the actor") -> dict[str, Any]:
    return {"perpetrator": answer(stable_id, evidence, confidence)}


# The actor hierarchy: A-1 actor > A-2 army > A-3 armyNorth; A-1 > A-4 gang; A-1 > A-5 groupX.
PERPETRATORS: dict[str, Case] = {
    "P1": ({"perpetratorGroup": "Northern army"}, _actor("A-3")),  # correct
    "P2": ({"perpetratorGroup": "Northern army"}, _actor("A-2")),  # more general
    "P3": ({"perpetratorGroup": "Northern army"}, _actor("A-1")),  # more general, at the top
    "P4": ({"perpetratorGroup": "Army or gang"}, _actor("A-3", "medium")),  # correct: below A-2, one of two
    "P5": ({"perpetratorGroup": "Army or gang"}, _actor("A-5", "low")),  # wrong
    "P6": ({"perpetratorGroup": "Army or gang"}, _actor("A-1")),  # more general, above both, at the top
    "P7": ({"perpetratorGroup": "Group X"}, _actor("A-5")),  # correct, an owner entry
    "P8": ({"perpetratorGroup": "Local gang"}, _actor("A-4")),  # no reference: CHM's, through the fallback
    "P9": ({"perpetratorGroup": "unknown"}, {}),  # no reference, the owner's; the model unresolved
    "P10": ({"perpetratorGroup": "Group X"}, _actor("A-2", evidence="words not in the text")),  # not grounded
}


def test_concept_fields_score_correct_more_general_and_wrong_with_no_reference_by_reason(tmp_path: Path) -> None:
    items, _, _, _ = _scored(tmp_path, PERPETRATORS)
    metrics = field_metrics(_of(items, "perpetrator"))
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (10, 7, 0.4286)
    assert metrics["correct"] == {"count": 3, "n": 7, "share": 0.4286}
    assert metrics["more_general"] == {"count": 3, "n": 7, "share": 0.4286}
    assert metrics["more_general_at_top"] == 2
    assert metrics["wrong"] == {"count": 1, "n": 7, "share": 0.1429}
    assert metrics["unresolved"] == {
        "count": 2,
        "n": 10,
        "share": 0.2,
        "by_reason": {"model_unresolved": 1, "not_grounded": 1},
    }
    assert metrics["no_reference"] == {"count": 2, "n": 10, "share": 0.2, "by_reason": {"no_reference": 2}}


def test_each_item_records_its_entrys_origin_and_chm_entries_alone_score_apart(tmp_path: Path) -> None:
    items = _of(_scored(tmp_path, PERPETRATORS)[0], "perpetrator")
    assert {item.event_id: item.origin for item in items if item.origin == "owner"} == {
        "P7": "owner",
        "P9": "owner",
        "P10": "owner",
    }
    metrics = field_metrics([item for item in items if item.origin == "chm"])
    # P1 to P6 and P8: P1, P4 correct; P2, P3, P6 more general; P5 wrong; P8 no reference.
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (7, 6, 0.3333)
    assert (metrics["more_general"]["count"], metrics["wrong"]["count"]) == (3, 1)
    assert metrics["no_reference"]["by_reason"] == {"no_reference": 1}


def test_accuracy_per_confidence_level_with_the_count_at_each(tmp_path: Path) -> None:
    metrics = field_metrics(_of(_scored(tmp_path, PERPETRATORS)[0], "perpetrator"))
    assert metrics["by_confidence"] == {
        "high": {"n": 5, "correct": 2, "accuracy": 0.4},  # P1, P2, P3, P6, P7
        "medium": {"n": 1, "correct": 1, "accuracy": 1.0},  # P4
        "low": {"n": 1, "correct": 0, "accuracy": 0.0},  # P5
    }


def _weapon(stable_id: str, activation: str | None = None) -> dict[str, Any]:
    reply = {"weapon_type": answer(stable_id, "the weapon")}
    return reply | ({"activation": answer(activation, "the weapon")} if activation else {})


def test_activation_scores_only_on_ied_records_and_out_of_scope_is_no_reference(tmp_path: Path) -> None:
    victim = {"explosiveWeapon1": "IED", "activationMethod": "Victim-activated"}
    cases: dict[str, Case] = {
        "A1": (victim, _weapon("E-5", "E-6")),  # correct
        "A2": (victim, _weapon("E-5", "E-7")),  # wrong
        "A3": ({"explosiveWeapon1": "IED", "activationMethod": "Unclear"}, _weapon("E-5", "E-6")),  # no reference
        "A4": ({**victim, "explosiveWeapon1": "Air strike"}, _weapon("E-4")),  # out of scope; model unresolved
        "A5": ({**victim, "explosiveWeapon1": "IED, Mine"}, {}),  # compound: out of scope; model unresolved
        "A6": (victim, _weapon("E-4", "E-6")),  # the model's weapon is no IED: not_ied
    }
    metrics = field_metrics(_of(_scored(tmp_path, cases)[0], "activation"))
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (6, 2, 0.5)
    assert (metrics["correct"]["count"], metrics["more_general"]["count"], metrics["wrong"]["count"]) == (1, 0, 1)
    assert metrics["no_reference"]["by_reason"] == {"out_of_scope": 2, "no_reference": 1}
    assert metrics["unresolved"]["by_reason"] == {"model_unresolved": 2, "not_ied": 1}


WEAPONS: dict[str, Case] = {
    "W1": ({"explosiveWeapon1": "Air strike"}, _weapon("E-4")),  # correct, in the uxo block
    "W2": ({"explosiveWeapon1": "Air strike"}, _weapon("E-3")),  # more general, in the uxo block
    "W3": ({"explosiveWeapon1": "IED"}, _weapon("E-8")),  # wrong
    "W4": ({"explosiveWeapon1": "IED"}, {}),  # model unresolved
    "W5": ({"explosiveWeapon1": "IED, Mine"}, _weapon("E-5")),  # compound: no reference
    "W6": ({"explosiveWeapon1": "IED"}, _weapon("E-2")),  # more general, at the list's top
}


def test_weapon_type_counts_compound_values_apart(tmp_path: Path) -> None:
    metrics = field_metrics(_of(_scored(tmp_path, WEAPONS)[0], "weapon_type"))
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (6, 4, 0.25)
    assert (metrics["more_general"]["count"], metrics["more_general_at_top"], metrics["wrong"]["count"]) == (2, 1, 1)
    assert metrics["no_reference"]["by_reason"] == {"compound": 1}
    assert metrics["unresolved"]["by_reason"] == {"model_unresolved": 1}


def test_the_weapon_type_confusion_table_puts_the_uxo_block_apart(tmp_path: Path) -> None:
    items, _, context, setup = _scored(tmp_path, WEAPONS)
    uxo = next(node for node in setup.nodes.values() if node.stable_id == "E-3")
    assert weapon_confusion(_of(items, "weapon_type"), context, uxo) == {
        "uxo_block": [
            {"reference": "E-4 airStrike", "model": "E-3 blastIncident", "count": 1},
            {"reference": "E-4 airStrike", "model": "E-4 airStrike", "count": 1},
        ],
        "other": [
            {"reference": "E-5 ied", "model": "E-2 humanIncident", "count": 1},
            {"reference": "E-5 ied", "model": "E-8 mineIncident", "count": 1},
            {"reference": "E-5 ied", "model": "unresolved", "count": 1},
        ],
    }


def test_the_target_confusion_table_gives_stable_ids_only(tmp_path: Path) -> None:
    def target(stable_id: str) -> dict[str, Any]:
        return {"target": answer(stable_id, "the actor")}

    cases: dict[str, Case] = {
        "G1": ({"intendedTarget": "Soldiers"}, target("A-3")),  # correct: below A-2
        "G2": ({"intendedTarget": "Soldiers"}, target("A-5")),  # wrong: another branch
        "G3": ({"intendedTarget": "Soldiers"}, {}),  # unresolved
        "G4": ({"intendedTarget": "Not reported"}, target("A-2")),  # no reference: not in the table
    }
    items, _, context, _ = _scored(tmp_path, cases)
    assert id_confusion(_of(items, "target"), context) == [
        {"reference": "A-2", "model": "A-3", "count": 1},
        {"reference": "A-2", "model": "A-5", "count": 1},
        {"reference": "A-2", "model": "unresolved", "count": 1},
    ]


def _legacy(value: str, evidence: str = "an old mine") -> dict[str, Any]:
    return {"legacy_ordnance": answer(value, evidence)}


def test_legacy_ordnance_gives_its_two_by_three_table_with_recall_and_precision_for_yes(tmp_path: Path) -> None:
    filled = {"unexploded": "made-up ordnance"}
    cases: dict[str, Case] = {
        "L1": (filled, _legacy("yes")),
        "L2": (filled, _legacy("no")),
        "L3": (filled, {}),  # the model's unclear
        "L4": ({}, _legacy("no")),
        "L5": ({}, _legacy("yes")),
        "L6": ({}, _legacy("no")),
        "L7": ({}, _legacy("yes", "words not in the text")),  # not grounded: unclear
    }
    metrics = legacy_metrics(_of(_scored(tmp_path, cases)[0], "legacy_ordnance"))
    assert metrics["table"] == {"yes": {"yes": 1, "no": 1, "unclear": 1}, "no": {"yes": 1, "no": 2, "unclear": 1}}
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (7, 5, 0.6)
    assert metrics["recall_yes"] == {"count": 1, "n": 3, "share": 0.3333}
    assert metrics["precision_yes"] == {"count": 1, "n": 2, "share": 0.5}
    assert metrics["unresolved"]["by_reason"] == {"model_unclear": 1, "not_grounded": 1}


def _killed(value: int | None, evidence: str | None, field: str = "civilians_killed") -> dict[str, Any]:
    return {field: answer(value, evidence)}


def test_counts_give_exact_within_one_and_the_nulls_by_reference_zero_or_not(tmp_path: Path) -> None:
    cases: dict[str, Case] = {
        "C1": ({"civiliansKilled": 3}, _killed(3, "three people")),  # exact
        "C2": ({"civiliansKilled": 3}, _killed(4, "four people")),  # within 1
        "C3": ({"civiliansKilled": 5}, _killed(2, "three people")),  # off; kept with cap low
        "C4": ({"civiliansKilled": 2}, {}),  # null, reference above 0
        "C5": ({"civiliansKilled": 0}, {}),  # null, reference 0
        "C6": ({}, {}),  # no reference
        "C7": ({"civiliansKilled": 4}, _killed(30, "dozens of people")),  # vague: null, reference above 0
    }
    metrics = count_metrics(_of(_scored(tmp_path, cases)[0], "civilians_killed"))
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (7, 3, 0.3333)
    assert metrics["within_one"] == {"count": 2, "n": 3, "share": 0.6667}
    assert metrics["null"] == {"reference_above_0": {"not_stated": 1, "vague": 1}, "reference_0": {"not_stated": 1}}
    assert metrics["unresolved"]["by_reason"] == {"not_stated": 3, "vague": 1}
    assert metrics["no_reference"]["by_reason"] == {"no_reference": 1}


def test_totals_are_compared_with_the_reference_sums_and_one_null_part_is_no_reference(tmp_path: Path) -> None:
    cases: dict[str, Case] = {
        "T1": ({"civiliansKilled": 2, "armedKilled": 1}, _killed(3, "three people", "killed_total")),
        "T2": ({"civiliansKilled": 2}, _killed(4, "four people", "killed_total")),  # armedKilled null
        "T3": ({"civiliansKilled": 1, "armedKilled": 1}, {}),  # null, reference above 0
    }
    items = _of(_scored(tmp_path, cases)[0], "killed_total")
    metrics = count_metrics(items)
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (3, 1, 1.0)
    assert metrics["no_reference"]["by_reason"] == {"no_reference": 1}
    assert metrics["null"] == {"reference_above_0": {"not_stated": 1}, "reference_0": {}}
    assert next(item for item in items if item.event_id == "T1").reference_value == "2 + 1"


PLACES: dict[str, Case] = {
    "V1": (
        {"admin1": "North"},
        {"place_as_written": answer("Old Town", "Old Town"), "province_as_written": answer("Northland", "Northland")},
    ),  # D-1, medium
    "V2": ({"admin1": "South"}, {"place_as_written": answer("Riverside", "Riverside")}),  # D-2 in P-N: wrong
    "V3": ({"admin1": "South"}, {"province_as_written": answer("Southland", "Southland")}),  # P-S at ADM1
    "V4": ({"admin1": "Somewhere"}, {"place_as_written": answer("Harbour", "Harbour")}),  # D-3; no reference
    "V5": ({"admin1": "North"}, {"place_as_written": answer("Atlantis", "Atlantis")}),  # no match
    "V6": ({"admin1": "North"}, None),  # failed
}
PLACE_POINTS = {"V3": IN_D3, "V4": IN_D3}


def test_the_province_is_scored_against_the_crosswalked_admin1(tmp_path: Path) -> None:
    metrics = field_metrics(_of(_scored(tmp_path, PLACES, PLACE_POINTS)[0], "province"))
    assert (metrics["n"], metrics["scored"], metrics["accuracy"]) == (6, 3, 0.6667)
    assert metrics["unresolved"]["by_reason"] == {"no_match": 1, "failed": 1}
    assert metrics["no_reference"]["by_reason"] == {"no_reference": 1}
    assert metrics["by_confidence"]["medium"] == {"n": 1, "correct": 1, "accuracy": 1.0}  # V1, through the filter


def test_place_metrics_give_containment_for_districts_only_and_the_references_consistency(tmp_path: Path) -> None:
    _, lines, context, setup = _scored(tmp_path, PLACES, PLACE_POINTS)
    metrics = place_metrics(lines, {r.event_id: r for r in setup.records}, context)
    assert metrics["levels"] == {"ADM1": 1, "ADM2": 3}
    # V1 lies in D-1, V2 not in D-2, V4 in D-3; V3, resolved to a province, has no containment figure.
    assert metrics["in_district"] == {"count": 2, "n": 3, "share": 0.6667, "without_point": 0}
    # Over the records whose admin1 has a reference: V2's point lies in P-N, its admin1 is P-S.
    assert metrics["reference_consistency"] == {"count": 4, "n": 5, "share": 0.8, "without_point": 0}


def _count(event_id: str, field: str, reference: int | None, model: int | None) -> Item:
    both = reference is not None and model is not None
    outcome = ("correct" if model == reference else "wrong") if both else None
    shown = [None if value is None else str(value) for value in (reference, model)]
    return Item(event_id, field, shown[0], None, shown[1], None, outcome, "high", None)


def test_casualties_are_bucketed_by_the_suicide_attack_field() -> None:
    records = {
        key: Record(key, "Made up.", {"suicideAttack": value}, None)
        for key, value in {"S1": "Yes", "S2": "Yes", "S3": " No ", "S4": None, "S5": "No", "S6": "Yes"}.items()
    }
    items = [
        _count("S1", "killed_total", 5, 4),  # Yes, -1
        _count("S2", "killed_total", 5, 2),  # Yes, below by more
        _count("S3", "killed_total", 5, 5),  # No (collapsed), equal
        _count("S4", "killed_total", 5, 7),  # null, above
        _count("S5", "killed_total", None, 3),  # no reference: not counted
        _count("S6", "killed_total", 2, None),  # the model null: not counted
        _count("S1", "armed_killed", 1, 0),  # Yes, -1
        _count("S2", "civilians_killed", 1, 0),  # not a configured field
    ]
    settings = {"field": "suicideAttack", "counts": ["killed_total", "armed_killed"]}
    zero = {"equal": 0, "-1": 0, "below_by_more": 0, "above": 0}
    assert casualties_by_suicide_attack(items, records, settings) == {
        "field": "suicideAttack",
        "killed_total": {
            "No": {**zero, "equal": 1},
            "Yes": {**zero, "-1": 1, "below_by_more": 1},
            "null": {**zero, "above": 1},
        },
        "armed_killed": {"Yes": {**zero, "-1": 1}},
    }
