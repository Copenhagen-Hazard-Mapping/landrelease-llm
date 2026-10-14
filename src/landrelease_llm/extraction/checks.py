# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The deterministic checks after the reply (P5b, owner, 2026-10-13), per field in this order: grounding, the
field's own check, then confidence.

- **Grounding:** the evidence must occur in the description exactly, after white space is collapsed on both sides;
  its character offsets into the description are kept. A value whose evidence is not found becomes `unresolved`
  (null for a count, `unclear` for `legacy_ordnance`), reason `not_grounded`; the model's value stays in the raw
  reply only.
- **Concept fields:** the stable ID must be in the field's list (`not_in_list` otherwise, should the server not have
  enforced the schema). An activation while the weapon type does not lie at or below the activation scope's node
  becomes `unresolved`, reason `not_ied`.
- **Counts:** the evidence is read for numbers (`numbers.read_numbers`). The model's number among them: cap `high`.
  Not among them with no vague form: kept, cap `low`. Not among them with a vague form: null, reason `vague`.
- **The place:** the grounded place and province as written go to the gazetteer, nothing else; both given and not
  grounded, or one given and not grounded with nothing resolved, is `not_grounded`.
- **Confidence:** the lower of the model's level and the check's cap; none for anything unresolved, null or unclear.
- **The event class** is derived, never asked: `victim_activated` when `legacy_ordnance` is the rule's value, or the
  activation is the rule's node with a weapon type at or below its scope, or the weapon type lies at or below the
  rule's weapon node; `use` for any other resolved weapon type; none otherwise. Its confidence is the lowest of the
  weapon type's, the activation's and `legacy_ordnance`'s among those resolved (session's reading of "the lower of
  the fields it comes from").

Reasons for the model's own answers: `model_unresolved`, `model_unclear`, `not_stated` (a null). Nothing here reads a
reference field, writes a file or calls the model.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from landrelease_llm.extraction.concepts import ConceptList, Node, at_or_below, by_stable_id
from landrelease_llm.extraction.gazetteer import NOT_STATED, RESOLVED, UNRESOLVED, Gazetteer, resolve
from landrelease_llm.extraction.numbers import NumberRules, read_numbers
from landrelease_llm.extraction.schema import CONCEPT_FIELDS, COUNT_FIELDS
from landrelease_llm.extraction.schema import UNRESOLVED as UNRESOLVED_VALUE

HIGH, MEDIUM, LOW = "high", "medium", "low"
LEVELS = (LOW, MEDIUM, HIGH)
YES, UNCLEAR = "yes", "unclear"
LEGACY, PLACE, PROVINCE = "legacy_ordnance", "place_as_written", "province_as_written"
NOT_GROUNDED, NOT_IN_LIST, NOT_IED, VAGUE = "not_grounded", "not_in_list", "not_ied", "vague"
MODEL_UNRESOLVED, MODEL_UNCLEAR = "model_unresolved", "model_unclear"
VICTIM_ACTIVATED, USE = "victim_activated", "use"
WORD = re.compile(r"\S+")


def lower(*levels: str | None) -> str | None:
    """The lowest of the levels; None when any is None."""
    if any(level is None for level in levels):
        return None
    return min(levels, key=LEVELS.index)


def ground(evidence: str | None, text: str) -> tuple[int, int] | None:
    """The offsets of `evidence` in `text`, both with white space collapsed; None when empty or not found."""
    needle = " ".join((evidence or "").split())
    if not needle:
        return None
    collapsed, positions = [], []
    for match in WORD.finditer(text):
        if collapsed:
            collapsed.append(" ")
            positions.append(match.start() - 1)
        collapsed.extend(match.group())
        positions.extend(range(match.start(), match.end()))
    at = "".join(collapsed).find(needle)
    if at < 0:
        return None
    return positions[at], positions[at + len(needle) - 1] + 1


@dataclass(frozen=True)
class FieldValue:
    """One field's final value. `reason` says why it is unresolved, null or unclear, None when grounded; `span` the
    evidence's offsets into the description; `numbers` the numbers its evidence gives (counts only); `node` the
    concept (concept fields only); `cap` the check's, None when unresolved."""

    value: str | int | None
    reason: str | None
    model_confidence: str | None
    evidence: str | None = None
    span: tuple[int, int] | None = None
    cap: str | None = None
    numbers: tuple[int, ...] | None = None
    node: Node | None = None

    @property
    def confidence(self) -> str | None:
        return lower(self.model_confidence, self.cap)


@dataclass(frozen=True)
class PlaceValue:
    """The place as resolved; `confidence` the lower of the cap and the model's level for the texts used."""

    status: str
    reason: str | None
    area_id: str | None = None
    area_name: str | None = None
    area_level: str | None = None
    province: str | None = None
    candidates: int | None = None
    cap: str | None = None
    confidence: str | None = None


@dataclass(frozen=True)
class Extraction:
    fields: Mapping[str, FieldValue]
    place: PlaceValue
    event_class: str | None
    event_class_confidence: str | None


@dataclass(frozen=True)
class EventClassRule:
    legacy_value: str
    activation: Node
    activation_weapon_scope: Node
    weapon_scope: Node


@dataclass(frozen=True)
class CheckContext:
    lists: Mapping[str, ConceptList]
    activation_scope: Node
    event_class: EventClassRule
    numbers: NumberRules
    gazetteer: Gazetteer


def check_context(
    concepts_file: Mapping[str, Any],
    nodes: Mapping[str, Node],
    lists: Mapping[str, ConceptList],
    numbers: NumberRules,
    gazetteer: Gazetteer,
) -> CheckContext:
    """The checks' settings from the owner's concepts file, whose named nodes `concept_lists` has already checked."""
    index = by_stable_id(nodes)
    rule = concepts_file["event_class"]["victim_activated_when_any"]
    pair = rule["activation_is_with_weapon_type_at_or_below"]
    event_class = EventClassRule(
        legacy_value=rule["legacy_ordnance_is"],
        activation=index[pair["activation"]["stable_id"]],
        activation_weapon_scope=index[pair["weapon_type_at_or_below"]["stable_id"]],
        weapon_scope=index[rule["weapon_type_at_or_below"]["stable_id"]],
    )
    scope = index[concepts_file["activation_scope"]["at_or_below"]["stable_id"]]
    return CheckContext(lists, scope, event_class, numbers, gazetteer)


def _grounded(answer: Any, text: str) -> tuple[str, tuple[int, int]] | None:
    span = ground(answer.evidence, text)
    return (text[span[0] : span[1]], span) if span else None


def concept_value(answer: Any, text: str, concepts: ConceptList) -> FieldValue:
    if answer.value == UNRESOLVED_VALUE:
        return FieldValue(UNRESOLVED_VALUE, MODEL_UNRESOLVED, answer.confidence)
    grounded = _grounded(answer, text)
    if grounded is None:
        return FieldValue(UNRESOLVED_VALUE, NOT_GROUNDED, answer.confidence)
    node = next((n for n in concepts.nodes if n.stable_id == answer.value), None)
    if node is None:
        return FieldValue(UNRESOLVED_VALUE, NOT_IN_LIST, answer.confidence)
    return FieldValue(answer.value, None, answer.confidence, *grounded, cap=HIGH, node=node)


def scoped_activation(activation: FieldValue, weapon: FieldValue, scope: Node) -> FieldValue:
    """The activation, or `unresolved` with reason `not_ied` when the weapon type is not at or below `scope`."""
    if activation.node is None or (weapon.node is not None and at_or_below(weapon.node, scope)):
        return activation
    return FieldValue(UNRESOLVED_VALUE, NOT_IED, activation.model_confidence)


def count_value(answer: Any, text: str, rules: NumberRules) -> FieldValue:
    if answer.value is None:
        return FieldValue(None, NOT_STATED, answer.confidence)
    grounded = _grounded(answer, text)
    if grounded is None:
        return FieldValue(None, NOT_GROUNDED, answer.confidence)
    reading = read_numbers(grounded[0], rules)
    if answer.value in reading.numbers:
        return FieldValue(answer.value, None, answer.confidence, *grounded, cap=HIGH, numbers=reading.numbers)
    if reading.vague:
        return FieldValue(None, VAGUE, answer.confidence, numbers=reading.numbers)
    return FieldValue(answer.value, None, answer.confidence, *grounded, cap=LOW, numbers=reading.numbers)


def legacy_value(answer: Any, text: str) -> FieldValue:
    if answer.value == UNCLEAR:
        return FieldValue(UNCLEAR, MODEL_UNCLEAR, answer.confidence)
    grounded = _grounded(answer, text)
    if grounded is None:
        return FieldValue(UNCLEAR, NOT_GROUNDED, answer.confidence)
    return FieldValue(answer.value, None, answer.confidence, *grounded, cap=HIGH)


def text_value(answer: Any, text: str) -> FieldValue:
    if answer.value is None:
        return FieldValue(None, NOT_STATED, answer.confidence)
    grounded = _grounded(answer, text)
    if grounded is None:
        return FieldValue(None, NOT_GROUNDED, answer.confidence)
    return FieldValue(answer.value, None, answer.confidence, *grounded, cap=HIGH)


def place_value(place: FieldValue, province: FieldValue, gazetteer: Gazetteer) -> PlaceValue:
    """The grounded texts resolved; `not_grounded` when nothing was stated but a text was given without evidence."""
    found = resolve(gazetteer, place.value, province.value)
    if found.status == RESOLVED:
        used = [t.model_confidence for t in (place, province) if t.value is not None]
        confidence = lower(found.cap, *used)
        area = (found.area_id, found.area_name, found.area_level, found.province)
        return PlaceValue(RESOLVED, None, *area, cap=found.cap, confidence=confidence)
    ungrounded = NOT_GROUNDED in (place.reason, province.reason)
    reason = NOT_GROUNDED if found.reason == NOT_STATED and ungrounded else found.reason
    return PlaceValue(UNRESOLVED, reason, candidates=found.candidates)


def event_class(fields: Mapping[str, FieldValue], rule: EventClassRule) -> tuple[str | None, str | None]:
    """The derived event class and its confidence."""
    weapon, activation, legacy = fields["weapon_type"], fields["activation"], fields[LEGACY]
    resolved = [f.confidence for f in (weapon, activation, legacy) if f.reason is None]
    confidence = lower(*resolved) if resolved else None
    victim_operated = (
        activation.node == rule.activation
        and weapon.node is not None
        and at_or_below(weapon.node, rule.activation_weapon_scope)
    )
    in_weapon_scope = weapon.node is not None and at_or_below(weapon.node, rule.weapon_scope)
    if legacy.value == rule.legacy_value or victim_operated or in_weapon_scope:
        return VICTIM_ACTIVATED, confidence
    return (USE, confidence) if weapon.node is not None else (None, None)


def check_reply(reply: BaseModel, text: str, context: CheckContext) -> Extraction:
    """Every field of a validated reply checked against the description `text`."""
    fields = {name: concept_value(getattr(reply, name), text, context.lists[name]) for name in CONCEPT_FIELDS}
    fields["activation"] = scoped_activation(fields["activation"], fields["weapon_type"], context.activation_scope)
    fields[LEGACY] = legacy_value(reply.legacy_ordnance, text)
    fields |= {name: count_value(getattr(reply, name), text, context.numbers) for name in COUNT_FIELDS}
    place = text_value(getattr(reply, PLACE), text)
    province = text_value(getattr(reply, PROVINCE), text)
    fields |= {PLACE: place, PROVINCE: province}
    derived, derived_confidence = event_class(fields, context.event_class)
    return Extraction(fields, place_value(place, province, context.gazetteer), derived, derived_confidence)
