# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Each record's answers against the reference (P5b, owner, 2026-10-13), one `Item` per field.

- **The reference** comes through the merged crosswalk; each item keeps its entry's origin, `chm` or `owner`.
  "No reference" is not an error, and has a reason: `compound` (a weapon value containing the separator),
  `out_of_scope` (activation on a record whose weapon value does not map at or below the activation scope, the
  compound values included), `no_reference` (the crosswalk's decision, or a reference count that is null).
- **The model's answer** is the run's final value; one left unresolved, null or unclear keeps its reason, and a failed
  record's reason is `failed`.
- **Concept fields** where both answer: `correct` at or below any of the targets; `more_general` above at least one
  and at or below none, at the list's top noted; `wrong` otherwise. The targets include an owner extension's; for
  target and perpetrator every node of an equivalence group, the reference's and the model's alike, is its group's
  first before the test (owner, 2026-10-14). `chm_context` scores CHM's entries alone, without either.
- **`legacy_ordnance`** is `yes` or `no` against `unexploded` crosswalked; **counts** are exact or not, within 1
  noted; **totals** against the sum of their two reference counts, no reference when either is null; **the
  province** is the resolved one (an ADM2 unit's from the owner's table) against the crosswalked `admin1`.

Shown values are stable IDs with their labels, AOAV values and province IDs; nothing of the description but the
evidence the run already holds. Nothing here writes a file.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from landrelease_llm.extraction import crosswalk as xw
from landrelease_llm.extraction.checks import LEGACY, PLACE, PROVINCE
from landrelease_llm.extraction.concepts import Node, at_or_below
from landrelease_llm.extraction.corpus import Record
from landrelease_llm.extraction.gazetteer import RESOLVED, Unit
from landrelease_llm.extraction.outputs import FAILED
from landrelease_llm.extraction.schema import CONCEPT_FIELDS

CORRECT, MORE_GENERAL, WRONG = "correct", "more_general", "wrong"
COMPOUND, OUT_OF_SCOPE = "compound", "out_of_scope"
PROVINCE_FIELD = "province"
YES_NO = ("yes", "no")


@dataclass(frozen=True, order=True)
class Item:
    """One field of one record. `reference` and `model` are shown values, None without one, each then with its
    reason; `outcome` is set only when both answer. `reference_value` is the AOAV value; `reference_ids` the targets'
    interim IDs and `model_id` the model's stable ID (concept fields); `within_one` and `reference_zero` serve the
    counts."""

    event_id: str
    field: str
    reference: str | None
    reference_reason: str | None
    model: str | None
    model_reason: str | None
    outcome: str | None
    confidence: str | None
    evidence: str | None
    origin: str | None = None
    at_top: bool = False
    within_one: bool = False
    reference_zero: bool | None = None
    reference_value: str | None = None
    reference_ids: tuple[str, ...] = ()
    model_id: str | None = None


@dataclass(frozen=True)
class ScoringContext:
    """`tops`: per concept field, the interim IDs of its list's nodes whose parent is not in the list."""

    crosswalk: xw.Crosswalk
    nodes: Mapping[str, Node]
    tops: Mapping[str, frozenset[str]]
    activation_scope: Node
    rules: Mapping[str, Any]
    districts: Mapping[str, Unit]
    provinces: Sequence[Unit]


def _tops(nodes: Sequence[Node]) -> frozenset[str]:
    ids = {node.interim_id for node in nodes}
    return frozenset(node.interim_id for node in nodes if node.parent_interim_id not in ids)


def scoring_context(setup: Any) -> ScoringContext:
    """The reference's settings from a prepared run (`setup.Setup`); the units from its gazetteer."""
    gazetteer, lists = setup.context.gazetteer, setup.context.lists
    provinces = {unit.area_id: unit for unit in gazetteer.provinces.values()}
    return ScoringContext(
        crosswalk=setup.crosswalk,
        nodes=setup.nodes,
        tops={name: _tops(lists[name].nodes) for name in CONCEPT_FIELDS},
        activation_scope=setup.context.activation_scope,
        rules=setup.rules,
        districts={unit.area_id: unit for units in gazetteer.districts.values() for unit in units},
        provinces=tuple(provinces[key] for key in sorted(provinces)),
    )


def chm_context(context: ScoringContext) -> ScoringContext:
    """The same, but CHM's entries without the owner's extensions, and no equivalences."""
    return replace(context, crosswalk=context.crosswalk.chm_only())


def _same(context: ScoringContext, name: str, node: Node) -> Node:
    """An equivalent node as its group's first, for the fields the groups serve."""
    return context.nodes[context.crosswalk.canonical(node.interim_id)] if name in xw.EQUIVALENT_FIELDS else node


def _targets(context: ScoringContext, name: str, entry: xw.Entry | None, reason: str | None) -> list[Node]:
    if entry is None or reason:
        return []
    found = (_same(context, name, context.nodes[target]) for target in entry.all_targets)
    return list({node.interim_id: node for node in found}.values())


def shown(node: Node) -> str:
    return f"{node.stable_id} {node.label}"


def concept_outcome(model: Node, targets: Sequence[Node]) -> str:
    if any(at_or_below(model, target) for target in targets):
        return CORRECT
    if any(at_or_below(target, model) for target in targets):
        return MORE_GENERAL
    return WRONG


def _answer(line: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """The run's final answer for one field; a failed record's is empty."""
    return (line.get("fields") or {}).get(name) or {}


def _reason(line: Mapping[str, Any], answer: Mapping[str, Any]) -> str | None:
    return FAILED if line["status"] == FAILED else answer.get("reason")


def _entry(context: ScoringContext, name: str, record: Record) -> tuple[xw.Entry | None, str | None]:
    """The crosswalk's entry for the field's AOAV value, and the reason when it gives no reference."""
    aoav = context.rules["reference"][name]
    value = record.reference.get(aoav)
    if xw.is_compound(aoav, value, context.rules):
        return None, COMPOUND
    entry = context.crosswalk.lookup(aoav, value)
    return entry, xw.NO_REFERENCE if entry is None or entry.no_reference else None


def _activation_entry(context: ScoringContext, record: Record) -> tuple[xw.Entry | None, str | None]:
    """Activation's reference: out of scope unless the weapon value maps at or below the activation scope."""
    weapon, reason = _entry(context, "weapon_type", record)
    targets = _targets(context, "weapon_type", weapon, reason)
    if not targets or not all(at_or_below(node, context.activation_scope) for node in targets):
        return _entry(context, "activation", record)[0], OUT_OF_SCOPE
    return _entry(context, "activation", record)


def _aoav(record: Record, field_name: str) -> str | None:
    value = record.reference.get(field_name)
    return None if value is None else xw.collapse(value)


def concept_item(line: Mapping[str, Any], record: Record, name: str, context: ScoringContext) -> Item:
    entry, reason = _activation_entry(context, record) if name == "activation" else _entry(context, name, record)
    targets = _targets(context, name, entry, reason)
    answer = _answer(line, name)
    given = context.nodes.get(answer.get("interim_id") or "")
    node = _same(context, name, given) if given else None
    outcome = concept_outcome(node, targets) if node and targets else None
    return Item(
        record.event_id,
        name,
        ", ".join(shown(target) for target in targets) if targets else None,
        reason,
        shown(node) if node else None,
        None if node else _reason(line, answer),
        outcome,
        answer.get("confidence"),
        answer.get("evidence"),
        origin=entry.origin if entry else None,
        at_top=outcome == MORE_GENERAL and node is not None and node.interim_id in context.tops[name],
        reference_value=_aoav(record, context.rules["reference"][name]),
        reference_ids=tuple(target.interim_id for target in targets),
        model_id=node.stable_id if node else None,
    )


def _literal_item(
    line: Mapping[str, Any],
    record: Record,
    name: str,
    model: str | None,
    answer: Mapping[str, Any],
    context: ScoringContext,
) -> Item:
    """A field whose reference is a literal of the owner's file: `legacy_ordnance` or the province."""
    entry, reason = _entry(context, name, record)
    reference = entry.literal if entry and not reason else None
    outcome = (CORRECT if model == reference else WRONG) if model is not None and reference is not None else None
    return Item(
        record.event_id,
        name,
        reference,
        reason,
        model,
        None if model is not None else _reason(line, answer),
        outcome,
        answer.get("confidence"),
        answer.get("evidence"),
        origin=entry.origin if entry else None,
        reference_value=_aoav(record, context.rules["reference"][name]),
    )


def legacy_item(line: Mapping[str, Any], record: Record, context: ScoringContext) -> Item:
    answer = _answer(line, LEGACY)
    model = answer.get("value") if answer.get("value") in YES_NO else None
    return _literal_item(line, record, LEGACY, model, answer, context)


def province_item(line: Mapping[str, Any], record: Record, context: ScoringContext) -> Item:
    place = line["place"]
    model = place.get("province") if place.get("status") == RESOLVED else None
    texts = [_answer(line, name).get("evidence") for name in (PLACE, PROVINCE)]
    answer = {
        "reason": place.get("reason"),
        "confidence": place.get("confidence"),
        "evidence": " | ".join(text for text in texts if text) or None,
    }
    return _literal_item(line, record, PROVINCE_FIELD, model, answer, context)


def _number(value: object) -> int | None:
    """A reference count as a whole number; None when null or not a whole number."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    text = str(value).strip()
    return int(text) if text.isdigit() else None


def _count_item(line: Mapping[str, Any], record: Record, name: str, parts: Sequence[str]) -> Item:
    """A count, or a total over several reference counts; no reference when any of them is null."""
    numbers = [_number(record.reference.get(part)) for part in parts]
    reference = None if any(n is None for n in numbers) else sum(n for n in numbers if n is not None)
    answer = _answer(line, name)
    model = answer.get("value")
    both = model is not None and reference is not None
    return Item(
        record.event_id,
        name,
        None if reference is None else str(reference),
        xw.NO_REFERENCE if reference is None else None,
        None if model is None else str(model),
        None if model is not None else _reason(line, answer),
        (CORRECT if model == reference else WRONG) if both else None,
        answer.get("confidence"),
        answer.get("evidence"),
        within_one=both and abs(model - reference) <= 1,
        reference_zero=None if reference is None else reference == 0,
        reference_value=" + ".join("null" if n is None else str(n) for n in numbers),
    )


def record_items(line: Mapping[str, Any], record: Record, context: ScoringContext) -> list[Item]:
    """Every scored field of one record's final line."""
    evaluation = context.rules["evaluation"]
    items = [concept_item(line, record, name, context) for name in CONCEPT_FIELDS]
    items += [legacy_item(line, record, context), province_item(line, record, context)]
    items += [_count_item(line, record, name, [aoav]) for name, aoav in evaluation["counts"].items()]
    items += [_count_item(line, record, name, parts) for name, parts in evaluation["totals"].items()]
    return items
