# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The metrics over scored items (P5b, owner, 2026-10-13), each figure with its `n`.

- **Per field:** accuracy (*correct* over the records where both the reference and the model answer), *correct, more
  general* (with its count at the list's top) and *wrong* as counts and shares of the same records; what the model
  left unresolved, null or unclear, over all records, by reason; "no reference" by reason, apart from accuracy; and
  accuracy per confidence level with the count at each.
- **Counts and totals** add *within 1* and the nulls split by a reference above 0 or of 0, by reason.
- **`legacy_ordnance`** adds the 2 × 3 table (reference `yes`/`no` against the model's `yes`/`no`/`unclear`), recall
  for `yes` over every reference `yes` (an `unclear` counts as not found) and precision over the model's `yes`.
- **The weapon-type confusion table**, reference against model, `unresolved` as its own column, the reference values
  mapped at or below the uxo block's node apart; **the target's** the same by stable IDs only, without a block
  (owner, 2026-10-14).
- **The place:** the levels resolved to; *in the district*, whether the record's point lies in the resolved ADM2
  unit, for records resolved to a district only; and the reference's own consistency, the crosswalked `admin1`
  against the ADM1 polygon holding the point, a property of the reference, not of the model. The point serves only
  these two; no distance is computed.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from landrelease_llm.extraction.checks import HIGH, LOW, MEDIUM
from landrelease_llm.extraction.concepts import Node, at_or_below
from landrelease_llm.extraction.corpus import Record
from landrelease_llm.extraction.gazetteer import ADM2, RESOLVED, holders
from landrelease_llm.extraction.geometry import contains
from landrelease_llm.extraction.scoring import CORRECT, MORE_GENERAL, PROVINCE_FIELD, WRONG, Item, ScoringContext

LEVELS = (HIGH, MEDIUM, LOW)
YES, NO, UNCLEAR, UNRESOLVED = "yes", "no", "unclear", "unresolved"


def ratio(count: int, n: int) -> float | None:
    return round(count / n, 4) if n else None


def share(count: int, n: int) -> dict[str, Any]:
    return {"count": count, "n": n, "share": ratio(count, n)}


def _reasons(reasons: Sequence[str | None]) -> dict[str, int]:
    return dict(Counter(reason or "none" for reason in reasons))


def _level(scored: Sequence[Item], level: str) -> dict[str, Any]:
    at = [item for item in scored if item.confidence == level]
    correct = sum(1 for item in at if item.outcome == CORRECT)
    return {"n": len(at), "correct": correct, "accuracy": ratio(correct, len(at))}


def field_metrics(items: Sequence[Item]) -> dict[str, Any]:
    """One field's figures over `items`, one per record."""
    scored = [item for item in items if item.outcome]
    outcomes = Counter(item.outcome for item in scored)
    unresolved = [item.model_reason for item in items if item.model is None]
    no_reference = [item.reference_reason for item in items if item.reference_reason]
    return {
        "n": len(items),
        "scored": len(scored),
        "accuracy": ratio(outcomes[CORRECT], len(scored)),
        "correct": share(outcomes[CORRECT], len(scored)),
        "more_general": share(outcomes[MORE_GENERAL], len(scored)),
        "more_general_at_top": sum(1 for item in scored if item.at_top),
        "wrong": share(outcomes[WRONG], len(scored)),
        "unresolved": {**share(len(unresolved), len(items)), "by_reason": _reasons(unresolved)},
        "no_reference": {**share(len(no_reference), len(items)), "by_reason": _reasons(no_reference)},
        "by_confidence": {level: _level(scored, level) for level in LEVELS},
    }


def count_metrics(items: Sequence[Item]) -> dict[str, Any]:
    """A count's or a total's figures: the field's, within 1, and the nulls by a reference above 0 or of 0."""
    scored = [item for item in items if item.outcome]
    nulls = [item for item in items if item.model is None and item.reference is not None]
    return {
        **field_metrics(items),
        "within_one": share(sum(1 for item in scored if item.within_one), len(scored)),
        "null": {
            "reference_above_0": _reasons([item.model_reason for item in nulls if not item.reference_zero]),
            "reference_0": _reasons([item.model_reason for item in nulls if item.reference_zero]),
        },
    }


def legacy_metrics(items: Sequence[Item]) -> dict[str, Any]:
    """`legacy_ordnance`'s figures: the field's, the 2 × 3 table, and recall and precision for `yes`."""
    referenced = [item for item in items if item.reference in (YES, NO)]
    table = {reference: {model: 0 for model in (YES, NO, UNCLEAR)} for reference in (YES, NO)}
    for item in referenced:
        table[item.reference][item.model or UNCLEAR] += 1
    found = table[YES][YES]
    return {
        **field_metrics(items),
        "table": table,
        "recall_yes": share(found, sum(table[YES].values())),
        "precision_yes": share(found, table[YES][YES] + table[NO][YES]),
    }


def _confusion(pairs: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"reference": r, "model": m, "count": n} for (r, m), n in sorted(Counter(pairs).items())]


def weapon_confusion(items: Sequence[Item], context: ScoringContext, uxo: Node) -> dict[str, list[dict[str, Any]]]:
    """Reference against model over the records with a reference; the uxo block apart."""
    referenced = [item for item in items if item.reference is not None]

    def in_block(item: Item) -> bool:
        return any(at_or_below(context.nodes[target], uxo) for target in item.reference_ids)

    pairs = [(in_block(item), (item.reference or "", item.model or UNRESOLVED)) for item in referenced]
    return {
        "uxo_block": _confusion([pair for block, pair in pairs if block]),
        "other": _confusion([pair for block, pair in pairs if not block]),
    }


def id_confusion(items: Sequence[Item], context: ScoringContext) -> list[dict[str, Any]]:
    """Reference against model by stable IDs only, over the records with a reference; `unresolved` its own column."""
    referenced = [item for item in items if item.reference is not None]
    pairs = [
        (", ".join(str(context.nodes[target].stable_id) for target in item.reference_ids), item.model_id or UNRESOLVED)
        for item in referenced
    ]
    return _confusion(pairs)


def _points(records: Sequence[Record]) -> np.ndarray:
    return np.array([record.point for record in records], dtype=float).reshape(-1, 2)


def in_district(lines: Sequence[Mapping[str, Any]], records: Mapping[str, Record], context: ScoringContext) -> dict:
    """Over the records resolved to a district: whether the record's point lies in it."""
    places = [(line["event_id"], line["place"]) for line in lines if line["place"].get("status") == RESOLVED]
    districts = [(records[event_id], place["area_id"]) for event_id, place in places if place["area_level"] == ADM2]
    placed = [(record, area_id) for record, area_id in districts if record.point is not None]
    by_district: dict[str, list[Record]] = {}
    for record, area_id in placed:
        by_district.setdefault(area_id, []).append(record)
    inside = sum(
        int(contains(context.districts[area_id].rings, _points(group)).sum()) for area_id, group in by_district.items()
    )
    return {**share(inside, len(placed)), "without_point": len(districts) - len(placed)}


def reference_consistency(records: Sequence[Record], context: ScoringContext) -> dict[str, Any]:
    """The crosswalked `admin1` against the ADM1 polygon holding the point, over the records with a reference."""
    aoav = context.rules["reference"][PROVINCE_FIELD]
    entries = [(record, context.crosswalk.lookup(aoav, record.reference.get(aoav))) for record in records]
    referenced = [(record, entry.literal) for record, entry in entries if entry and entry.literal]
    placed = [(record, literal) for record, literal in referenced if record.point is not None]
    held = holders(context.provinces, _points([record for record, _ in placed]))
    agree = sum(1 for (_, literal), holder in zip(placed, held, strict=True) if holder == literal)
    return {**share(agree, len(placed)), "without_point": len(referenced) - len(placed)}


def place_metrics(
    lines: Sequence[Mapping[str, Any]], records: Mapping[str, Record], context: ScoringContext
) -> dict[str, Any]:
    """The levels resolved to, in the district, and the reference's own consistency over `lines`' records."""
    resolved = [line["place"] for line in lines if line["place"].get("status") == RESOLVED]
    return {
        "levels": dict(Counter(place["area_level"] for place in resolved)),
        "in_district": in_district(lines, records, context),
        "reference_consistency": reference_consistency([records[line["event_id"]] for line in lines], context),
    }
