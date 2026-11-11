# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The disagreements for the owner (P5b, owner, 2026-10-13): drawn with a recorded seed from every disagreement of the
sample, at least `per_field_min` per field where there are that many, the rest in proportion to what is left.

- **A disagreement** is a *wrong* item: the model and the reference both answer and differ (a count off by any
  amount). *Correct, more general*, unresolved and "no reference" are not disagreements.
- **Fields are drawn in groups** the rules file names (`evaluation.disagreements.fields`): the four casualty counts
  as one, the two totals as one, every other field alone (session's reading, 2026-10-14: twelve fields at three each
  would need 36 of the 30). A minimum the size cannot hold refuses the draw.
- **The rest in proportion:** the draws left after the minimums go to the groups by the disagreements each has left,
  largest remainder first, ties in the rules file's order.

`disagreements.csv` holds per row the event ID, the field, the model's value with its evidence, the reference's
AOAV value and what the crosswalk maps it to, an empty `mark` column for the owner, the attribution and every
workbook's SHA-256. The session never opens it.
"""

import csv
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from landrelease_llm.extraction.scoring import Item
from landrelease_llm.safe_text import csv_safe

COLUMNS = (
    "event_id",
    "run_id",
    "field",
    "model_value",
    "evidence",
    "reference_value",
    "reference_mapped",
    "mark",
    "source",
    "ontology_sha256",
)


def _extra(left: Mapping[str, int], rest: int) -> dict[str, int]:
    """`rest` draws shared in proportion to `left`, largest remainder first, ties in the groups' order."""
    total = sum(left.values())
    if total <= rest:
        return dict(left)
    quotas = {group: rest * count / total for group, count in left.items()}
    extra = {group: int(quota) for group, quota in quotas.items()}
    order = sorted(left, key=lambda group: (extra[group] - quotas[group], list(left).index(group)))
    for group in order[: rest - sum(extra.values())]:
        extra[group] = min(extra[group] + 1, left[group])
    return extra


def quota(sizes: Mapping[str, int], size: int, minimum: int) -> dict[str, int]:
    """How many to draw per group: the minimum where there are that many, then the rest in proportion."""
    first = {group: min(minimum, count) for group, count in sizes.items()}
    if sum(first.values()) > size:
        raise ValueError(f"a minimum of {minimum} per field over {len(sizes)} fields exceeds the draw's {size}")
    extra = _extra({group: sizes[group] - first[group] for group in sizes}, size - sum(first.values()))
    return {group: first[group] + extra[group] for group in sizes}


def draw(
    candidates: Sequence[Item], groups: Mapping[str, Sequence[str]], size: int, minimum: int, seed: int
) -> list[Item]:
    """The drawn disagreements, by group in the rules file's order; the same seed and candidates give the same."""
    group_of = {name: group for group, names in groups.items() for name in names}
    pools = {group: sorted(item for item in candidates if group_of.get(item.field) == group) for group in groups}
    take = quota({group: len(pool) for group, pool in pools.items()}, size, minimum)
    generator = random.Random(seed)
    return [item for group in groups for item in sorted(generator.sample(pools[group], take[group]))]


def group_counts(drawn: Sequence[Item], groups: Mapping[str, Sequence[str]]) -> dict[str, int]:
    group_of = {name: group for group, names in groups.items() for name in names}
    counts: dict[str, int] = {}
    for item in drawn:
        counts[group_of[item.field]] = counts.get(group_of[item.field], 0) + 1
    return counts


def write_disagreements(
    path: Path, drawn: Sequence[Item], run_id: str, source: str, workbooks: Mapping[str, str]
) -> None:
    hashes = ";".join(f"{name}={sha}" for name, sha in workbooks.items())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writerow({name: csv_safe(name) for name in COLUMNS})
        for item in drawn:
            row = {
                "event_id": item.event_id,
                "run_id": run_id,
                "field": item.field,
                "model_value": item.model,
                "evidence": item.evidence or "",
                "reference_value": item.reference_value or "",
                "reference_mapped": item.reference or "",
                "mark": "",
            }
            row |= {"source": source, "ontology_sha256": hashes}
            writer.writerow({name: csv_safe(value) for name, value in row.items()})
