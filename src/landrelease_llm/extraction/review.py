# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's two review files in a run directory (P5b, owner, 2026-10-14), written by `evaluate`.

- `review.csv`: every record whose `legacy_ordnance` reference is `no` and the model's `yes`, and every wrong
  perpetrator after the equivalences; per row the event ID, the strata holding it, the field, the reference and the
  model as shown, the final confidence, the reference weapon type's stable IDs and the model's quoted evidence.
- `no_match_places.csv`: each place or province as the model wrote it that names nothing in the gazetteer (a place no
  district or province, a province no province), with the number of records.

Both carry the attribution and every workbook's SHA-256. They hold the evidence the run already holds, and are for
the owner only: nothing here logs or returns their contents, only how many rows were written.
"""

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from landrelease_llm.extraction.checks import LEGACY, PLACE, PROVINCE
from landrelease_llm.extraction.gazetteer import Gazetteer, known_place, known_province
from landrelease_llm.extraction.outputs import EXTRACTED
from landrelease_llm.extraction.scoring import WRONG, Item
from landrelease_llm.safe_text import csv_safe

REVIEW, NO_MATCH_PLACES = "review.csv", "no_match_places.csv"
REVIEW_COLUMNS = (
    "event_id",
    "stratum",
    "field",
    "reference",
    "model",
    "confidence",
    "reference_weapon_type",
    "evidence",
)
NO_MATCH_COLUMNS = ("field", "as_written", "count")
ATTRIBUTION = ("source", "ontology_sha256")
PERPETRATOR = "perpetrator"


def for_review(item: Item) -> bool:
    """`legacy_ordnance` `no` answered `yes`, or a wrong perpetrator."""
    if item.field == LEGACY:
        return item.reference == "no" and item.model == "yes"
    return item.field == PERPETRATOR and item.outcome == WRONG


def _write(
    path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]], source: str, workbooks: Mapping
) -> int:
    hashes = ";".join(f"{name}={sha}" for name, sha in workbooks.items())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*columns, *ATTRIBUTION))
        writer.writerow({name: csv_safe(name) for name in writer.fieldnames})
        for row in rows:
            cells = {**row, "source": source, "ontology_sha256": hashes}
            writer.writerow({name: csv_safe(value) for name, value in cells.items()})
    return len(rows)


def write_review(
    path: Path,
    items: Sequence[Item],
    strata: Mapping[str, Sequence[str]],
    weapons: Mapping[str, str],
    attribution: tuple[str, Mapping[str, str]],
) -> int:
    """`review.csv` from the run's items in order; `weapons`: event ID -> the reference weapon type's stable IDs."""
    rows = [
        {
            "event_id": item.event_id,
            "stratum": "; ".join(name for name, ids in strata.items() if item.event_id in ids),
            "field": item.field,
            "reference": item.reference,
            "model": item.model,
            "confidence": item.confidence or "",
            "reference_weapon_type": weapons[item.event_id],
            "evidence": item.evidence or "",
        }
        for item in items
        if for_review(item)
    ]
    return _write(path, REVIEW_COLUMNS, rows, *attribution)


def _written(line: Mapping[str, Any], name: str) -> str | None:
    return ((line.get("fields") or {}).get(name) or {}).get("value")


def no_match_counts(lines: Sequence[Mapping[str, Any]], gazetteer: Gazetteer) -> Counter[tuple[str, str]]:
    """(field, text as written) -> records, over the extracted records, for the texts that name nothing."""
    found: Counter[tuple[str, str]] = Counter()
    for line in (line for line in lines if line["status"] == EXTRACTED):
        place, province = _written(line, PLACE), _written(line, PROVINCE)
        found.update([(PLACE, place)] if place and not known_place(gazetteer, place) else [])
        found.update([(PROVINCE, province)] if province and not known_province(gazetteer, province) else [])
    return found


def write_no_match_places(
    path: Path, counts: Counter[tuple[str, str]], attribution: tuple[str, Mapping[str, str]]
) -> int:
    """Most records first, then by field and text."""
    ordered = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    rows = [{"field": name, "as_written": text, "count": count} for (name, text), count in ordered]
    return _write(path, NO_MATCH_COLUMNS, rows, *attribution)
