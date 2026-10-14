# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A run's files (P5b, owner, 2026-10-13), written outside the repository, one directory per run.

- `replies.jsonl` and `evidence.jsonl`: one line per record as it comes, so a stop loses at most the record in
  progress. The evidence line holds per field the final value, its reason, the evidence and its offsets, the numbers
  found, the model's level, the cap and the final confidence; both concept IDs and the label; the place and the event
  class.
- `extraction.csv` and `areas.json` are written from the evidence lines at the end of a run, a resumed one included:
  the last line per record, among the records `replies.jsonl` holds.
- **No geometry and no coordinate** in any file: an area is its ID, name and level.
- **Every file carries the attribution and every workbook's SHA-256:** keys in the JSON files and on every line of the
  JSON-lines files; the `source` and `ontology_sha256` (`file=hash` pairs joined by `;`) columns in the CSV.

A failed record keeps its row, with `status` `failed` (owner, 2026-10-14): concepts `unresolved`, `legacy_ordnance`
`unclear`, counts empty, the place unresolved without a place reason. Nothing here calls the model or checks a value.
"""

import csv
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from landrelease_llm.extraction.checks import LEGACY, UNCLEAR, Extraction, FieldValue
from landrelease_llm.extraction.gazetteer import UNRESOLVED
from landrelease_llm.extraction.schema import CONCEPT_FIELDS, COUNT_FIELDS
from landrelease_llm.extraction.schema import UNRESOLVED as UNRESOLVED_VALUE

MANIFEST, REPLIES, EVIDENCE, EXTRACTION, AREAS = (
    "manifest.json",
    "replies.jsonl",
    "evidence.jsonl",
    "extraction.csv",
    "areas.json",
)
EXTRACTED, FAILED = "extracted", "failed"
PLACE_COLUMNS = ("place_status", "place_reason", "area_id", "area_name", "area_level", "province")
VALUE_FIELDS = (*CONCEPT_FIELDS, LEGACY, *COUNT_FIELDS)  # the fields with a confidence of their own
COLUMNS = (
    "event_id",
    "run_id",
    "status",
    *CONCEPT_FIELDS,
    *(f"{name}_stable_id" for name in CONCEPT_FIELDS),
    *(f"{name}_label" for name in CONCEPT_FIELDS),
    LEGACY,
    *COUNT_FIELDS,
    "event_class",
    *PLACE_COLUMNS,
    *(f"{name}_confidence" for name in (*VALUE_FIELDS, "event_class", "place")),
    "source",
    "ontology_sha256",
)


def stamped(line: Mapping[str, Any], source: str, workbooks: Mapping[str, str]) -> dict[str, Any]:
    """`line` with the attribution and every workbook's SHA-256."""
    return {**line, "source": source, "workbooks": dict(workbooks)}


def append_line(path: Path, line: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _field(name: str, value: FieldValue) -> dict[str, Any]:
    """One field's entry; counts add the numbers found, concept fields both IDs and the label."""
    line: dict[str, Any] = {
        "value": value.value,
        "reason": value.reason,
        "evidence": value.evidence,
        "start": value.span[0] if value.span else None,
        "end": value.span[1] if value.span else None,
    }
    if name in COUNT_FIELDS:
        line["numbers"] = list(value.numbers) if value.numbers is not None else None
    line |= {"model_confidence": value.model_confidence, "cap": value.cap, "confidence": value.confidence}
    if name in CONCEPT_FIELDS:
        node = value.node
        line |= {
            "interim_id": node.interim_id if node else None,
            "stable_id": node.stable_id if node else None,
            "label": node.label if node else None,
        }
    return line


def evidence_line(event_id: str, run_id: str, extraction: Extraction) -> dict[str, Any]:
    place = extraction.place
    return {
        "event_id": event_id,
        "run_id": run_id,
        "status": EXTRACTED,
        "error": None,
        "fields": {name: _field(name, value) for name, value in extraction.fields.items()},
        "place": {key: getattr(place, key) for key in place.__dataclass_fields__},
        "event_class": extraction.event_class,
        "event_class_confidence": extraction.event_class_confidence,
    }


def failed_line(event_id: str, run_id: str, error: str) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "run_id": run_id,
        "status": FAILED,
        "error": error,
        "fields": {},
        "place": {"status": UNRESOLVED, "reason": None},
        "event_class": None,
        "event_class_confidence": None,
    }


def final_lines(run_dir: Path) -> list[dict[str, Any]]:
    """The last evidence line per record that `replies.jsonl` holds, in the replies' order."""
    replied = list(dict.fromkeys(line["event_id"] for line in read_lines(run_dir / REPLIES)))
    latest = {line["event_id"]: line for line in read_lines(run_dir / EVIDENCE)}
    return [latest[event_id] for event_id in replied if event_id in latest]


def _cell(value: object) -> object:
    return "" if value is None else value


def _concept_cells(fields: Mapping[str, Any]) -> dict[str, object]:
    cells: dict[str, object] = {}
    for name in CONCEPT_FIELDS:
        entry = fields.get(name) or {}
        cells[name] = entry.get("interim_id") or UNRESOLVED_VALUE
        cells[f"{name}_stable_id"] = _cell(entry.get("stable_id"))
        cells[f"{name}_label"] = _cell(entry.get("label"))
    return cells


def csv_row(line: Mapping[str, Any], workbooks: Mapping[str, str], source: str) -> dict[str, object]:
    fields, place = line["fields"], line["place"]
    row: dict[str, object] = {"event_id": line["event_id"], "run_id": line["run_id"], "status": line["status"]}
    row |= _concept_cells(fields)
    row[LEGACY] = (fields.get(LEGACY) or {}).get("value") or UNCLEAR
    row |= {name: _cell((fields.get(name) or {}).get("value")) for name in COUNT_FIELDS}
    row["event_class"] = _cell(line["event_class"])
    row |= {column: _cell(place.get(column.removeprefix("place_"))) for column in PLACE_COLUMNS}
    row |= {f"{name}_confidence": _cell((fields.get(name) or {}).get("confidence")) for name in VALUE_FIELDS}
    row["event_class_confidence"] = _cell(line["event_class_confidence"])
    row["place_confidence"] = _cell(place.get("confidence"))
    row |= {"source": source, "ontology_sha256": ";".join(f"{name}={sha}" for name, sha in workbooks.items())}
    return row


def write_extraction_csv(
    path: Path, lines: Iterable[Mapping[str, Any]], workbooks: Mapping[str, str], source: str
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for line in lines:
            writer.writerow(csv_row(line, workbooks, source))


def areas(lines: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each area the run resolved to, by ID, with its name, level, province and number of records."""
    resolved = [line["place"] for line in lines if line["place"]["status"] != UNRESOLVED]
    counts = Counter(place["area_id"] for place in resolved)
    first = {place["area_id"]: place for place in reversed(resolved)}
    return [
        {
            "area_id": area_id,
            "name": first[area_id]["area_name"],
            "level": first[area_id]["area_level"],
            "province": first[area_id]["province"],
            "records": counts[area_id],
        }
        for area_id in sorted(counts)
    ]
