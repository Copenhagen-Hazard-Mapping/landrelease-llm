# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A made-up extraction run for the AOAV layer export: eight invented records on four invented points, the run's
`manifest.json` and `extraction.csv` to match, and a classes file with invented IDs. Nothing here is real data.

| record | point | precision | what the run says | class |
|---|---|---|---|---|
| r1 | P1 | city-centroid | weapon `x-event:mineThing`, high | landmine |
| r2 | P1 | city-centroid | legacy ordnance `yes`, high | legacy_ordnance |
| r3 | P2 | city-centroid | event class `victim_activated`, high | victim_activated |
| r4 | P2 | city-centroid | activation `x-event:victimOperatedThing`, high | victim_operated_ied |
| r5 | P3 | city-centroid | weapon `x-event:leftoverThing`, medium | none (below high) |
| r6 | P3 | city-centroid | event class `use`, high | none |
| r7 | P4 | admin1 | weapon `x-event:leftoverThing`, high | dropped on precision |
| r8 | P3 | city-centroid | legacy ordnance `yes`, medium | none (below high) |
"""

import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

RUN_ID = "20990101T000000Z-abc1234"
SOURCE = "Source: a made-up source"
P1 = (44.123456789012345, 35.98765432101234)
P2 = (45.5, 36.25)
P3 = (46.125, 37.0)
P4 = (47.0, 38.0)

CLASSES: dict[str, Any] = {
    "about": "made-up class table for the tests",
    "classes": {
        "landmine": {"field": "weapon_type", "values": ["x-event:mineThing", "x-event:otherMineThing"]},
        "erw": {"field": "weapon_type", "values": ["x-event:leftoverThing"]},
        "victim_operated_ied": {"field": "activation", "values": ["x-event:victimOperatedThing"]},
        "victim_activated": {"field": "event_class", "values": ["victim_activated"]},
        "legacy_ordnance": {"field": "legacy_ordnance", "values": ["yes"]},
    },
}

FIELDS = ("weapon_type", "activation", "event_class", "legacy_ordnance")
COLUMNS = ["event_id", "run_id", "status", *FIELDS, *(f"{f}_confidence" for f in FIELDS), "source"]

# event_id, point, precision, date, the run's values as {field: (value, confidence)}
RECORDS: list[tuple[str, tuple[float, float], str, str, dict[str, tuple[str, str]]]] = [
    ("r1", P1, "city-centroid", "2020-01-05", {"weapon_type": ("x-event:mineThing", "high")}),
    ("r2", P1, "city-centroid", "2019-03-01", {"legacy_ordnance": ("yes", "high")}),
    ("r3", P2, "city-centroid", "2021-06-01", {"event_class": ("victim_activated", "high")}),
    ("r4", P2, "city-centroid", "2021-02-01", {"activation": ("x-event:victimOperatedThing", "high")}),
    ("r5", P3, "city-centroid", "2018-07-07", {"weapon_type": ("x-event:leftoverThing", "medium")}),
    ("r6", P3, "city-centroid", "2022-12-31", {"event_class": ("use", "high")}),
    ("r7", P4, "admin1", "2017-01-01", {"weapon_type": ("x-event:leftoverThing", "high")}),
    ("r8", P3, "city-centroid", "2016-05-05", {"legacy_ordnance": ("yes", "medium")}),
]


def corpus_feature(event_id: object, point: tuple[float, float], precision: str, date: str) -> dict[str, Any]:
    properties = {
        "event_id": event_id,
        "event_date": date,
        "locationPrecision": precision,
        "eventDescription": "Made-up text that must never reach a layer.",
        "locationDescription": "Made-up place text.",
        "civiliansKilled": 1,
    }
    return {"type": "Feature", "properties": properties, "geometry": {"type": "Point", "coordinates": list(point)}}


def csv_row(event_id: str, values: Mapping[str, tuple[str, str]], run_id: str = RUN_ID) -> dict[str, str]:
    row = {"event_id": event_id, "run_id": run_id, "status": "extracted", "source": SOURCE}
    for field in FIELDS:
        value, confidence = values.get(field, ("", ""))
        row |= {field: value, f"{field}_confidence": confidence}
    return row


def write_corpus(path: Path, features: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return path


def write_rows(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_manifest(run_dir: Path, corpus_sha256: str, **changes: Any) -> Path:
    manifest = {
        "run_id": RUN_ID,
        "code_revision": "abc1234",
        "status": "complete",
        "inputs": {"corpus": corpus_sha256},
        "counts": {"extracted": len(RECORDS), "failed": 0},
        "source": SOURCE,
    } | changes
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def write_classes(path: Path, classes: Mapping[str, Any] = CLASSES) -> Path:
    path.write_text(json.dumps(classes), encoding="utf-8")
    return path


def scene(root: Path) -> dict[str, Path]:
    """The run directory, corpus, classes file and an empty layer directory, all under `root`."""
    run_dir = root / "runs" / RUN_ID
    run_dir.mkdir(parents=True)
    corpus = write_corpus(root / "corpus.geojson", [corpus_feature(i, p, pr, d) for i, p, pr, d, _ in RECORDS])
    write_rows(run_dir / "extraction.csv", [csv_row(i, v) for i, _, _, _, v in RECORDS])
    write_manifest(run_dir, hashlib.sha256(corpus.read_bytes()).hexdigest())
    layers = root / "layers"
    layers.mkdir()
    return {"run_dir": run_dir, "corpus": corpus, "classes": write_classes(root / "classes.json"), "layers": layers}
