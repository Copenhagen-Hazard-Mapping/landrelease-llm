# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The AOAV point layers for LandRelease (P6, handover): from one complete extraction run and the corpus it read.

- **Gates:** the run is `complete` with no failed record; the corpus file's SHA-256 is the one the manifest records;
  every row of `extraction.csv` names a corpus record and belongs to the run. Every problem is listed, then refused.
- **Classes**, high confidence only, from the owner's classes file (`EXPORT_CLASSES_FILE`): the five classes' fields
  and values. No ontology ID is written here; IDs reach the code only at runtime (repository rule).
- **Points:** records are grouped by their corpus point, compared exactly as stored. AOAV places every record at a
  town centroid, so a point is a town with reported incidents, never an incident location.
- **Layers:** `aoav_mine` (one feature per point holding a relevant incident, its class by precedence) and the
  control `aoav_any` (every point). Properties are class, count and dates only: nothing quotes a record.
"""

import csv
import json
import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from landrelease_llm import limits
from landrelease_llm.extraction.corpus import id_problems
from landrelease_llm.extraction.problems import Problem, refuse_if_any
from landrelease_llm.extraction.setup import sha256_file
from landrelease_llm.handover import geojson

logger = logging.getLogger("landrelease_llm.handover.aoav")

__all__ = ["ClassRule", "ExportInputs", "classes_of", "export", "read_classes", "sha256_file"]

CLASS_PRECEDENCE = ("landmine", "erw", "victim_operated_ied", "victim_activated", "legacy_ordnance")
FIELDS = ("weapon_type", "activation", "event_class", "legacy_ordnance")
CONFIDENCE = "high"
CONTROL_CLASS = "any"
MINE_LAYER = "aoav_mine"
CONTROL_LAYER = "aoav_any"
SCHEMA = "landrelease-llm/aoav-layer/1"
TERMS = (
    "Source: Action on Armed Violence (AOAV), explosive violence data, published by AOAV under CC BY (CHM, "
    "2026-11-16). Outputs for internal use until CHM decides on sharing. "
    "Points are town centroids, not incident locations."
)
ID_FIELD = "event_id"
DATE_FIELD = "event_date"
PRECISION_FIELD = "locationPrecision"
MANIFEST = "manifest.json"
EXTRACTION = "extraction.csv"

Point = tuple[float, float]


@dataclass(frozen=True)
class ClassRule:
    field: str
    values: frozenset[str]


@dataclass(frozen=True)
class ExportInputs:
    run_dir: Path
    corpus: Path
    classes_file: Path
    layer_dir: Path
    precision: tuple[str, ...]
    code_revision: str


@dataclass(frozen=True)
class Located:
    """A corpus record's point, date and location precision: all the export reads of it."""

    point: Point
    date: str
    precision: str


# --------------------------------------------------------------------------- classes


def read_classes(path: Path) -> dict[str, ClassRule]:
    """The five class rules from the owner's classes file, in precedence order; refused unless exactly the five."""
    limits.refuse_large(path, limits.JSON_MAX_BYTES)
    content = json.loads(path.read_text(encoding="utf-8"))
    table = content.get("classes") if isinstance(content, dict) else None
    if not isinstance(table, dict):
        refuse_if_any([Problem("class_table", "classes", "the file has no `classes` object")])
    problems = [Problem("class_missing", n, "not in the classes file") for n in CLASS_PRECEDENCE if n not in table]
    problems += [Problem("class_unknown", n, "not one of the five classes") for n in table if n not in CLASS_PRECEDENCE]
    for name in (n for n in CLASS_PRECEDENCE if n in table):
        problems += _rule_problems(name, table[name])
    refuse_if_any(problems)
    return {name: ClassRule(table[name]["field"], frozenset(table[name]["values"])) for name in CLASS_PRECEDENCE}


def _rule_problems(name: str, rule: object) -> list[Problem]:
    if not isinstance(rule, dict):
        return [Problem("class_rule", name, "not an object with `field` and `values`")]
    problems = []
    if rule.get("field") not in FIELDS:
        problems.append(Problem("class_field", name, f"field {rule.get('field')!r} is not one of {', '.join(FIELDS)}"))
    values = rule.get("values")
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
        problems.append(Problem("class_values", name, "`values` must be a non-empty list of text"))
    return problems


def classes_of(row: Mapping[str, str], rules: Mapping[str, ClassRule]) -> set[str]:
    """The classes a row of `extraction.csv` is in: the field holds a rule's value, at high confidence."""
    return {
        name
        for name, rule in rules.items()
        if row.get(rule.field) in rule.values and row.get(f"{rule.field}_confidence") == CONFIDENCE
    }


def _below_high(rows: Iterable[Mapping[str, str]], rules: Mapping[str, ClassRule]) -> dict[str, int]:
    """Per field, the rows holding a rule's value at a confidence below high: not counted in any class."""
    values: dict[str, set[str]] = {field: set() for field in FIELDS}
    for rule in rules.values():
        values[rule.field] |= rule.values
    counts = dict.fromkeys(FIELDS, 0)
    for row in rows:
        for field in FIELDS:
            counts[field] += row.get(field) in values[field] and row.get(f"{field}_confidence") != CONFIDENCE
    return counts


# --------------------------------------------------------------------------- inputs and gates


def _identifier(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _read_corpus(path: Path) -> tuple[dict[str, Located], list[Problem]]:
    """Each record's point, date and precision by ID, and what makes the corpus unusable, as counts."""
    limits.refuse_large(path, limits.GEOJSON_MAX_BYTES)
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    properties = [feature.get("properties") or {} for feature in features]
    ids = [_identifier(p.get(ID_FIELD)) for p in properties]
    problems = id_problems(ids, ID_FIELD)
    located: dict[str, Located] = {}
    not_points = bad_dates = 0
    for event_id, p, feature in zip(ids, properties, features, strict=True):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            not_points += 1
            continue
        if not _is_date(p.get(DATE_FIELD)):
            bad_dates += 1
            continue
        longitude, latitude = geometry["coordinates"][:2]
        point = (float(longitude), float(latitude))
        located[str(event_id)] = Located(point, p[DATE_FIELD], str(p.get(PRECISION_FIELD)))
    if not_points:
        problems.append(Problem("corpus_geometry", "geometry", f"{not_points} record(s) without a Point"))
    if bad_dates:
        problems.append(Problem("corpus_date", DATE_FIELD, f"{bad_dates} record(s) without an ISO date"))
    return located, problems


def _is_date(value: object) -> bool:
    try:
        return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _run_problems(manifest: Mapping[str, Any], corpus_sha256: str) -> list[Problem]:
    problems = []
    if manifest.get("status") != "complete":
        problems.append(Problem("run_not_complete", "status", f"{manifest.get('status')!r}, not 'complete'"))
    failed = (manifest.get("counts") or {}).get("failed")
    if failed != 0:
        problems.append(Problem("run_failed_records", "counts.failed", str(failed)))
    recorded = (manifest.get("inputs") or {}).get("corpus")
    if recorded != corpus_sha256:
        detail = f"the manifest records {recorded}, the corpus file has {corpus_sha256}"
        problems.append(Problem("corpus_hash", "inputs.corpus", detail))
    return problems


def _join_problems(rows: Sequence[Mapping[str, str]], located: Mapping[str, Located], run_id: object) -> list[Problem]:
    problems = []
    missing = sum(1 for row in rows if row.get(ID_FIELD) not in located)
    if missing:
        problems.append(Problem("join_missing", ID_FIELD, f"{missing} row(s) name no usable corpus record"))
    other = sum(1 for row in rows if row.get("run_id") != run_id)
    if other:
        problems.append(Problem("join_run", "run_id", f"{other} row(s) of another run"))
    return problems


# --------------------------------------------------------------------------- points and layers

Incident = tuple[Point, str, frozenset[str]]  # point, date, the record's classes (none in the control layer)


def _features(incidents: Iterable[Incident]) -> list[dict[str, Any]]:
    """One feature per point; its class the first by precedence among its records', `any` when they hold none."""
    by_point: dict[Point, list[tuple[str, frozenset[str]]]] = defaultdict(list)
    for point, day, names in incidents:
        by_point[point].append((day, names))
    features = []
    for point, held in by_point.items():
        dates = [day for day, _ in held]
        names = frozenset().union(*(n for _, n in held))
        mine_class = next((n for n in CLASS_PRECEDENCE if n in names), CONTROL_CLASS)
        properties = {
            "mine_class": mine_class,
            "n_incidents": len(held),
            "first_date": min(dates),
            "last_date": max(dates),
        }
        geometry = {"type": "Point", "coordinates": [point[0], point[1]]}
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    features.sort(key=lambda f: (f["properties"]["first_date"], *f["geometry"]["coordinates"]))
    return features


def _mine_incidents(
    rows: Iterable[Mapping[str, str]], located: Mapping[str, Located], rules: Mapping[str, ClassRule]
) -> list[Incident]:
    """The rows in at least one class, each one incident with its classes."""
    incidents = []
    for row in rows:
        names = frozenset(classes_of(row, rules))
        if names:
            record = located[row[ID_FIELD]]
            incidents.append((record.point, record.date, names))
    return incidents


def _control_incidents(rows: Iterable[Mapping[str, str]], located: Mapping[str, Located]) -> list[Incident]:
    """Every row, one incident each, with no class."""
    return [(located[row[ID_FIELD]].point, located[row[ID_FIELD]].date, frozenset()) for row in rows]


def _collection(name: str, features: list[dict[str, Any]], common: Mapping[str, Any], source: object) -> dict[str, Any]:
    metadata = {
        "schema": SCHEMA,
        "layer": name,
        **common,
        "n_points": len(features),
        "n_incidents": sum(f["properties"]["n_incidents"] for f in features),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "terms": TERMS,
    }
    return {"type": "FeatureCollection", "features": features, "metadata": metadata}


# --------------------------------------------------------------------------- the export


@dataclass(frozen=True)
class Gated:
    """What the gates passed: the class rules, the manifest, the corpus hash, the located records and the rows."""

    rules: dict[str, ClassRule]
    manifest: dict[str, Any]
    corpus_sha256: str
    located: dict[str, Located]
    rows: list[dict[str, str]]


def _gated(inputs: ExportInputs) -> Gated:
    """Read every input and pass the gates; refused with every problem listed."""
    rules = read_classes(inputs.classes_file)
    manifest = json.loads((inputs.run_dir / MANIFEST).read_text(encoding="utf-8"))
    corpus_sha256 = sha256_file(inputs.corpus, limits.GEOJSON_MAX_BYTES)
    located, problems = _read_corpus(inputs.corpus)
    rows = _read_rows(inputs.run_dir / EXTRACTION)
    problems += _run_problems(manifest, corpus_sha256) + _join_problems(rows, located, manifest.get("run_id"))
    if not inputs.precision:
        problems.append(Problem("precision_missing", "--precision", "no location precision is allowed"))
    refuse_if_any(problems)
    return Gated(rules, manifest, corpus_sha256, located, rows)


def _common(inputs: ExportInputs, gated: Gated, kept: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """The metadata both layers share."""
    return {
        "extraction_run_id": gated.manifest["run_id"],
        "extraction_code_revision": gated.manifest.get("code_revision"),
        "corpus_sha256": gated.corpus_sha256,
        "export_code_revision": inputs.code_revision,
        "precision_allow_list": sorted(set(inputs.precision)),
        "confidence": CONFIDENCE,
        "class_rules": {n: {"field": r.field, "values": sorted(r.values)} for n, r in gated.rules.items()},
        "class_precedence": list(CLASS_PRECEDENCE),
        "n_records_in": len(gated.rows),
        "n_records_dropped_precision": len(gated.rows) - len(kept),
        "n_records_kept": len(kept),
        "n_records_below_high": _below_high(kept, gated.rules),
    }


def export(inputs: ExportInputs) -> list[Path]:
    """Write both layers into `inputs.layer_dir`; refused, writing nothing, when a gate fails."""
    gated = _gated(inputs)
    allowed = set(inputs.precision)
    kept = [row for row in gated.rows if gated.located[row[ID_FIELD]].precision in allowed]
    common, source = _common(inputs, gated, kept), gated.manifest.get("source")
    mine = _features(_mine_incidents(kept, gated.located, gated.rules))
    control = _features(_control_incidents(kept, gated.located))
    layers = {
        MINE_LAYER: _collection(MINE_LAYER, mine, common, source),
        CONTROL_LAYER: _collection(CONTROL_LAYER, control, common, source),
    }
    dropped = len(gated.rows) - len(kept)
    logger.info("records: %d in, %d dropped on precision, %d kept", len(gated.rows), dropped, len(kept))
    for name, layer in layers.items():
        counts = layer["metadata"]["n_points"], layer["metadata"]["n_incidents"]
        logger.info("%s: %d point(s), %d incident(s)", name, *counts)
    return geojson.write_layers(inputs.layer_dir, layers)
