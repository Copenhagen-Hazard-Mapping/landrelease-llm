# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The gazetteer (P5b, owner, 2026-10-13): districts (ADM2) and provinces (ADM1) from the boundary files, and the
place resolver.

- **Names:** each unit's name property (geoBoundaries `shapeName`) after `names.normalise_name`, exact match only.
  Provinces also match through the rules file's aliases, keyed by the province's ID (`shapeISO`); the aliases apply to
  the place as written and to the province as written. Two provinces sharing a normalised name or alias stop the run.
- **A district's province** comes from the owner's district table (`GAZETTEER_DISTRICTS_FILE`, outside the
  repository; owner, 2026-10-13), keyed by `shapeID` with the district's name. It is authoritative and must name every
  district, with its exact name and an ADM1 ID; otherwise the run refuses. The same table holds each district's
  aliases (common English spellings); an alias that names another district stops the run, while two districts sharing
  their own name are only ambiguous. The spatial assignment (`district_provinces`: the province that holds all of a
  district's interior points, else none) is a diagnostic for the check command and the draft of the table, nothing
  more.
- **Resolution:** a district by name (cap `high`); several, filtered by the province as written (cap `medium`); no
  district but one province by the place or by the province as written alone (level ADM1, cap `high`); otherwise
  `ambiguous`, `no_match` or `not_stated`. Confidence says how certain the match is, the level how precise it is.

Grounding (`not_grounded`) is checked before this, by the extraction. No geometry leaves this module: a resolution
carries the area's ID, name and level. Nothing here reads a reference field.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from landrelease_llm import limits
from landrelease_llm.extraction.geometry import contains, interior_points, rings_of
from landrelease_llm.extraction.names import NameRules, normalise_name
from landrelease_llm.extraction.problems import Problem, refuse_if_any

ADM1, ADM2 = "ADM1", "ADM2"
HIGH, MEDIUM = "high", "medium"
RESOLVED, UNRESOLVED = "resolved", "unresolved"
AMBIGUOUS, NO_MATCH, NOT_STATED = "ambiguous", "no_match", "not_stated"


@dataclass(frozen=True)
class Unit:
    """A boundary unit: `area_id` is the district's `shapeID` or the province's `shapeISO`."""

    area_id: str
    name: str
    level: str
    rings: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Resolution:
    """`area_id`, `area_name`, `area_level` and `province` None when unresolved; `province` None also for a district
    without one. `cap` is the confidence cap, None when unresolved. `candidates`: the districts left when ambiguous."""

    status: str
    reason: str | None = None
    area_id: str | None = None
    area_name: str | None = None
    area_level: str | None = None
    province: str | None = None
    cap: str | None = None
    candidates: int | None = None


def read_district_table(path: Path) -> dict[str, Any]:
    """The owner's district table (`GAZETTEER_DISTRICTS_FILE`), JSON."""
    limits.refuse_large(path, limits.JSON_MAX_BYTES)
    return json.loads(path.read_text(encoding="utf-8"))


def read_units(path: Path, level: str, rules: Mapping[str, Any]) -> list[Unit]:
    """The units of one boundary file; a feature without its ID or name is refused, naming its position."""
    names = rules["gazetteer"]
    id_property = names["adm1_id_property"] if level == ADM1 else names["adm2_id_property"]
    limits.refuse_large(path, limits.GEOJSON_MAX_BYTES)
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    units = []
    for position, feature in enumerate(features):
        properties = feature.get("properties") or {}
        area_id, name = properties.get(id_property), properties.get(names["name_property"])
        if not area_id or not name:
            raise ValueError(f"{path.name}: feature {position} has no {id_property} or {names['name_property']}")
        units.append(Unit(str(area_id), str(name), level, tuple(rings_of(feature["geometry"]))))
    return units


def holders(units: Sequence[Unit], points: np.ndarray) -> list[str | None]:
    """Per (longitude, latitude) row of `points`, the ID of the first unit holding it, None when none does."""
    found: list[str | None] = [None] * len(points)
    for unit in units:
        for index in np.flatnonzero(contains(unit.rings, points)):
            found[index] = found[index] or unit.area_id
    return found


def district_provinces(
    districts: Sequence[Unit], provinces: Sequence[Unit], fractions: Sequence[float]
) -> dict[str, str | None]:
    """Each district's province: the one holding all of its interior points, else None."""
    result: dict[str, str | None] = {}
    for district in districts:
        points = np.array(interior_points(district.rings, fractions))
        holding = [p.area_id for p in provinces if len(points) == len(fractions) and contains(p.rings, points).all()]
        result[district.area_id] = holding[0] if len(holding) == 1 else None
    return result


def alias_problems(provinces: Sequence[Unit], aliases: Mapping[str, Sequence[str]], rules: NameRules) -> list[Problem]:
    """Aliases for an unknown province, a province without an entry, and a name two provinces share."""
    known = {unit.area_id for unit in provinces}
    problems = [Problem("alias_unknown_province", key, "not an ADM1 ID of the boundary file") for key in aliases]
    problems = [p for p in problems if p.subject not in known]
    problems += [Problem("alias_missing", key, "no alias entry") for key in sorted(known - aliases.keys())]
    owners: dict[str, set[str]] = {}
    for unit in provinces:
        for name in (unit.name, *aliases.get(unit.area_id, ())):
            owners.setdefault(normalise_name(name, rules), set()).add(unit.area_id)
    problems += [
        Problem("alias_shared", name, f"names {', '.join(sorted(ids))}") for name, ids in owners.items() if len(ids) > 1
    ]
    return problems


@dataclass(frozen=True)
class Gazetteer:
    districts: Mapping[str, Sequence[Unit]]  # by normalised name
    provinces: Mapping[str, Unit]  # by normalised name or alias
    province_of: Mapping[str, str | None]  # district ID -> province ID
    names: NameRules


def _table_entry_problems(unit: Unit, entry: Mapping[str, Any], known_provinces: set[str]) -> list[Problem]:
    problems = []
    if entry.get("name") != unit.name:
        detail = f"the table says {entry.get('name')!r}, the boundary file {unit.name!r}"
        problems.append(Problem("district_renamed", unit.area_id, detail))
    if entry.get("province") not in known_provinces:
        problems.append(Problem("district_province_unknown", unit.area_id, f"{entry.get('province')!r} is no ADM1 ID"))
    return problems


def _district_alias_problems(districts: Sequence[Unit], table: Mapping[str, Any], rules: NameRules) -> list[Problem]:
    """An alias that names another district, by its name or by an earlier alias."""
    names: dict[str, set[str]] = {}
    for unit in districts:
        names.setdefault(normalise_name(unit.name, rules), set()).add(unit.area_id)
    aliases = (
        (unit.area_id, normalise_name(alias, rules))
        for unit in districts
        for alias in (table.get(unit.area_id) or {}).get("aliases", [])
    )
    owners: dict[str, set[str]] = {}
    problems = []
    for area_id, name in aliases:
        others = (names.get(name, set()) | owners.get(name, set())) - {area_id}
        if others:
            detail = f"alias of {area_id}; also names {', '.join(sorted(others))}"
            problems.append(Problem("district_alias_shared", name, detail))
        owners.setdefault(name, set()).add(area_id)
    return problems


def district_table_problems(
    table: Mapping[str, Any], districts: Sequence[Unit], provinces: Sequence[Unit], rules: NameRules
) -> list[Problem]:
    """The owner's district table against the boundary files: every district once, its name, an ADM1 province, and
    aliases that name no other district."""
    entries, known = table["districts"], {unit.area_id for unit in districts}
    unknown, missing = sorted(entries.keys() - known), sorted(known - entries.keys())
    problems = [Problem("district_unknown", key, "not a district of the boundary file") for key in unknown]
    problems += [Problem("district_missing", key, "not in the owner's table") for key in missing]
    provinces_known = {unit.area_id for unit in provinces}
    for unit in (u for u in districts if u.area_id in entries):
        problems += _table_entry_problems(unit, entries[unit.area_id], provinces_known)
    return problems + _district_alias_problems(districts, entries, rules)


def build_gazetteer(
    districts: Sequence[Unit],
    provinces: Sequence[Unit],
    aliases: Mapping[str, Sequence[str]],
    district_table: Mapping[str, Any],
    rules: NameRules,
) -> Gazetteer:
    """The name indexes, each district's province from the owner's table; refused on any alias or table problem."""
    problems = alias_problems(provinces, aliases, rules)
    refuse_if_any(problems + district_table_problems(district_table, districts, provinces, rules))
    entries = district_table["districts"]
    by_name: dict[str, list[Unit]] = {}
    for unit in districts:
        spellings = (unit.name, *entries[unit.area_id].get("aliases", []))
        for name in dict.fromkeys(normalise_name(spelling, rules) for spelling in spellings):
            by_name.setdefault(name, []).append(unit)
    by_alias = {
        normalise_name(name, rules): unit for unit in provinces for name in (unit.name, *aliases.get(unit.area_id, ()))
    }
    province_of = {unit.area_id: entries[unit.area_id]["province"] for unit in districts}
    return Gazetteer(by_name, by_alias, province_of, rules)


def _province(gazetteer: Gazetteer, text: str | None) -> Unit | None:
    return gazetteer.provinces.get(normalise_name(text, gazetteer.names)) if text else None


def _district(gazetteer: Gazetteer, unit: Unit, cap: str) -> Resolution:
    province = gazetteer.province_of.get(unit.area_id)
    return Resolution(RESOLVED, None, unit.area_id, unit.name, ADM2, province, cap)


def _province_resolution(unit: Unit) -> Resolution:
    return Resolution(RESOLVED, None, unit.area_id, unit.name, ADM1, unit.area_id, HIGH)


def _among(gazetteer: Gazetteer, candidates: Sequence[Unit], province_text: str | None) -> Resolution:
    """Several districts by name: the one in the province as written, else `ambiguous`."""
    province = _province(gazetteer, province_text)
    kept = [u for u in candidates if province and gazetteer.province_of.get(u.area_id) == province.area_id]
    if len(kept) == 1:
        return _district(gazetteer, kept[0], MEDIUM)
    return Resolution(UNRESOLVED, AMBIGUOUS, candidates=len(kept) or len(candidates))


def known_place(gazetteer: Gazetteer, text: str) -> bool:
    """A place as written that names a district or a province."""
    return (
        bool(gazetteer.districts.get(normalise_name(text, gazetteer.names))) or _province(gazetteer, text) is not None
    )


def known_province(gazetteer: Gazetteer, text: str) -> bool:
    return _province(gazetteer, text) is not None


def resolve(gazetteer: Gazetteer, place: str | None, province_text: str | None) -> Resolution:
    """The place as written and the province as written, resolved to a district or a province, or a reason."""
    candidates = gazetteer.districts.get(normalise_name(place, gazetteer.names), []) if place else []
    if len(candidates) == 1:
        return _district(gazetteer, candidates[0], HIGH)
    if candidates:
        return _among(gazetteer, candidates, province_text)
    province = _province(gazetteer, place) or _province(gazetteer, province_text)
    if province is not None:
        return _province_resolution(province)
    reason = NOT_STATED if not place and not province_text else NO_MATCH
    return Resolution(UNRESOLVED, reason)
