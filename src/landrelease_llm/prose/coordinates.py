# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A deterministic coordinate parser: coordinates as written, as parsed, and whether they are valid.

Reads degrees-minutes-seconds (`°` `'` `"`, `′` `″`, typographic `’` `”`, or a space between degrees and
minutes as in the REMOVED report), degrees with decimal minutes, and decimal degrees; a value ends in a
hemisphere letter or carries a label (`Lat:` / `Long:`). In running prose a bare number followed by a
letter is no coordinate: a value needs a degree or minute sign, or a label. A latitude followed closely by
a longitude is one point, its text spanning both as written.

Invalid values are flagged with their reasons and kept, never dropped (mission, principle 4): minutes or
seconds of 60 or more, a missing seconds sign, degrees out of range, a hemisphere that does not fit the
label, a missing partner, a point outside the country's box. The box is a parameter per country
(`rules/coordinates.json`), never a constant here. Plausibility across the points of one entry, against
the named place, is P5's, with the gazetteer (`specs/roadmap.md`).

Deliberately not here: storing (P5 stores in `rag.extraction`), MGRS or UTM.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any

_VALUE = re.compile(
    r"(?:(?P<label>Lat|Latitude|Long|Lon|Longitude)\s*[:.]?\s*)?"
    r"(?P<deg>\d{1,3}(?:\.\d+)?)\s*(?P<degsign>[°º])?\s*"
    r"(?:(?P<min>\d{1,2}(?:\.\d+)?)\s*(?P<minsign>['’′])\s*"
    r"(?:(?P<sec>\d{1,2}(?:\.\d+)?)\s*(?P<secsign>[\"”″])?)?)?"
    r"\s*(?P<hemi>[NSEW](?![A-Za-z]))?"
)
_PAIR_GAP = 40  # characters allowed between a latitude and its longitude


@dataclass(frozen=True)
class Coordinate:
    text: str
    start: int
    end: int
    latitude: float | None
    longitude: float | None
    valid: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class _Value:
    axis: str
    start: int
    end: int
    degrees: float
    reasons: tuple[str, ...]


def load_country_box(country: str) -> dict[str, Any]:
    """The bounding box of `country` from the committed rules, with its code under `country`."""
    raw = resources.files("landrelease_llm.prose").joinpath("rules", "coordinates.json").read_text(encoding="utf-8")
    return {"country": country, **json.loads(raw)["countries"][country]}


def _axis(m: re.Match[str]) -> str | None:
    label, hemi = m.group("label"), m.group("hemi")
    if label:
        return "latitude" if label.startswith("Lat") else "longitude"
    if hemi:
        return "latitude" if hemi in "NS" else "longitude"
    return None


def _reasons(m: re.Match[str], axis: str) -> list[str]:
    found = []
    if m.group("min") and float(m.group("min")) >= 60:
        found.append("minutes >= 60")
    if m.group("sec") and float(m.group("sec")) >= 60:
        found.append("seconds >= 60")
    if m.group("sec") and not m.group("secsign"):
        found.append("seconds sign missing")
    if float(m.group("deg")) > (90 if axis == "latitude" else 180):
        found.append("out of range")
    hemi = m.group("hemi")
    if m.group("label") and hemi and (hemi in "NS") != (axis == "latitude"):
        found.append("hemisphere does not fit the label")
    return [f"{axis}: {reason}" for reason in found]


def _value(m: re.Match[str]) -> _Value | None:
    """A value, or None when the match is no coordinate (no sign and no label, or no axis)."""
    if not (m.group("label") or m.group("degsign") or m.group("minsign")) or not (m.group("hemi") or m.group("label")):
        return None
    axis = _axis(m)
    if axis is None:
        return None
    degrees = float(m.group("deg")) + float(m.group("min") or 0) / 60 + float(m.group("sec") or 0) / 3600
    if m.group("hemi") in ("S", "W"):
        degrees = -degrees
    end = m.end() - (len(m.group(0)) - len(m.group(0).rstrip()))
    return _Value(axis, m.start(), end, degrees, tuple(_reasons(m, axis)))


def _values(text: str) -> list[_Value]:
    found, position = [], 0
    while (m := _VALUE.search(text, position)) is not None:
        value = _value(m) if m.group(0).strip() else None
        position = m.end() if value else m.start() + 1
        if value:
            found.append(value)
    return found


def _point(text: str, lat: _Value | None, lon: _Value | None, box: Mapping[str, Any]) -> Coordinate:
    parts = [v for v in (lat, lon) if v is not None]
    reasons = [r for v in parts for r in v.reasons]
    if lat is None or lon is None:
        reasons.append("latitude missing" if lat is None else "longitude missing")
    elif not (box["min_lat"] <= lat.degrees <= box["max_lat"] and box["min_lon"] <= lon.degrees <= box["max_lon"]):
        reasons.append(f"outside {box['country']}")
    start, end = parts[0].start, parts[-1].end
    return Coordinate(
        text[start:end],
        start,
        end,
        lat.degrees if lat else None,
        lon.degrees if lon else None,
        not reasons,
        tuple(reasons),
    )


def find_coordinates(text: str, box: Mapping[str, Any]) -> list[Coordinate]:
    """Every coordinate in `text`, in order: a latitude and the longitude right after it make one point."""
    values, points, i = _values(text), [], 0
    while i < len(values):
        current, following = values[i], values[i + 1] if i + 1 < len(values) else None
        paired = (
            current.axis == "latitude"
            and following is not None
            and following.axis == "longitude"
            and following.start - current.end <= _PAIR_GAP
        )
        if paired:
            points.append(_point(text, current, following, box))
            i += 2
        else:
            lat, lon = (current, None) if current.axis == "latitude" else (None, current)
            points.append(_point(text, lat, lon, box))
            i += 1
    return points
