# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Point in polygon and a district's interior points (P5b, owner, 2026-10-13), numpy only.

A polygon is its rings, each an (n, 2) array of longitude and latitude; a MultiPolygon is the rings of all its parts.
A point is inside when a ray to the east crosses the rings an odd number of times (even-odd rule), so holes count.
An edge is crossed when one end lies on or below the point's latitude and the other above it (half-open), so a ray
through a vertex is counted once.

Interior points: on the horizontal lines at given fractions of the polygon's height (the latitude span of all its
parts), the midpoint of the widest stretch inside it. Not vertices: they lie on or near a border, where the test can
give either answer. Planar arithmetic on degrees; no projection, no area, no distance.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

POLYGON, MULTIPOLYGON = "Polygon", "MultiPolygon"


def rings_of(geometry: Mapping[str, Any]) -> list[np.ndarray]:
    """The rings of a GeoJSON Polygon or MultiPolygon; any other type is refused."""
    kind, coordinates = geometry.get("type"), geometry.get("coordinates")
    if kind == POLYGON:
        polygons = [coordinates]
    elif kind == MULTIPOLYGON:
        polygons = coordinates
    else:
        raise ValueError(f"geometry type {kind!r} is not {POLYGON} or {MULTIPOLYGON}")
    return [np.asarray(ring, dtype=float)[:, :2] for polygon in polygons for ring in polygon]


def _crossings(ring: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per latitude in `y` and per edge of `ring`: whether the edge crosses it (half-open) and at which longitude."""
    start, end = ring, np.roll(ring, -1, axis=0)
    y_start, y_end = start[:, 1][None, :], end[:, 1][None, :]
    crosses = (y_start <= y[:, None]) != (y_end <= y[:, None])
    span = np.where(crosses, y_end - y_start, 1.0)
    x = start[:, 0][None, :] + (y[:, None] - y_start) * (end[:, 0] - start[:, 0])[None, :] / span
    return crosses, x


def contains(rings: Sequence[np.ndarray], points: np.ndarray) -> np.ndarray:
    """For each (longitude, latitude) row of `points`, whether it lies inside the rings."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    inside = np.zeros(len(points), dtype=bool)
    for ring in rings:
        crosses, x = _crossings(ring, points[:, 1])
        inside ^= (np.count_nonzero(crosses & (x > points[:, 0][:, None]), axis=1) % 2).astype(bool)
    return inside


def _widest_midpoint(rings: Sequence[np.ndarray], y: float) -> tuple[float, float] | None:
    """The midpoint of the widest inside stretch on latitude `y`; None when the line crosses nothing."""
    found = [x[crosses] for crosses, x in (_crossings(ring, np.array([y])) for ring in rings)]
    xs = np.sort(np.concatenate(found)) if found else np.array([])
    if len(xs) < 2:
        return None
    starts, ends = xs[0::2], xs[1::2]
    widest = int(np.argmax(ends - starts[: len(ends)]))
    return float((starts[widest] + ends[widest]) / 2), y


def interior_points(rings: Sequence[np.ndarray], fractions: Sequence[float]) -> list[tuple[float, float]]:
    """One point per fraction of the height that a line crosses; fewer when a line crosses nothing."""
    latitudes = np.concatenate([ring[:, 1] for ring in rings])
    bottom, top = float(latitudes.min()), float(latitudes.max())
    points = (_widest_midpoint(rings, bottom + fraction * (top - bottom)) for fraction in fractions)
    return [point for point in points if point is not None]
