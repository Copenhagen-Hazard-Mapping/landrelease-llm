# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The coordinate parser: formats, pairing, validation — invalid values flagged, never dropped.

Synthetic strings only; the tests use a synthetic country box. No database.
"""

import pytest

from landrelease_llm.prose.coordinates import find_coordinates, load_country_box

BOX = {"country": "XX", "min_lat": 29.0, "max_lat": 38.0, "min_lon": 38.0, "max_lon": 49.0}
LAT, LON = 36 + 12 / 60 + 34.5 / 3600, 45 + 10 / 60 + 5.0 / 3600


def _one(text: str) -> tuple:
    (found,) = find_coordinates(text, BOX)
    return found


@pytest.mark.parametrize(
    "written",
    [
        "Lat: 36 12'34.5\" N Long: 45 10'05.0\" E",
        "Lat: 36 12’34.5” N Long: 45 10’05.0” E",
        "36°12′34.5″N 45°10′05.0″E",
    ],
)
def test_degrees_minutes_seconds_in_the_reports_forms_give_one_valid_point(written: str) -> None:
    text = f"The field lies at {written}, near the road."

    point = _one(text)

    assert (point.latitude, point.longitude) == (pytest.approx(LAT), pytest.approx(LON))
    assert (point.valid, point.reasons) == (True, ())
    assert text[point.start : point.end] == point.text == written


def test_degrees_with_decimal_minutes_and_decimal_degrees_are_read() -> None:
    minutes = _one("at 36°12.575' N, 45°10.0833' E today")
    degrees = _one("at 36.2096° N, 45.1681° E today")
    labelled = _one("Lat: 36.2096 Long: 45.1681")

    assert (minutes.latitude, minutes.longitude) == (pytest.approx(36.2095833), pytest.approx(45.1680555))
    assert (degrees.latitude, degrees.longitude) == (pytest.approx(36.2096), pytest.approx(45.1681))
    assert (labelled.latitude, labelled.longitude, labelled.valid) == (
        pytest.approx(36.2096),
        pytest.approx(45.1681),
        True,
    )


def test_a_bare_number_with_a_letter_in_prose_is_no_coordinate() -> None:
    assert find_coordinates("Team 5 E found 12 N mines; 2 deaths on 9.9.91.", BOX) == []


@pytest.mark.parametrize(
    ("written", "reason"),
    [
        ("Lat: 36 12'64.0\" N Long: 45 10'05.0\" E", "latitude: seconds >= 60"),
        ("Lat: 36 72'34.5\" N Long: 45 10'05.0\" E", "latitude: minutes >= 60"),
        ("Lat: 36 12'34.5 N Long: 45 10'05.0\" E", "latitude: seconds sign missing"),
        ("Lat: 96 12'34.5\" N Long: 45 10'05.0\" E", "latitude: out of range"),
        ("Lat: 36 12'34.5\" E Long: 45 10'05.0\" E", "latitude: hemisphere does not fit the label"),
        ("Lat: 26 12'34.5\" N Long: 45 10'05.0\" E", "outside XX"),
    ],
)
def test_an_irregular_value_is_flagged_with_its_reason_and_kept(written: str, reason: str) -> None:
    point = _one(written)

    assert point.valid is False
    assert reason in point.reasons
    assert point.text == written
    assert point.latitude is not None and point.longitude is not None


def test_a_latitude_without_its_longitude_is_kept_and_flagged() -> None:
    point = _one("Lat: 36 12'34.5\" N and nothing else.")

    assert (point.latitude, point.longitude, point.valid) == (pytest.approx(LAT), None, False)
    assert point.reasons == ("longitude missing",)


def test_several_points_in_one_text_are_found_in_order() -> None:
    text = "Points: Lat: 36 12'34.5\" N Long: 45 10'05.0\" E; Lat: 36 13'00.0\" N Long: 45 11'00.0\" E."

    points = find_coordinates(text, BOX)

    assert [round(p.latitude, 4) for p in points] == [36.2096, 36.2167]
    assert points[0].end <= points[1].start


def test_the_committed_box_for_PLACE_holds_a_point_in_PLACE_and_not_one_in_the_gulf() -> None:
    box = load_country_box("IQ")

    assert box["country"] == "IQ"
    assert _valid(find_coordinates("Lat: 36 11'00\" N Long: 44 00'30\" E", box))
    assert not _valid(find_coordinates("Lat: 27 00'00\" N Long: 51 00'00\" E", box))


def _valid(points: list) -> bool:
    return all(p.valid for p in points) and bool(points)
