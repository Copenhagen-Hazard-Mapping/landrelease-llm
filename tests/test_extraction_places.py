# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Place names, point in polygon, interior points and the resolver (P5b, group 2). Made-up names and squares only."""

from pathlib import Path

import numpy as np
import pytest
from extraction_fixture import ALIASES, DISTRICT_TABLE, write_boundaries

from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.extraction.gazetteer import (
    ADM1,
    ADM2,
    Gazetteer,
    Resolution,
    Unit,
    alias_problems,
    build_gazetteer,
    district_provinces,
    district_table_problems,
    read_units,
    resolve,
)
from landrelease_llm.extraction.geometry import contains, interior_points, rings_of
from landrelease_llm.extraction.names import NameRules, normalise_name
from landrelease_llm.extraction.problems import RunRefused

RULES = NameRules(
    frozenset({"al", "el", "an", "ad", "ar", "as", "ash", "at", "az"}),
    frozenset({"province", "governorate", "district"}),
)
FRACTIONS = (0.25, 0.5, 0.75)


# The eight normalisation steps


@pytest.mark.parametrize(
    ("written", "normalised"),
    [
        ("Āzelby", "azelby"),  # 1: a combining macron
        ("Āzelby", "azelby"),  # 1: a precomposed macron
        ("OLD TOWN", "old town"),  # 2
        ("Straße", "strasse"),  # 2: casefold, not lower
        ("Zo'vik", "zovik"),  # 3
        ("Zo’vik", "zovik"),
        ("Zoʿvik", "zovik"),
        ("Zo`vik", "zovik"),
        ("Zed-Vorn", "zed vorn"),  # 4
        ("Zed–Vorn", "zed vorn"),
        ("Old Town (city)", "old town city"),  # 5
        ("Zedor.", "zedor"),
        ("North/South", "north south"),
        ("  Tal   Zedholm  ", "tal zedholm"),  # 6
    ],
)
def test_each_normalisation_step(written: str, normalised: str) -> None:
    assert normalise_name(written, RULES) == normalised


@pytest.mark.parametrize(
    ("written", "normalised"),
    [
        ("Al-Zedbrook", "zedbrook"),  # the start, before a hyphen
        ("al Zedbrook", "zedbrook"),  # the start, before a space
        ("Ar Zedrin", "zedrin"),
        ("Ash-Zedmar", "zedmar"),
        ("Al", "al"),  # an article alone stays
        ("As", "as"),
        ("Zed al Vorn", "zed al vorn"),  # never inside a name
        ("Tal Zedholm", "tal zedholm"),  # `tal` is no article
    ],
)
def test_the_article_goes_only_as_the_first_word_when_another_follows(written: str, normalised: str) -> None:
    assert normalise_name(written, RULES) == normalised


@pytest.mark.parametrize(
    ("written", "normalised"),
    [
        ("Zedvale province", "zedvale"),
        ("Zedvale Governorate", "zedvale"),
        ("Old Town District", "old town"),
        ("Al Zedmoor province", "zedmoor"),
        ("Province", "province"),  # a trailing word alone stays
        ("Zed City", "zed city"),  # never `city`
        ("Province of Zedvale", "province of zedvale"),  # only the last word
    ],
)
def test_a_trailing_word_goes_only_as_the_last_word_when_another_precedes(written: str, normalised: str) -> None:
    assert normalise_name(written, RULES) == normalised


def test_name_rules_come_from_the_rules_file_by_language() -> None:
    rules = load_extraction_rules()
    names = NameRules.from_rules(rules)
    assert names.articles == frozenset({"al", "el", "an", "ad", "ar", "as", "ash", "at", "az"})
    assert names.trailing_words == frozenset({"province", "governorate", "district"})


def test_a_language_without_name_rules_is_refused() -> None:
    with pytest.raises(ValueError, match="no name rules for language 'xx'"):
        NameRules.from_rules({"lang": "xx", "names": {"en": {"articles": [], "trailing_words": []}}})


# Point in polygon


def _rings(*squares: list[list[float]]) -> list[np.ndarray]:
    return [np.array(square, dtype=float) for square in squares]


def test_contains_inside_and_outside_a_square() -> None:
    rings = _rings([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]])
    assert contains(rings, np.array([[2, 2], [5, 2], [2, -1]])).tolist() == [True, False, False]


def test_a_point_in_a_hole_is_outside() -> None:
    rings = rings_of(
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]],
        }
    )
    assert contains(rings, np.array([[5, 5], [2, 2]])).tolist() == [False, True]


def test_a_point_in_a_multipolygons_second_part_is_inside() -> None:
    rings = rings_of(
        {
            "type": "MultiPolygon",
            "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]], [[[5, 5], [6, 5], [6, 6], [5, 6], [5, 5]]]],
        }
    )
    assert contains(rings, np.array([[5.5, 5.5], [3, 3]])).tolist() == [True, False]


def test_a_ray_through_a_vertex_is_counted_once() -> None:
    diamond = _rings([[0, 0], [2, 1], [0, 2], [-2, 1], [0, 0]])  # the ray from (0, 1) runs through (2, 1)
    assert contains(diamond, np.array([[0, 1], [3, 1], [-3, 1]])).tolist() == [True, False, False]


def test_another_geometry_type_is_refused() -> None:
    with pytest.raises(ValueError, match="'Point' is not Polygon or MultiPolygon"):
        rings_of({"type": "Point", "coordinates": [0, 0]})


# Interior points


def test_interior_points_are_the_midpoints_on_the_lines_at_25_50_and_75_percent() -> None:
    rings = _rings([[0, 0], [10, 0], [10, 4], [0, 4], [0, 0]])
    assert interior_points(rings, FRACTIONS) == [(5.0, 1.0), (5.0, 2.0), (5.0, 3.0)]


def test_the_widest_stretch_wins_where_a_hole_splits_the_line() -> None:
    rings = _rings([[0, 0], [10, 0], [10, 4], [0, 4], [0, 0]], [[3, 1.5], [6, 1.5], [6, 2.5], [3, 2.5], [3, 1.5]])
    assert interior_points(rings, FRACTIONS)[1] == (8.0, 2.0)  # 6..10 is wider than 0..3


def test_a_line_that_crosses_nothing_gives_no_point() -> None:
    rings = _rings([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], [[0, 3], [1, 3], [1, 4], [0, 4], [0, 3]])
    assert interior_points(rings, (0.5,)) == []  # at 2.0, between the parts


# The gazetteer


@pytest.fixture
def units(tmp_path: Path) -> tuple[list[Unit], list[Unit]]:
    adm1, adm2 = write_boundaries(tmp_path)
    rules = load_extraction_rules()
    return read_units(adm2, ADM2, rules), read_units(adm1, ADM1, rules)


def test_read_units_takes_the_id_and_name_properties_of_each_level(units: tuple[list[Unit], list[Unit]]) -> None:
    districts, provinces = units
    found = [(u.area_id, u.name, u.level) for u in provinces]
    assert found == [("P-N", "Northland", ADM1), ("P-S", "Al Southland", ADM1)]
    assert [u.area_id for u in districts] == ["D-1", "D-2", "D-3", "D-4", "D-5"]


def test_a_feature_without_its_id_is_refused_by_position(tmp_path: Path) -> None:
    path = tmp_path / "adm2.geojson"
    path.write_text('{"features": [{"properties": {"shapeName": "X"}, "geometry": null}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="feature 0 has no shapeID"):
        read_units(path, ADM2, load_extraction_rules())


def test_a_district_takes_the_province_holding_all_its_interior_points(units: tuple[list[Unit], list[Unit]]) -> None:
    table = district_provinces(*units, FRACTIONS)
    assert table == {"D-1": "P-N", "D-2": "P-N", "D-3": "P-S", "D-4": "P-S", "D-5": None}


def test_aliases_must_cover_every_province_and_name_no_other(units: tuple[list[Unit], list[Unit]]) -> None:
    problems = alias_problems(units[1], {"P-N": [], "P-X": ["Nowhere"]}, RULES)
    assert [(p.kind, p.subject) for p in problems] == [("alias_unknown_province", "P-X"), ("alias_missing", "P-S")]


def test_two_provinces_sharing_a_normalised_alias_are_refused(units: tuple[list[Unit], list[Unit]]) -> None:
    aliases = {"P-N": ["Southland"], "P-S": []}  # also P-S's name once the article goes
    with pytest.raises(RunRefused, match="alias_shared: southland: names P-N, P-S"):
        build_gazetteer(*units, aliases, DISTRICT_TABLE, RULES)


def test_the_private_rules_aliases_share_no_normalised_name() -> None:
    """On the synthetic private rules; the owner's aliases are checked by `check` and the run (`alias_problems`)."""
    rules = load_extraction_rules()
    names, owners = NameRules.from_rules(rules), {}
    for iso, aliases in rules["province_aliases"][rules["country"]].items():
        for alias in aliases:
            owners.setdefault(normalise_name(alias, names), set()).add(iso)
    assert {name: isos for name, isos in owners.items() if len(isos) > 1} == {}
    assert len(rules["province_aliases"][rules["country"]]) == 2


@pytest.fixture
def gazetteer(units: tuple[list[Unit], list[Unit]]) -> Gazetteer:
    return build_gazetteer(*units, ALIASES, DISTRICT_TABLE, RULES)


def test_one_district_by_name_resolves_with_cap_high(gazetteer: Gazetteer) -> None:
    expected = Resolution("resolved", None, "D-2", "Riverside", ADM2, "P-N", "high")
    assert resolve(gazetteer, "Riverside", None) == expected


def test_several_districts_are_filtered_by_the_province_with_cap_medium(gazetteer: Gazetteer) -> None:
    resolved = resolve(gazetteer, "old town", "Southland Gov")
    assert resolved == Resolution("resolved", None, "D-4", "Old Town", ADM2, "P-S", "medium")


def test_several_districts_without_a_province_are_ambiguous_with_the_count(gazetteer: Gazetteer) -> None:
    assert resolve(gazetteer, "Old Town", None) == Resolution("unresolved", "ambiguous", candidates=2)


def test_a_place_that_names_a_province_resolves_to_it_at_adm1_with_cap_high(gazetteer: Gazetteer) -> None:
    expected = Resolution("resolved", None, "P-N", "Northland", ADM1, "P-N", "high")
    assert resolve(gazetteer, "North Land province", None) == expected  # an alias, the trailing word removed


def test_the_province_as_written_alone_resolves_to_the_province_with_cap_high(gazetteer: Gazetteer) -> None:
    expected = Resolution("resolved", None, "P-S", "Al Southland", ADM1, "P-S", "high")
    assert resolve(gazetteer, "A Village Nobody Lists", "Southland") == expected
    assert resolve(gazetteer, None, "Southland") == expected


def test_a_districts_province_comes_from_the_owners_table_not_the_shapes(gazetteer: Gazetteer) -> None:
    # The shapes leave D-5 without a province (test_a_district_takes_the_province_...); the owner's table says P-S.
    assert resolve(gazetteer, "Borderland", None).province == "P-S"


def test_a_district_alias_resolves_like_its_name(gazetteer: Gazetteer) -> None:
    expected = Resolution("resolved", None, "D-2", "Riverside", ADM2, "P-N", "high")
    assert resolve(gazetteer, "River-Side Town", None) == expected
    assert resolve(gazetteer, "Harbor", "Southland").area_id == "D-3"


def _table(**changes: dict) -> dict:
    districts = {key: dict(value) for key, value in DISTRICT_TABLE["districts"].items()}
    for key, value in changes.items():
        if value is None:
            del districts[key.replace("_", "-")]
        else:
            districts[key.replace("_", "-")] = value
    return {"districts": districts}


def test_the_owners_table_must_name_every_district_and_no_other(units: tuple[list[Unit], list[Unit]]) -> None:
    table = _table(D_5=None, D_9={"name": "Nowhere", "province": "P-N", "aliases": []})
    problems = district_table_problems(table, *units, RULES)
    assert [(p.kind, p.subject) for p in problems] == [("district_unknown", "D-9"), ("district_missing", "D-5")]


def test_the_owners_table_must_keep_the_name_and_give_an_adm1_province(units: tuple[list[Unit], list[Unit]]) -> None:
    table = _table(
        D_1={"name": "Oldtown", "province": "P-N", "aliases": []},
        D_2={"name": "Riverside", "province": None, "aliases": []},
        D_3={"name": "Harbour", "province": "P-X", "aliases": []},
    )
    problems = district_table_problems(table, *units, RULES)
    assert [(p.kind, p.subject, p.detail) for p in problems] == [
        ("district_renamed", "D-1", "the table says 'Oldtown', the boundary file 'Old Town'"),
        ("district_province_unknown", "D-2", "None is no ADM1 ID"),
        ("district_province_unknown", "D-3", "'P-X' is no ADM1 ID"),
    ]


def test_a_district_alias_naming_another_district_is_refused(units: tuple[list[Unit], list[Unit]]) -> None:
    table = _table(
        D_3={"name": "Harbour", "province": "P-S", "aliases": ["Old Town"]},
        D_5={"name": "Borderland", "province": "P-S", "aliases": ["Rivers"]},
    )
    problems = district_table_problems(table, *units, RULES)
    assert [(p.kind, p.subject) for p in problems] == [
        ("district_alias_shared", "old town"),
        ("district_alias_shared", "rivers"),
    ]
    with pytest.raises(RunRefused, match="district_alias_shared"):
        build_gazetteer(*units, ALIASES, table, RULES)


def test_two_districts_sharing_their_own_name_are_no_problem(units: tuple[list[Unit], list[Unit]]) -> None:
    assert district_table_problems(DISTRICT_TABLE, *units, RULES) == []  # D-1 and D-4 are both "Old Town"


def test_no_match_and_not_stated(gazetteer: Gazetteer) -> None:
    assert resolve(gazetteer, "Nowhere", "Nothing") == Resolution("unresolved", "no_match")
    assert resolve(gazetteer, None, None) == Resolution("unresolved", "not_stated")
    assert resolve(gazetteer, "", "") == Resolution("unresolved", "not_stated")
