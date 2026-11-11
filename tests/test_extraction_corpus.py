# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The incident records and the sample (P5b, group 2). Made-up records only."""

import logging
from pathlib import Path

import pytest
from extraction_fixture import extraction_rules, record, write_corpus

from landrelease_llm.extraction.corpus import Record, draw_sample, mine_stratum, read_corpus
from landrelease_llm.extraction.problems import RunRefused


def test_a_record_keeps_the_description_apart_from_the_reference_fields(tmp_path: Path) -> None:
    feature = record("e-1", "Made-up text.", explosiveWeapon1="Thing", admin1="North", notAReferenceField="x")
    records = read_corpus(write_corpus(tmp_path / "c.geojson", [feature]), extraction_rules())
    assert records[0].event_id == "e-1"
    assert records[0].description == "Made-up text."
    assert records[0].point == (2.5, 2.5)
    assert records[0].reference["explosiveWeapon1"] == "Thing"
    assert records[0].reference["admin1"] == "North"
    assert "notAReferenceField" not in records[0].reference
    assert "eventDescription" not in records[0].reference
    assert "event_id" not in records[0].reference


def test_a_numeric_id_becomes_text(tmp_path: Path) -> None:
    records = read_corpus(write_corpus(tmp_path / "c.geojson", [record(17)]), extraction_rules())
    assert records[0].event_id == "17"


def test_a_missing_id_refuses_the_file_with_a_count_and_no_text(tmp_path: Path) -> None:
    features = [record("e-1"), record(None, "Secret made-up text."), record("  ")]
    with pytest.raises(RunRefused, match="id_missing: event_id: 2 record") as caught:
        read_corpus(write_corpus(tmp_path / "c.geojson", features), extraction_rules())
    assert "Secret" not in str(caught.value)


def test_a_repeated_id_refuses_the_file(tmp_path: Path) -> None:
    features = [record("e-1"), record("e-1"), record("e-2"), record("e-2"), record("e-3")]
    with pytest.raises(RunRefused, match="id_repeated: event_id: 2 value"):
        read_corpus(write_corpus(tmp_path / "c.geojson", features), extraction_rules())


def _records(count: int, **reference: object) -> list[Record]:
    return [Record(f"r-{n:03d}", "", dict(reference), None) for n in range(count)]


def test_the_mine_stratum_takes_each_of_its_three_conditions() -> None:
    records = [
        Record("a", "", {"launchMethod": "Mine"}, None),
        Record("b", "", {"activationMethod": "Victim-activated"}, None),
        Record("c", "", {"unexploded": "an old shell"}, None),
        Record("d", "", {"launchMethod": "Air", "activationMethod": "Unclear", "unexploded": None}, None),
        Record("e", "", {"unexploded": ""}, None),
    ]
    assert mine_stratum(records, extraction_rules()) == ["a", "b", "c"]


def _sample_rules(size: int, random_min: int, expected: int) -> dict:
    rules = extraction_rules()
    rules["sample"] = {**rules["sample"], "size": size, "random_min": random_min, "expected_mine_stratum": expected}
    return rules


def test_the_sample_is_the_whole_mine_stratum_and_the_rest_drawn_at_random() -> None:
    records = _records(3, launchMethod="Mine") + [Record(f"x-{n:03d}", "", {}, None) for n in range(40)]
    sample = draw_sample(records, _sample_rules(size=10, random_min=4, expected=3))
    assert sample.mine == ("r-000", "r-001", "r-002")
    assert len(sample.random) == 7
    assert not set(sample.mine) & set(sample.random)
    assert all(event_id.startswith("x-") for event_id in sample.random)
    assert list(sample.random) == sorted(sample.random)


def test_a_large_mine_stratum_still_gets_random_min_records_at_random() -> None:
    records = _records(8, launchMethod="Mine") + [Record(f"x-{n:03d}", "", {}, None) for n in range(40)]
    sample = draw_sample(records, _sample_rules(size=10, random_min=4, expected=8))
    assert (len(sample.mine), len(sample.random)) == (8, 4)


def test_the_same_seed_and_records_give_the_same_ids_and_another_seed_others() -> None:
    records = [Record(f"x-{n:03d}", "", {}, None) for n in range(200)]
    rules = _sample_rules(size=20, random_min=5, expected=0)
    first, second = draw_sample(records, rules), draw_sample(list(reversed(records)), rules)
    assert first == second
    rules["sample"]["seed"] += 1
    assert draw_sample(records, rules).random != first.random


def test_a_mine_stratum_of_another_size_than_expected_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    records = _records(2, launchMethod="Mine")
    with caplog.at_level(logging.WARNING, "landrelease_llm.extraction.corpus"):
        draw_sample(records, _sample_rules(size=10, random_min=4, expected=7))
    assert "mine stratum: 2 records, expected 7" in caplog.text


def test_the_rules_mine_stratum_and_sample_size() -> None:
    """The sample size from the tracked rules; the mine stratum and its expected size from the synthetic private rules
    (M-12)."""
    sample = extraction_rules()["sample"]
    assert (sample["size"], sample["random_min"], sample["expected_mine_stratum"]) == (500, 250, 3)
    assert sample["mine_stratum"] == [
        {"field": "launchMethod", "equals": "Mine"},
        {"field": "activationMethod", "equals": "Victim-activated"},
        {"field": "unexploded", "filled": True},
    ]
