# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The AOAV layer export for LandRelease (P6, handover): gates, join, classes, points and the two layers. Made-up
records only (`handover_fixture`); every file is written under `tmp_path`.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from handover_fixture import (
    CLASSES,
    P1,
    P2,
    P3,
    RUN_ID,
    SOURCE,
    corpus_feature,
    csv_row,
    scene,
    write_classes,
    write_manifest,
    write_rows,
)

from landrelease_llm import limits
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.handover import aoav, geojson

TERMS = (
    "Source: Action on Armed Violence (AOAV), explosive violence data, published by AOAV under CC BY (CHM, "
    "2026-11-16). Outputs for internal use until CHM decides on sharing. "
    "Points are town centroids, not incident locations."
)
METADATA_KEYS = {
    "schema",
    "layer",
    "extraction_run_id",
    "extraction_code_revision",
    "corpus_sha256",
    "export_code_revision",
    "precision_allow_list",
    "confidence",
    "class_rules",
    "class_precedence",
    "n_records_in",
    "n_records_dropped_precision",
    "n_records_kept",
    "n_records_below_high",
    "n_points",
    "n_incidents",
    "created_utc",
    "source",
    "terms",
}


def _inputs(files: dict[str, Path], precision: tuple[str, ...] = ("city-centroid",)) -> aoav.ExportInputs:
    return aoav.ExportInputs(
        run_dir=files["run_dir"],
        corpus=files["corpus"],
        classes_file=files["classes"],
        layer_dir=files["layers"],
        precision=precision,
        code_revision="def5678",
    )


def _layer(files: dict[str, Path], name: str) -> dict[str, Any]:
    return json.loads((files["layers"] / f"{name}.geojson").read_text(encoding="utf-8"))


def _by_point(layer: dict[str, Any]) -> dict[tuple[float, float], dict[str, Any]]:
    return {tuple(f["geometry"]["coordinates"]): f["properties"] for f in layer["features"]}


@pytest.fixture
def exported(tmp_path: Path) -> dict[str, Path]:
    files = scene(tmp_path)
    aoav.export(_inputs(files))
    return files


# --------------------------------------------------------------------------- 1-3: the gates


def test_a_run_not_complete_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    files = scene(tmp_path)
    manifest = json.loads((files["run_dir"] / "manifest.json").read_text())
    write_manifest(files["run_dir"], manifest["inputs"]["corpus"], status="stopped")
    with pytest.raises(RunRefused, match="run_not_complete"):
        aoav.export(_inputs(files))
    assert list(files["layers"].iterdir()) == []


def test_a_run_with_failed_records_is_refused(tmp_path: Path) -> None:
    files = scene(tmp_path)
    manifest = json.loads((files["run_dir"] / "manifest.json").read_text())
    write_manifest(files["run_dir"], manifest["inputs"]["corpus"], counts={"extracted": 7, "failed": 1})
    with pytest.raises(RunRefused, match="run_failed_records: counts.failed: 1"):
        aoav.export(_inputs(files))
    assert list(files["layers"].iterdir()) == []


def test_a_corpus_one_byte_different_is_refused_naming_both_hashes(tmp_path: Path) -> None:
    files = scene(tmp_path)
    recorded = json.loads((files["run_dir"] / "manifest.json").read_text())["inputs"]["corpus"]
    files["corpus"].write_bytes(files["corpus"].read_bytes() + b"\n")
    with pytest.raises(RunRefused, match="corpus_hash") as caught:
        aoav.export(_inputs(files))
    assert recorded in str(caught.value)
    assert aoav.sha256_file(files["corpus"], limits.GEOJSON_MAX_BYTES) in str(caught.value)
    assert list(files["layers"].iterdir()) == []


def test_a_row_whose_record_is_not_in_the_corpus_is_refused_with_a_count(tmp_path: Path) -> None:
    files = scene(tmp_path)
    rows = [csv_row(i, {}) for i in ("r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "ghost-1", "ghost-2")]
    write_rows(files["run_dir"] / "extraction.csv", rows)
    with pytest.raises(RunRefused, match="join_missing: event_id: 2 row") as caught:
        aoav.export(_inputs(files))
    assert "ghost" not in str(caught.value)
    assert list(files["layers"].iterdir()) == []


def test_a_row_of_another_run_is_refused(tmp_path: Path) -> None:
    files = scene(tmp_path)
    rows = [csv_row(i, {}) for i in ("r1", "r2", "r3", "r4", "r5", "r6", "r7")]
    write_rows(files["run_dir"] / "extraction.csv", [*rows, csv_row("r8", {}, run_id="another-run")])
    with pytest.raises(RunRefused, match="join_run: run_id: 1 row"):
        aoav.export(_inputs(files))


def test_every_gate_problem_is_listed_together(tmp_path: Path) -> None:
    files = scene(tmp_path)
    write_manifest(files["run_dir"], "0" * 64, status="stopped")
    with pytest.raises(RunRefused) as caught:
        aoav.export(_inputs(files))
    assert {p.kind for p in caught.value.problems} == {"run_not_complete", "corpus_hash"}


# --------------------------------------------------------------------------- 4: precision


def test_a_record_of_another_precision_is_dropped_and_counted(exported: dict[str, Path]) -> None:
    for name in ("aoav_mine", "aoav_any"):
        metadata = _layer(exported, name)["metadata"]
        assert metadata["n_records_in"] == 8
        assert metadata["n_records_dropped_precision"] == 1
        assert metadata["n_records_kept"] == 7
        assert metadata["precision_allow_list"] == ["city-centroid"]
    assert (47.0, 38.0) not in _by_point(_layer(exported, "aoav_any"))


def test_two_allowed_precisions_keep_both(tmp_path: Path) -> None:
    files = scene(tmp_path)
    aoav.export(_inputs(files, precision=("city-centroid", "admin1")))
    metadata = _layer(files, "aoav_mine")["metadata"]
    assert metadata["n_records_dropped_precision"] == 0
    assert metadata["precision_allow_list"] == ["admin1", "city-centroid"]
    assert _by_point(_layer(files, "aoav_mine"))[(47.0, 38.0)]["mine_class"] == "erw"


def test_no_precision_is_refused(tmp_path: Path) -> None:
    files = scene(tmp_path)
    with pytest.raises(RunRefused, match="precision_missing"):
        aoav.export(_inputs(files, precision=()))
    assert list(files["layers"].iterdir()) == []


# --------------------------------------------------------------------------- 5: classes


def _rules(tmp_path: Path) -> dict[str, aoav.ClassRule]:
    return aoav.read_classes(write_classes(tmp_path / "classes.json"))


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("weapon_type", "x-event:mineThing", "landmine"),
        ("weapon_type", "x-event:otherMineThing", "landmine"),
        ("weapon_type", "x-event:leftoverThing", "erw"),
        ("activation", "x-event:victimOperatedThing", "victim_operated_ied"),
        ("event_class", "victim_activated", "victim_activated"),
        ("legacy_ordnance", "yes", "legacy_ordnance"),
    ],
)
def test_each_class_comes_from_its_own_rule_at_high_confidence(
    tmp_path: Path, field: str, value: str, expected: str
) -> None:
    rules = _rules(tmp_path)
    assert aoav.classes_of(csv_row("e", {field: (value, "high")}), rules) == {expected}
    assert aoav.classes_of(csv_row("e", {field: (value, "medium")}), rules) == set()
    assert aoav.classes_of(csv_row("e", {field: (value, "low")}), rules) == set()


def test_a_record_in_no_class_has_none(tmp_path: Path) -> None:
    rules = _rules(tmp_path)
    row = csv_row("e", {"weapon_type": ("x-event:somethingElse", "high"), "legacy_ordnance": ("no", "high")})
    assert aoav.classes_of(row, rules) == set()


def test_below_high_is_counted_per_field_and_such_records_are_not_in_the_layer(exported: dict[str, Path]) -> None:
    metadata = _layer(exported, "aoav_mine")["metadata"]
    assert metadata["n_records_below_high"] == {
        "weapon_type": 1,
        "activation": 0,
        "event_class": 0,
        "legacy_ordnance": 1,
    }
    assert P3 not in _by_point(_layer(exported, "aoav_mine"))
    assert metadata["confidence"] == "high"


def test_the_class_rules_are_recorded_as_read(exported: dict[str, Path]) -> None:
    metadata = _layer(exported, "aoav_mine")["metadata"]
    assert metadata["class_rules"] == {
        name: {"field": rule["field"], "values": sorted(rule["values"])} for name, rule in CLASSES["classes"].items()
    }
    assert metadata["class_precedence"] == [
        "landmine",
        "erw",
        "victim_operated_ied",
        "victim_activated",
        "legacy_ordnance",
    ]


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        (lambda c: c.pop("erw"), "class_missing"),
        (lambda c: c.update(extra={"field": "weapon_type", "values": ["x"]}), "class_unknown"),
        (lambda c: c["landmine"].update(field="target"), "class_field"),
        (lambda c: c["landmine"].update(values=[]), "class_values"),
    ],
)
def test_a_classes_file_other_than_the_five_rules_is_refused(tmp_path: Path, change: Any, kind: str) -> None:
    classes = json.loads(json.dumps(CLASSES))
    change(classes["classes"])
    with pytest.raises(RunRefused, match=kind):
        aoav.read_classes(write_classes(tmp_path / "classes.json", classes))


def test_a_missing_classes_file_cannot_be_read(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        aoav.read_classes(tmp_path / "absent.json")


# --------------------------------------------------------------------------- 6-8: points, control, geometry


def test_one_feature_per_point_with_the_class_by_precedence(exported: dict[str, Path]) -> None:
    points = _by_point(_layer(exported, "aoav_mine"))
    assert set(points) == {P1, P2}
    assert points[P1] == {
        "mine_class": "landmine",
        "n_incidents": 2,
        "first_date": "2019-03-01",
        "last_date": "2020-01-05",
    }
    assert points[P2] == {
        "mine_class": "victim_operated_ied",
        "n_incidents": 2,
        "first_date": "2021-02-01",
        "last_date": "2021-06-01",
    }
    metadata = _layer(exported, "aoav_mine")["metadata"]
    assert (metadata["n_points"], metadata["n_incidents"]) == (2, 4)


def test_the_control_layer_holds_every_kept_point_once(exported: dict[str, Path]) -> None:
    layer = _layer(exported, "aoav_any")
    points = _by_point(layer)
    assert len(layer["features"]) == len(points) == 3
    assert set(points) == {P1, P2, P3}
    assert {p["mine_class"] for p in points.values()} == {"any"}
    assert points[P3] == {"mine_class": "any", "n_incidents": 3, "first_date": "2016-05-05", "last_date": "2022-12-31"}
    assert sum(p["n_incidents"] for p in points.values()) == 7
    assert (layer["metadata"]["n_points"], layer["metadata"]["n_incidents"]) == (3, 7)


def test_each_point_is_the_corpus_point_exactly(exported: dict[str, Path]) -> None:
    text = (exported["layers"] / "aoav_mine.geojson").read_text(encoding="utf-8")
    first = json.loads(text)["features"]
    assert [tuple(f["geometry"]["coordinates"]) for f in first] == [P1, P2]
    assert repr(P1[0]) in text and repr(P1[1]) in text


def test_features_are_ordered_by_first_date_then_longitude_then_latitude(exported: dict[str, Path]) -> None:
    dates = [f["properties"]["first_date"] for f in _layer(exported, "aoav_any")["features"]]
    assert dates == sorted(dates) == ["2016-05-05", "2019-03-01", "2021-02-01"]


def test_points_are_grouped_by_exact_coordinates(tmp_path: Path) -> None:
    files = scene(tmp_path)
    near = (P1[0] + 1e-12, P1[1])
    feature = corpus_feature("r1", near, "city-centroid", "2020-01-05")
    corpus = json.loads(files["corpus"].read_text())
    corpus["features"][0] = feature
    files["corpus"].write_text(json.dumps(corpus), encoding="utf-8")
    write_manifest(files["run_dir"], aoav.sha256_file(files["corpus"], limits.GEOJSON_MAX_BYTES))
    aoav.export(_inputs(files))
    assert set(_by_point(_layer(files, "aoav_mine"))) == {near, P1, P2}


# --------------------------------------------------------------------------- 9-10: schema, determinism


def test_the_schema_holds_the_interface_and_nothing_that_quotes_a_record(exported: dict[str, Path]) -> None:
    corpus_sha256 = json.loads((exported["run_dir"] / "manifest.json").read_text())["inputs"]["corpus"]
    for name in ("aoav_mine", "aoav_any"):
        text = (exported["layers"] / f"{name}.geojson").read_text(encoding="utf-8")
        layer = json.loads(text)
        assert set(layer) == {"type", "features", "metadata"}
        for feature in layer["features"]:
            assert set(feature) == {"type", "geometry", "properties"}
            assert set(feature["properties"]) == {"mine_class", "n_incidents", "first_date", "last_date"}
        metadata = layer["metadata"]
        assert set(metadata) == METADATA_KEYS
        assert metadata["schema"] == "landrelease-llm/aoav-layer/1"
        assert metadata["layer"] == name
        assert metadata["extraction_run_id"] == RUN_ID
        assert metadata["extraction_code_revision"] == "abc1234"
        assert metadata["export_code_revision"] == "def5678"
        assert metadata["corpus_sha256"] == corpus_sha256
        assert metadata["source"] == SOURCE
        assert metadata["terms"] == TERMS
        for quoted in ("event_id", "eventDescription", "locationDescription", "civiliansKilled", "Made-up", "r1"):
            assert quoted not in text


def test_two_exports_differ_only_in_created_utc(tmp_path: Path) -> None:
    files = scene(tmp_path)
    aoav.export(_inputs(files))
    first = {n: _layer(files, n) for n in ("aoav_mine", "aoav_any")}
    aoav.export(_inputs(files))
    for name, layer in first.items():
        again = _layer(files, name)
        layer["metadata"].pop("created_utc")
        again["metadata"].pop("created_utc")
        assert again == layer
        texts = [json.dumps(x) for x in (layer, again)]
        assert texts[0] == texts[1]


# --------------------------------------------------------------------------- 11: destination


def test_a_failure_while_writing_leaves_no_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = scene(tmp_path)
    real = geojson.dumps
    calls = {"n": 0}

    def failing(collection: dict[str, Any]) -> str:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(collection)

    monkeypatch.setattr(geojson, "dumps", failing)
    with pytest.raises(OSError, match="disk full"):
        aoav.export(_inputs(files))
    assert list(files["layers"].iterdir()) == []


# --------------------------------------------------------------------------- 13: readable without shared code


def test_each_layer_is_an_rfc_7946_point_collection(exported: dict[str, Path]) -> None:
    for name in ("aoav_mine", "aoav_any"):
        layer = _layer(exported, name)
        assert layer["type"] == "FeatureCollection"
        assert "crs" not in layer
        for feature in layer["features"]:
            assert feature["type"] == "Feature"
            assert feature["geometry"]["type"] == "Point"
            longitude, latitude = feature["geometry"]["coordinates"]
            assert -180 <= longitude <= 180 and -90 <= latitude <= 90
