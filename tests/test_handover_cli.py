# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The handover command (P6): `.env` keys, exit codes and logging. Made-up records only (`handover_fixture`)."""

import json
import logging
from pathlib import Path

import pytest
from handover_fixture import scene

from landrelease_llm import limits
from landrelease_llm.database import ConfigError
from landrelease_llm.extraction import paths
from landrelease_llm.handover import __main__ as command
from landrelease_llm.handover import aoav


def _env(files: dict[str, Path]) -> dict[str, str]:
    return {
        paths.CORPUS_KEY: str(files["corpus"]),
        command.CLASSES_KEY: str(files["classes"]),
        command.LAYER_DIR_KEY: str(files["layers"]),
    }


def _argv(files: dict[str, Path], *extra: str) -> list[str]:
    return ["aoav", str(files["run_dir"]), "--precision", "city-centroid", "--code-revision", "def5678", *extra]


def test_the_command_writes_both_layers_and_logs_counts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    files = scene(tmp_path)
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files))
    with caplog.at_level(logging.INFO, "landrelease_llm.handover"):
        assert command.main(_argv(files)) == 0
    assert sorted(p.name for p in files["layers"].iterdir()) == ["aoav_any.geojson", "aoav_mine.geojson"]
    assert "aoav_mine: 2 point(s), 4 incident(s)" in caplog.text
    assert "aoav_any: 3 point(s), 7 incident(s)" in caplog.text
    for quoted in ("Made-up", "r1", "44.12345"):
        assert quoted not in caplog.text


def test_a_hash_mismatch_exits_1_naming_both_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    files = scene(tmp_path)
    recorded = json.loads((files["run_dir"] / "manifest.json").read_text())["inputs"]["corpus"]
    files["corpus"].write_bytes(files["corpus"].read_bytes() + b" ")
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files))
    with caplog.at_level(logging.ERROR, "landrelease_llm.handover"):
        assert command.main(_argv(files)) == 1
    assert recorded in caplog.text
    assert aoav.sha256_file(files["corpus"], limits.GEOJSON_MAX_BYTES) in caplog.text
    assert list(files["layers"].iterdir()) == []


def test_precision_is_a_required_argument(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = scene(tmp_path)
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files))
    with pytest.raises(SystemExit) as caught:
        command.main(["aoav", str(files["run_dir"]), "--code-revision", "def5678"])
    assert caught.value.code == 2


def test_the_code_revision_is_a_required_argument(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = scene(tmp_path)
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files))
    with pytest.raises(SystemExit) as caught:
        command.main(["aoav", str(files["run_dir"]), "--precision", "city-centroid"])
    assert caught.value.code == 2


def test_a_missing_input_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = scene(tmp_path)
    (files["run_dir"] / "extraction.csv").unlink()
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files))
    assert command.main(_argv(files)) == 2
    assert list(files["layers"].iterdir()) == []


def test_a_missing_classes_file_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = scene(tmp_path)
    files["classes"].unlink()
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files))
    assert command.main(_argv(files)) == 2


@pytest.mark.parametrize("key", [paths.CORPUS_KEY, "EXPORT_CLASSES_FILE", "EXPORT_LAYER_DIR"])
def test_an_unset_key_exits_2_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, key: str
) -> None:
    files = scene(tmp_path)
    env = {k: v for k, v in _env(files).items() if k != key}
    monkeypatch.setattr(command, "read_env_file", lambda: env)
    with caplog.at_level(logging.ERROR, "landrelease_llm.handover"):
        assert command.main(_argv(files)) == 2
    assert f"{key} is not set in .env" in caplog.text
    assert list(files["layers"].iterdir()) == []


# --------------------------------------------------------------------------- 11-12: destination, .env.example


def test_the_layer_directory_is_refused_inside_the_repository(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="inside the repository"):
        command.layer_dir({command.LAYER_DIR_KEY: str(paths.REPOSITORY / "layers")})
    assert command.layer_dir({command.LAYER_DIR_KEY: str(tmp_path / "layers")}) == tmp_path / "layers"


def test_a_layer_directory_inside_the_repository_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = scene(tmp_path)
    inside = paths.REPOSITORY / "never-created-layers"
    monkeypatch.setattr(command, "read_env_file", lambda: _env(files) | {command.LAYER_DIR_KEY: str(inside)})
    assert command.main(_argv(files)) == 2
    assert not inside.exists()


def test_env_example_names_the_export_keys() -> None:
    text = (paths.REPOSITORY / ".env.example").read_text(encoding="utf-8")
    assert [key for key in (command.LAYER_DIR_KEY, command.CLASSES_KEY) if f"\n{key}=" not in text] == []
