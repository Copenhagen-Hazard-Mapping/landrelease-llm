# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's private rules (M-12, M-13, D7): read from the folder `PRIVATE_RULES_DIR` names, outside the
repository; the extraction rules merged from the tracked part and the private part; the pinned revisions checked
in public code; the example files' schema.

Synthetic rules only: the session's `PRIVATE_RULES_DIR` is a copy of `tests/private_rules/` (conftest).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from landrelease_llm import private_rules
from landrelease_llm.database import ConfigError
from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.prose.embedding import load_embedding_settings
from landrelease_llm.prose.store import load_ingest_settings

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "private_rules"
EXAMPLES = REPO / "private_rules.example"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **files: Any) -> Path:
    folder = tmp_path / "private"
    folder.mkdir()
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setenv(private_rules.PRIVATE_RULES_KEY, str(folder))
    return folder


# Where the folder comes from


def test_the_folder_comes_from_the_process_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder(tmp_path, monkeypatch, masking={"document": "x", "candidate_patterns": []})
    assert private_rules.private_rules_dir() == folder.resolve()
    assert private_rules.load_private("masking.json") == {"document": "x", "candidate_patterns": []}


def test_without_the_key_the_rules_are_refused_naming_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(private_rules.PRIVATE_RULES_KEY)
    with pytest.raises(ConfigError, match="PRIVATE_RULES_DIR is not set"):
        private_rules.private_rules_dir()


def test_a_folder_inside_the_repository_is_refused_without_its_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(private_rules.PRIVATE_RULES_KEY, str(FIXTURES))
    with pytest.raises(ConfigError) as excinfo:
        private_rules.private_rules_dir()
    assert "inside the repository" in str(excinfo.value) and str(REPO) not in str(excinfo.value)


def test_a_missing_folder_or_file_is_refused_naming_the_key_or_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(private_rules.PRIVATE_RULES_KEY, str(tmp_path / "absent"))
    with pytest.raises(ConfigError, match="PRIVATE_RULES_DIR names no directory"):
        private_rules.private_rules_dir()
    _folder(tmp_path, monkeypatch)
    with pytest.raises(ConfigError, match="documents.json is not in PRIVATE_RULES_DIR"):
        private_rules.load_private("documents.json")


# The extraction rules: tracked part and private part


def test_the_parts_merge_and_an_overlap_is_refused_naming_the_key() -> None:
    tracked = {"sample": {"size": 10}, "lang": "en"}
    both = {"sample": {"size": 10, "expected": 3}, "lang": "en"}
    assert private_rules.merged(tracked, {"sample": {"expected": 3}}) == both
    with pytest.raises(ConfigError, match="sample.size"):
        private_rules.merged(tracked, {"sample": {"size": 11}})


def test_the_extraction_rules_are_the_tracked_part_with_the_private_part() -> None:
    rules = load_extraction_rules()
    private = json.loads((FIXTURES / "extraction.json").read_text(encoding="utf-8"))
    assert rules["corpus"] == private["corpus"] and rules["province_aliases"] == private["province_aliases"]
    assert rules["sample"]["expected_mine_stratum"] == private["sample"]["expected_mine_stratum"]
    assert "size" in rules["sample"] and "model" in rules


def test_the_tracked_extraction_rules_hold_none_of_the_private_part() -> None:
    tracked = json.loads((REPO / "src/landrelease_llm/extraction/rules/extraction.json").read_text(encoding="utf-8"))
    for key in ("corpus", "reference", "compound", "country", "province_aliases"):
        assert key not in tracked
    assert set(tracked["evaluation"]) == {"disagreements"}
    assert "mine_stratum" not in tracked["sample"] and "expected_mine_stratum" not in tracked["sample"]


@pytest.mark.parametrize(
    "path",
    [
        "ontology/rules/ontology.json",
        "ontology/rules/exceptions.json",
        "ontology/rules/allowlist.json",
        "ontology/rules/denylist.json",
        "prose/rules/documents.json",
        "prose/rules/marker_exceptions.json",
        "prose/rules/masking.json",
    ],
)
def test_the_moved_rules_files_are_no_longer_in_the_package(path: str) -> None:
    assert not (REPO / "src" / "landrelease_llm" / path).exists()


# The pinned revisions (owner, 2026-11-10)


def _documents(tokenizer_revision: Any = COMMIT, embedding_revision: Any = COMMIT) -> dict[str, Any]:
    rules: dict[str, Any] = {"tokenizer": "tok", "limit": 400, "documents": []}
    rules["embedding"] = {"model": "emb", "model_id": 1}
    if tokenizer_revision is not None:
        rules["tokenizer_revision"] = tokenizer_revision
    if embedding_revision is not None:
        rules["embedding"]["revision"] = embedding_revision
    return rules


def test_a_full_commit_hash_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _folder(tmp_path, monkeypatch, documents=_documents())
    assert load_ingest_settings() == ("tok", COMMIT, 400)
    assert load_embedding_settings() == ("emb", COMMIT, 1)


@pytest.mark.parametrize("revision", ["main", "0123abc", "0123456789ABCDEF0123456789ABCDEF01234567", None])
def test_a_revision_that_is_not_a_full_commit_hash_is_refused_naming_the_key_not_the_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: str | None
) -> None:
    _folder(tmp_path, monkeypatch, documents=_documents(tokenizer_revision=revision, embedding_revision=revision))
    for load, key in ((load_ingest_settings, "tokenizer_revision"), (load_embedding_settings, "embedding.revision")):
        with pytest.raises(ConfigError) as excinfo:
            load()
        assert key in str(excinfo.value)
        assert revision is None or revision not in str(excinfo.value)


# The example files


#: Objects keyed by data, not by schema: compared by the shape of their first entry, so the example can name its keys
#: as placeholders.
DATA_KEYED = {
    "extraction.json": {"province_aliases", "province_aliases.*", "evaluation.suicide_attack.values"},
    "ontology.json": {"ikmaa_trees", "landmine.attrs_columns", "synonyms.path_columns", "synonyms.facet_columns"},
    "marker_exceptions.json": {""},
    "exceptions.json": {"levels"},
}


def _shape(value: Any, keyed: set[str], path: str = "") -> Any:
    """The keys of every object, nested; a data-keyed object, and a list, as the shape of their first entry."""
    if isinstance(value, dict) and path in keyed:
        return {"*": _shape(next(iter(value.values())), keyed, f"{path}.*".lstrip(".")) if value else None}
    if isinstance(value, dict):
        return {key: _shape(item, keyed, f"{path}.{key}".lstrip(".")) for key, item in value.items()}
    if isinstance(value, list):
        return [_shape(value[0], keyed, path)] if value else []
    return type(value).__name__


@pytest.mark.parametrize("name", sorted(path.name for path in FIXTURES.glob("*.json")))
def test_each_example_file_has_the_schema_of_the_synthetic_rules(name: str) -> None:
    keyed = DATA_KEYED.get(name, set())
    example = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
    fixture = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert _shape(example, keyed) == _shape(fixture, keyed)


def test_the_check_script_reports_rules_that_differ_from_the_pinned_ones() -> None:
    """The session's rules are synthetic, so every one differs from the owner's pinned values."""
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_private_rules.py")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == "0 of 8 equal to the tracked rules before the move"


def test_the_example_folder_names_the_eight_private_files() -> None:
    names = sorted(path.name for path in FIXTURES.glob("*.json"))
    assert sorted(path.name for path in EXAMPLES.glob("*.json")) == names
    assert len(list(FIXTURES.glob("*.json"))) == 8
