# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Two repository-wide rules (P5b, Gate 1, owner, 2026-10-15), read from the files, no import of the code:

- no ontology ID in `src/`: no stable ID (three capitals, a hyphen, four digits) in any file, and no interim ID
  (`<scheme>-<vocabulary>:<name>`) in any Python file; real IDs and labels reach the code only at runtime;
- every package `src/` imports directly is declared in `pyproject.toml`, as a dependency or an optional one.

The interim-ID scan leaves out the rules JSON files: the ontology reader's `rules/denylist.json` names one interim ID
on purpose (P2), and is not this phase's to change.
"""

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
STABLE_ID = re.compile(r"\b[A-Z]{3}-\d{4}\b")
INTERIM_ID = re.compile(r"\b[a-z]+-[a-z]+:[A-Za-z]\w*")
OWN = "landrelease_llm"
REQUIREMENT_NAME = re.compile(r"^[A-Za-z0-9._-]+")


def _files(pattern: str) -> list[Path]:
    return sorted(path for path in SRC.rglob(pattern) if path.is_file() and "__pycache__" not in path.parts)


def test_no_stable_id_is_written_in_any_file_of_src() -> None:
    found = [
        f"{path.relative_to(REPO)}: {match}"
        for path in _files("*")
        if path.suffix in {".py", ".json", ".md", ".toml", ".txt"}
        for match in STABLE_ID.findall(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_no_interim_id_is_written_in_any_python_file_of_src() -> None:
    found = [
        f"{path.relative_to(REPO)}: {match}"
        for path in _files("*.py")
        for match in INTERIM_ID.findall(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_the_scans_find_what_they_look_for() -> None:
    assert STABLE_ID.findall("X ABC-0123 SHA-256 ABCD-0123") == ["ABC-0123"]
    assert INTERIM_ID.findall("some-scheme:someNode white-space: nowrap") == ["some-scheme:someNode"]


def _imported(path: Path) -> set[str]:
    """The top-level names of the absolute imports in one module."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared() -> set[str]:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = [
        *project["dependencies"],
        *(r for group in project["optional-dependencies"].values() for r in group),
    ]
    return {_normal(REQUIREMENT_NAME.match(requirement).group(0)) for requirement in requirements}


def test_every_package_imported_directly_by_src_is_declared() -> None:
    third_party = {name for path in _files("*.py") for name in _imported(path)} - set(sys.stdlib_module_names) - {OWN}
    distributions = packages_distributions()
    undeclared = sorted(
        name for name in third_party if not {_normal(dist) for dist in distributions.get(name, [name])} & _declared()
    )
    assert undeclared == []


def test_numpy_and_matplotlib_are_core_dependencies() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core = {_normal(REQUIREMENT_NAME.match(requirement).group(0)) for requirement in project["dependencies"]}
    assert {"numpy", "matplotlib"} <= core
