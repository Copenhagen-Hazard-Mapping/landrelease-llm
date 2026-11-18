# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Local model only (CHM item 11a, 2026-11-16): the external client and its settings are gone.

The Ask page and `ask --answer` answer with the local model of `answer/rules/answer.json` only; an entry that is not a
local Ollama model on loopback is refused when the rules load, so no question, document passage or key can go to an
external API. The shipped files name no external provider and no key variable; the migrations keep the provider of
answers recorded before (`rag.answer.provider`), so they and their tests are not checked here.

No network, no model.
"""

import ast
import re
from pathlib import Path
from typing import Any

import pytest

from landrelease_llm.answer import models, terminal
from landrelease_llm.answer.prompt import load_answer_rules
from landrelease_llm.database import ConfigError
from landrelease_llm.retrieval.defaults import load_defaults

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "landrelease_llm"
#: Shipped text besides `src/`: what a reader or an operator sees. Not `tests/` and not `migrations/`.
SHIPPED = (
    "README.md",
    "SECURITY.md",
    "PROVENANCE.md",
    ".env.example",
    "pyproject.toml",
    "docs",
    "scripts",
    "private_rules.example",
    "src",
)
PROVIDER = re.compile(r"mistral|openai", re.IGNORECASE)
REMOVED_NAMES = frozenset({"OpenAICompatibleChatModel", "ChatSettings", "PROVIDERS", "MISTRAL", "refuse_keys_in"})
REMOVED_VARIABLES = ("MISTRAL_API_KEY", "LLM_BASE_URL", "LLM_MODEL")


def _shipped_files() -> list[Path]:
    files: list[Path] = []
    for name in SHIPPED:
        path = REPO / name
        files += [path] if path.is_file() else [p for p in sorted(path.rglob("*")) if p.is_file()]
    return [p for p in files if "__pycache__" not in p.parts and ".egg-info" not in str(p) and p.suffix != ".pyc"]


def _names(tree: ast.AST) -> set[str]:
    """Every name a module defines, imports or uses."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef):
            found.add(node.name)
        elif isinstance(node, ast.alias):
            found.add(node.asname or node.name.rsplit(".", 1)[-1])
        elif isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
    return found


def test_no_module_defines_or_imports_the_external_client() -> None:
    assert not (SRC / "answer" / "smoke.py").exists()
    for path in sorted(SRC.rglob("*.py")):
        used = _names(ast.parse(path.read_text(encoding="utf-8")))
        assert not used & REMOVED_NAMES, f"{path.relative_to(REPO)}: {sorted(used & REMOVED_NAMES)}"


def test_no_shipped_file_names_an_external_provider_or_its_settings() -> None:
    for path in _shipped_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        assert not PROVIDER.search(text), f"{path.relative_to(REPO)} names an external provider"
        named = [variable for variable in REMOVED_VARIABLES if variable in text]
        assert not named, f"{path.relative_to(REPO)} names {named}"


#: The test files that may still name an external provider, each for the reason given.
TESTS_NAMING_A_PROVIDER = {
    "test_local_only.py": "the checks of this file",
    "test_extraction_client.py": "the external API's URL, among the base URLs the loopback check refuses",
    "test_migration_0005.py": "answers recorded before the removal, which the migration keeps readable",
    "test_ui_app.py": "the variables the external client read, set to show that the page ignores them",
}


def test_a_test_file_names_an_external_provider_only_for_a_stated_reason() -> None:
    naming = [path.name for path in sorted((REPO / "tests").rglob("*.py")) if PROVIDER.search(path.read_text("utf-8"))]
    assert naming == sorted(TESTS_NAMING_A_PROVIDER)


def test_the_committed_rules_hold_no_external_allowance() -> None:
    assert "external_sensitivity" not in load_answer_rules()


def _with(entry: dict[str, Any]) -> dict[str, Any]:
    rules = load_answer_rules()
    return rules | {"models": rules["models"] | {"other": entry}}


def test_an_entry_with_another_client_is_refused_when_the_rules_load() -> None:
    entry = {"label": "API", "client": "openai_compatible", "sensitivity": ["public"]}
    with pytest.raises(ConfigError, match="client 'openai_compatible' is not one of \\['ollama'\\]"):
        models.model_choices(_with(entry), load_defaults())


@pytest.mark.parametrize("base_url", ["https://llm.example/v1", "http://203.0.113.20:11434"])
def test_a_local_entry_whose_base_url_is_not_loopback_is_refused_when_the_rules_load(base_url: str) -> None:
    entry = load_answer_rules()["models"]["gemma-local"] | {"base_url": base_url}
    with pytest.raises(ConfigError, match="not loopback"):
        models.model_choices(_with(entry), load_defaults())


def test_ask_answer_with_a_non_loopback_entry_exits_2_before_the_embedding_model_loads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Closes the backlog item of 2026-11-13: the refusal was a traceback after the embedding model had loaded."""
    entry = load_answer_rules()["models"]["gemma-local"] | {"base_url": "https://llm.example/v1"}
    monkeypatch.setattr(terminal, "load_answer_rules", lambda: _with(entry))
    monkeypatch.setenv("LANDRELEASE_CODE_REVISION", "abc1234")
    assert terminal.main("q", "en", [], None, "other") == 2
    assert "not loopback" in capsys.readouterr().err


def test_the_environment_example_names_no_key_and_no_external_setting() -> None:
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"API_KEY|LLM_BASE_URL|LLM_MODEL", text)
