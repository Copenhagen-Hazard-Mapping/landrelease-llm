# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""F3 (owner, 2026-10-06/08): every command that loads the model or its tokenizer sets `HF_HUB_OFFLINE=1` at its
entry point, before anything imports `transformers` or `huggingface_hub`, so no command contacts the Hugging Face Hub.

Each command is run up to its loader, which is replaced by a stand-in recording the variable at the moment of loading
and then stopping the command. Since `huggingface_hub` reads the variable when it is first imported, a guard imports
each command module in a fresh interpreter and finds none of the three libraries loaded. No model, no database.
"""

import contextlib
import os
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from landrelease_llm import database
from landrelease_llm.answer import answer, ollama, terminal
from landrelease_llm.prose import embed, ingest
from landrelease_llm.retrieval import ask, evaluate, grade

APP = Path(__file__).resolve().parents[1] / "src" / "landrelease_llm" / "ui" / "app.py"
SEEN: list[str | None] = []


class Loaded(Exception):
    """Raised by a stand-in loader: the command got as far as loading the model."""


def _loader(*_args: object) -> None:
    SEEN.append(os.environ.get("HF_HUB_OFFLINE"))
    raise Loaded


def _no_env(monkeypatch: pytest.MonkeyPatch, *modules: object) -> None:
    for module in modules:
        monkeypatch.setattr(module, "read_env_file", dict)
        monkeypatch.setattr(module, "require_dev_url", lambda env: "postgresql://unused")


@pytest.fixture(autouse=True)
def _offline_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    SEEN.clear()


def test_the_ingestion_sets_the_hub_offline_before_it_loads_the_tokenizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _no_env(monkeypatch, ingest)
    monkeypatch.setattr(ingest, "prose_report_dir", lambda env: tmp_path)
    monkeypatch.setattr(ingest, "token_counter", _loader)

    with pytest.raises(Loaded):
        ingest.main()

    assert SEEN == ["1"]


def test_the_embedding_sets_the_hub_offline_before_it_loads_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_env(monkeypatch, embed)
    monkeypatch.setattr(embed, "load_model", _loader)

    with pytest.raises(Loaded):
        embed.main()

    assert SEEN == ["1"]


def test_the_single_question_command_sets_the_hub_offline_before_it_loads_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_env(monkeypatch, ask)
    monkeypatch.setattr(embed, "load_query_encoder", _loader)

    with pytest.raises(Loaded):
        ask.main(["Who is a victim?", "--lang", "en"])

    assert SEEN == ["1"]


def test_the_terminal_answer_sets_the_hub_offline_before_it_loads_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ask --answer` (Gate 1): the code revision and the model settings are checked first, then the model loads."""
    _no_env(monkeypatch, terminal)
    monkeypatch.setenv("LANDRELEASE_CODE_REVISION", "abc1234")
    monkeypatch.setenv("LLM_MODEL", "m-2506")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-hub")
    monkeypatch.setattr(embed, "load_query_encoder", _loader)

    with pytest.raises(Loaded):
        ask.main(["Who is a victim?", "--lang", "en", "--answer"])

    assert SEEN == ["1"]


class WarmLocal:
    """The local model, pinned and loaded: no request to Ollama."""

    def identify(self) -> None:
        return None

    def needs_warm_up(self) -> bool:
        return False


def test_the_interface_sets_the_hub_offline_before_it_loads_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The interface (Gate 1, VA.10), run with Streamlit's test runner up to the first question's model load."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "unset below")  # so that monkeypatch removes what the page sets
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setenv("LANDRELEASE_CODE_REVISION", "abc1234")
    monkeypatch.setenv("LLM_MODEL", "m-2506")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-hub")
    monkeypatch.setattr(database, "read_env_file", lambda: {"UI_DATABASE_URL": "postgresql://u@[::1]:5433/x_test"})
    monkeypatch.setattr(psycopg, "connect", lambda *args, **kwargs: contextlib.nullcontext(None))
    monkeypatch.setattr(answer, "document_types", lambda conn, allowed: {})
    monkeypatch.setattr(answer, "sendable_documents", lambda conn, allowed: [])
    monkeypatch.setattr(embed, "load_query_encoder", _loader)
    monkeypatch.setattr(ollama, "OllamaAnswerModel", lambda settings: WarmLocal())  # package F: the default model
    st.cache_resource.clear()
    page = AppTest.from_file(str(APP), default_timeout=30).run()

    page.chat_input[0].set_value("Who is a victim?").run()

    assert SEEN == ["1"]
    assert len(page.exception) == 1  # the stand-in's `Loaded`: the page got as far as loading the model


def test_the_evaluation_sets_the_hub_offline_before_it_loads_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_env(monkeypatch, evaluate)
    monkeypatch.setattr(embed, "load_query_encoder", _loader)

    with pytest.raises(Loaded):
        evaluate.main(["--query-set", "s", "--code-revision", "abc1234"])

    assert SEEN == ["1"]


def test_the_grading_sets_the_hub_offline_before_it_loads_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_env(monkeypatch, grade)
    monkeypatch.setattr(grade, "questions_file", lambda env: Path("unused"))
    monkeypatch.setattr(grade, "load_questions", lambda path: [])
    monkeypatch.setattr(embed, "load_query_encoder", _loader)

    with pytest.raises(Loaded):
        grade.main(["--query-set", "s", "--author", "owner"])

    assert SEEN == ["1"]


def test_an_explicit_zero_is_kept_so_the_pinned_revision_can_be_fetched_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Owner, 2026-10-08: `HF_HUB_OFFLINE=0` allows the one download of the pinned revision on a new machine."""
    _no_env(monkeypatch, ask)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(embed, "load_query_encoder", _loader)

    with pytest.raises(Loaded):
        ask.main(["Who is a victim?", "--lang", "en"])

    assert SEEN == ["0"]


HUB_LIBRARIES = ("huggingface_hub", "transformers", "sentence_transformers")


@pytest.mark.parametrize(
    "module",
    [
        "landrelease_llm.prose.ingest",
        "landrelease_llm.prose.embed",
        "landrelease_llm.retrieval.ask",
        "landrelease_llm.retrieval.evaluate",
        "landrelease_llm.retrieval.grade",
        "landrelease_llm.answer.terminal",
        "landrelease_llm.ui.app",
    ],
)
def test_importing_a_command_loads_no_hub_library_before_its_main_runs(module: str) -> None:
    """A guard: were one of them imported with the module, the variable set in `main` would come too late."""
    code = f"import sys, {module}; print(','.join(m for m in {HUB_LIBRARIES!r} if m in sys.modules))"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)

    assert result.stdout.strip() == ""
