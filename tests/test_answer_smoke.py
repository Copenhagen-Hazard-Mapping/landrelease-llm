# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's smoke command: one fixed prompt without document text, streamed, and what the API reports.

No network: the fake model, or a configuration refused before any request.
"""

from pathlib import Path

import pytest

from landrelease_llm.answer import llm, smoke
from landrelease_llm.answer.llm import ChatError, FakeChatModel, Message, Reply

MISTRAL_URL = "https://api.mistral.ai/v1"


def test_the_smoke_prompt_is_fixed_and_holds_no_document_text() -> None:
    assert smoke.SMOKE_MESSAGES == (
        Message("system", "You are a connection test. Answer in one short sentence."),
        Message("user", "Name three colours of a rainbow."),
    )


def test_the_smoke_run_streams_the_fixed_prompt_and_reports_what_the_api_returned() -> None:
    fake = FakeChatModel(["Red, ", "orange and yellow."], model="fake-2026")
    lines: list[str] = []
    smoke.run(fake, lines.append)
    assert fake.sent == [list(smoke.SMOKE_MESSAGES)]
    assert lines == [
        "model: fake-2026",
        "characters received: 23",
        "finish reason: stop",
        "tokens: prompt 0, completion 0",
    ]


def test_missing_usage_is_reported_as_missing() -> None:
    assert smoke.report(Reply("Red.", "m-2506", None, None, None)) == [
        "model: m-2506",
        "characters received: 4",
        "finish reason: missing",
        "tokens: prompt missing, completion missing",
    ]


def test_the_report_names_the_reasoning_effort_sent_and_the_reasoning_dropped() -> None:
    """Phase 9 (owner, 2026-11-12): to confirm the reasoning fix against the API, counts only, never the reasoning."""
    reply = Reply("Red.", "mistral-large-4-0", 9, 40, "stop", reasoning_chars=120)
    assert smoke.report(reply, "low")[-2:] == ["reasoning_effort sent: low", "reasoning dropped: 120 characters"]
    assert smoke.report(reply, "none")[-1] == "reasoning_effort sent: none"
    assert len(smoke.report(reply, None)) == 4


class Closable(FakeChatModel):
    def close(self) -> None:
        pass


def test_the_smoke_command_reports_the_effort_the_table_gives_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setenv("LLM_MODEL", "mistral-large-4-0")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    monkeypatch.setenv("LLM_BASE_URL", MISTRAL_URL)
    monkeypatch.setattr(smoke, "OpenAICompatibleChatModel", lambda settings: Closable(["Red."], settings.model))
    assert smoke.main([]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "reasoning_effort sent: low",
        "reasoning dropped: 0 characters",
    ]


def test_a_missing_model_is_refused_before_any_request(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    monkeypatch.setenv("LLM_BASE_URL", MISTRAL_URL)
    assert smoke.main([]) == 2
    assert "LLM_MODEL" in capsys.readouterr().err


class Refusing:
    """A model whose provider refused the request with HTTP 400 and a message."""

    def __init__(self, settings: object) -> None:
        pass

    def stream(self, messages: object) -> object:
        error = ChatError("mistral: HTTP 400")
        error.provider_message = "top_p must be 1 when using greedy sampling."
        raise error

    def close(self) -> None:
        pass


def test_a_refused_request_prints_the_providers_message(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Owner, 2026-10-12: not only "HTTP 400"; the answer record still stores only the error class."""
    monkeypatch.setenv("LLM_MODEL", "mistral-large-4-0")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    monkeypatch.setenv("LLM_BASE_URL", MISTRAL_URL)
    monkeypatch.setattr(smoke, "OpenAICompatibleChatModel", Refusing)
    assert smoke.main([]) == 1
    assert capsys.readouterr().err == (
        "failed: mistral: HTTP 400\nprovider's message: top_p must be 1 when using greedy sampling.\n"
    )


def test_the_smoke_command_takes_the_model_from_env_file(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    """Owner, 2026-10-12: `LLM_MODEL` in `.env` reaches every entry point; here it gets as far as the request."""
    env_file = tmp_path / ".env"
    env_file.write_text(f"LLM_MODEL=mistral-large-4-0\nLLM_BASE_URL={MISTRAL_URL}\n")
    monkeypatch.setattr(llm, "ENV_FILE", env_file)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    seen: list[str] = []
    monkeypatch.setattr(smoke, "OpenAICompatibleChatModel", lambda settings: seen.append(settings.model) or Refusing(0))
    assert smoke.main([]) == 1
    assert seen == ["mistral-large-4-0"]


def test_without_llm_base_url_no_request_is_made(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Owner, 2026-11-13 (M-11): the smoke command reaches an external API only when `LLM_BASE_URL` names it."""
    monkeypatch.setenv("LLM_MODEL", "mistral-large-4-0")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    made: list[object] = []
    monkeypatch.setattr(smoke, "OpenAICompatibleChatModel", lambda settings: made.append(settings))
    assert smoke.main([]) == 2
    assert "LLM_BASE_URL is not set" in capsys.readouterr().err
    assert made == []
