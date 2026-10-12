# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's smoke command: one fixed prompt without document text, streamed, and what the API reports.

No network: the fake model, or a configuration refused before any request.
"""

import pytest

from landrelease_llm.answer import smoke
from landrelease_llm.answer.llm import FakeChatModel, Message, Reply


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


def test_a_missing_model_is_refused_before_any_request(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    assert smoke.main([]) == 2
    assert "LLM_MODEL" in capsys.readouterr().err
