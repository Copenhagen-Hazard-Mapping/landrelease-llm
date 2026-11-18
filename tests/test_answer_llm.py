# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The chat-model interface's shared types: the reply, the stream of text pieces, the errors and the fake model.

The external client these tests used to cover is gone (CHM item 11a, 2026-11-16); its requests, settings, key
handling, retries and reasoning handling went with it. What every local client relies on is tested here on events in
the shared shape; the local client's own requests are tested in `test_answer_ollama.py` and `test_extraction_client.py`.

No network, no model.
"""

from collections.abc import Iterator

import pytest

from landrelease_llm.answer.llm import (
    ChatConnectTimeout,
    ChatError,
    ChatTimeout,
    ChatUnavailable,
    FakeChatModel,
    Message,
    Reply,
    ReplyStream,
)

MODEL = "local-model-1"
MESSAGES = [Message("system", "Answer from the sources."), Message("user", "What is cancellation?")]


def _delta(text: object, finish: str | None = None) -> dict:
    return {"model": MODEL, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}


def _last(usage: dict | None = None) -> dict:
    event: dict = {"model": MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return event | ({"usage": usage} if usage else {})


def _stream(*events: dict) -> ReplyStream:
    return ReplyStream(iter(events))


def test_a_stream_yields_its_text_pieces_and_ends_with_model_and_usage() -> None:
    stream = _stream(_delta("Cancellation "), _delta("is [1]."), _last({"prompt_tokens": 120, "completion_tokens": 4}))
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert stream.reply == Reply("Cancellation is [1].", MODEL, 120, 4, "stop")
    assert stream.reply.truncated is False


def test_a_stream_cut_by_the_token_limit_is_marked_truncated() -> None:
    stream = _stream(_delta("Cancellation "), _delta("is", finish="length"))
    list(stream)
    assert stream.reply == Reply("Cancellation is", MODEL, None, None, "length")
    assert stream.reply.truncated is True


def test_the_reply_of_an_unfinished_stream_is_refused() -> None:
    stream = _stream(_delta("Cancellation "), _last())
    with pytest.raises(RuntimeError):
        _ = stream.reply


def test_a_stream_without_usage_reports_the_tokens_as_missing_and_does_not_fail() -> None:
    stream = _stream(_delta("Cancellation "), _delta("is [1].", finish="stop"))
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert (stream.reply.prompt_tokens, stream.reply.completion_tokens) == (None, None)


def test_an_event_without_choices_adds_no_text_and_unknown_fields_are_ignored() -> None:
    stream = _stream({"model": MODEL, "extra": 1}, _delta("Cancellation."), _last())
    assert list(stream) == ["Cancellation."]


@pytest.mark.parametrize("content", [[{"type": "text", "text": "x"}], {"text": "x"}, 7])
def test_content_that_is_not_text_is_refused_as_an_unexpected_shape(content: object) -> None:
    with pytest.raises(ChatError, match="unexpected stream event shape: TypeError"):
        list(_stream(_delta(content)))


def test_a_malformed_event_is_refused_as_an_unexpected_shape() -> None:
    with pytest.raises(ChatError, match="unexpected stream event shape"):
        list(_stream({"choices": ["not an object"]}))


def test_the_stream_sends_nothing_until_it_is_iterated() -> None:
    pulled: list[int] = []

    def events() -> Iterator[dict]:
        pulled.append(1)
        yield _last()

    stream = ReplyStream(events())
    assert pulled == []
    list(stream)
    assert pulled == [1]


def test_a_connect_timeout_is_both_a_timeout_and_a_failure_before_any_reply() -> None:
    """The local clients retry `ChatUnavailable` once and report `ChatTimeout` as a timeout."""
    assert issubclass(ChatConnectTimeout, ChatTimeout) and issubclass(ChatConnectTimeout, ChatUnavailable)
    assert issubclass(ChatTimeout, ChatError) and issubclass(ChatUnavailable, ChatError)


def test_the_fake_model_records_what_it_is_sent_and_replies_as_scripted() -> None:
    fake = FakeChatModel(["Cancellation ", "is [1]."], model="fake-2026")
    assert fake.complete(MESSAGES) == Reply("Cancellation is [1].", "fake-2026", 0, 0, "stop")
    stream = fake.stream(MESSAGES)
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert stream.reply == Reply("Cancellation is [1].", "fake-2026", 0, 0, "stop")
    assert fake.sent == [list(MESSAGES), list(MESSAGES)]
