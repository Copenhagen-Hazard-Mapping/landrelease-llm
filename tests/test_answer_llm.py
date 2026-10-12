# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The chat-model interface: settings from the environment, the key kept out of every output, the request sent.

No network: every model call goes to `httpx.MockTransport` or to `FakeChatModel`.
"""

import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from landrelease_llm.answer import llm
from landrelease_llm.answer.llm import ChatError, ChatSettings, ChatTimeout, FakeChatModel, Message, Reply
from landrelease_llm.database import ConfigError

FAKE_KEY = "sk-FAKE-recognisable-7f3a9c"
MISTRAL_URL = "https://api.mistral.ai/v1"
LOCAL_URL = "http://127.0.0.1:8080/v1"
MODEL = "mistral-small-2506"
MESSAGES = [Message("system", "Answer from the sources."), Message("user", "What is cancellation?")]


def _environ(**changes: str) -> dict[str, str]:
    environ = {"LLM_BASE_URL": MISTRAL_URL, "LLM_MODEL": MODEL, "MISTRAL_API_KEY": FAKE_KEY}
    environ.update(changes)
    return {key: value for key, value in environ.items() if value}


def _settings(tmp_path: Path, **changes: str) -> ChatSettings:
    return ChatSettings.from_environment(_environ(**changes), tmp_path / ".env")


def _completion(content: str = "Cancellation is [1].", finish: str = "stop") -> dict:
    return {
        "model": "mistral-small-2506",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 7, "total_tokens": 127},
    }


def _sse(*events: dict) -> bytes:
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _delta(text: str, finish: str | None = None) -> dict:
    return {
        "model": "mistral-small-2506",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}],
    }


STREAM_BODY = _sse(
    _delta("Cancellation "),
    _delta("is [1]."),
    {
        "model": "mistral-small-2506",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 4, "total_tokens": 124},
    },
)


class Recorder:
    """A fake transport that keeps every request and answers with `respond`."""

    def __init__(self, respond: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._respond = respond

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._respond(request)

    def body(self) -> dict:
        return json.loads(self.requests[-1].content)


def _model(settings: ChatSettings, recorder: Recorder) -> llm.OpenAICompatibleChatModel:
    return llm.OpenAICompatibleChatModel(settings, transport=httpx.MockTransport(recorder))


def _json_reply(payload: dict, status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, json=payload)


def _stream_reply(body: bytes) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


# Settings


def test_settings_come_from_the_process_environment(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert (settings.base_url, settings.model, settings.api_key) == (MISTRAL_URL, MODEL, FAKE_KEY)
    assert (settings.max_tokens, settings.timeout_s, settings.connect_timeout_s) == (800, 60.0, 10.0)
    assert settings.provider.name == "mistral"
    assert settings.provider.external is True


def test_the_model_has_no_default_and_its_absence_is_refused_naming_the_variable(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, LLM_MODEL="")
    assert "LLM_MODEL" in str(excinfo.value)


def test_the_base_url_defaults_to_mistral(tmp_path: Path) -> None:
    assert _settings(tmp_path, LLM_BASE_URL="").base_url == MISTRAL_URL


@pytest.mark.parametrize("model", ["mistral-small-latest", "latest"])
def test_a_latest_alias_is_refused_naming_it(tmp_path: Path, model: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, LLM_MODEL=model)
    assert f"'{model}'" in str(excinfo.value)


def test_a_key_in_dotenv_is_refused_naming_the_file_never_the_value(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"MISTRAL_API_KEY={FAKE_KEY}\n")
    with pytest.raises(ConfigError) as excinfo:
        ChatSettings.from_environment(_environ(), env_file)
    assert str(env_file) in str(excinfo.value)
    assert "MISTRAL_API_KEY" in str(excinfo.value)
    assert FAKE_KEY not in str(excinfo.value)


def test_a_missing_key_for_mistral_is_refused_naming_the_variable(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, MISTRAL_API_KEY="")
    assert "MISTRAL_API_KEY" in str(excinfo.value)
    assert "process environment" in str(excinfo.value)


def test_an_unknown_host_is_refused_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, LLM_BASE_URL="https://llm.example.org/v1")
    assert "'llm.example.org'" in str(excinfo.value)


def test_mistral_over_plain_http_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, LLM_BASE_URL="http://api.mistral.ai/v1")
    assert "https" in str(excinfo.value)


def test_a_local_server_needs_no_key_and_is_not_external(tmp_path: Path) -> None:
    settings = _settings(tmp_path, LLM_BASE_URL=LOCAL_URL, MISTRAL_API_KEY="")
    assert (settings.provider.name, settings.provider.external, settings.api_key) == ("local", False, None)


# The key in no output


def test_the_key_appears_in_no_repr(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = _model(settings, Recorder(_json_reply(_completion())))
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in repr(model)


def _chain(error: BaseException | None) -> Iterator[BaseException]:
    while error is not None:
        yield error
        error = error.__cause__ or error.__context__


def test_the_key_appears_in_no_exception_even_when_the_server_echoes_it(tmp_path: Path) -> None:
    echo = Recorder(lambda request: httpx.Response(401, text=f"bad key {request.headers['authorization']}"))
    with pytest.raises(ChatError) as excinfo:
        _model(_settings(tmp_path), echo).complete(MESSAGES)
    assert "401" in str(excinfo.value)
    for error in _chain(excinfo.value):
        assert FAKE_KEY not in str(error)
        assert FAKE_KEY not in repr(error)


def test_the_key_appears_in_no_log_record(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    settings = _settings(tmp_path)
    _model(settings, Recorder(_json_reply(_completion()))).complete(MESSAGES)
    list(_model(settings, Recorder(_stream_reply(STREAM_BODY))).stream(MESSAGES))
    with pytest.raises(ChatError):
        _model(settings, Recorder(_json_reply({"error": FAKE_KEY}, status=500))).complete(MESSAGES)
    assert caplog.records
    for record in caplog.records:
        assert FAKE_KEY not in record.getMessage()
        assert FAKE_KEY not in repr(record.args)


# The request sent


def test_every_request_carries_the_model_temperature_zero_and_the_token_limit(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    recorder = Recorder(_json_reply(_completion()))
    _model(settings, recorder).complete(MESSAGES)
    streamed = Recorder(_stream_reply(STREAM_BODY))
    list(_model(settings, streamed).stream(MESSAGES))
    for sent in (recorder, streamed):
        body = sent.body()
        assert (body["model"], body["temperature"], body["max_tokens"]) == (MODEL, 0, 800)
        assert body["messages"] == [
            {"role": "system", "content": "Answer from the sources."},
            {"role": "user", "content": "What is cancellation?"},
        ]
    assert recorder.body()["stream"] is False
    assert streamed.body()["stream"] is True


def test_the_request_goes_to_the_chat_endpoint_with_the_key_as_bearer(tmp_path: Path) -> None:
    recorder = Recorder(_json_reply(_completion()))
    _model(_settings(tmp_path), recorder).complete(MESSAGES)
    request = recorder.requests[-1]
    assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"


def test_a_local_server_gets_no_authorization_header_and_asks_for_usage_in_the_stream(tmp_path: Path) -> None:
    recorder = Recorder(_stream_reply(STREAM_BODY))
    list(_model(_settings(tmp_path, LLM_BASE_URL=LOCAL_URL, MISTRAL_API_KEY=""), recorder).stream(MESSAGES))
    assert "authorization" not in recorder.requests[-1].headers
    assert recorder.body()["stream_options"] == {"include_usage": True}


def test_mistral_gets_no_stream_options(tmp_path: Path) -> None:
    recorder = Recorder(_stream_reply(STREAM_BODY))
    list(_model(_settings(tmp_path), recorder).stream(MESSAGES))
    assert "stream_options" not in recorder.body()


def test_the_connect_timeout_is_10_seconds_and_the_reply_timeout_60(tmp_path: Path) -> None:
    recorder = Recorder(_json_reply(_completion()))
    _model(_settings(tmp_path), recorder).complete(MESSAGES)
    assert recorder.requests[-1].extensions["timeout"] == {"connect": 10.0, "read": 60.0, "write": 60.0, "pool": 60.0}


def test_a_timeout_raises_chat_timeout(tmp_path: Path) -> None:
    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ChatTimeout):
        _model(_settings(tmp_path), Recorder(hang)).complete(MESSAGES)


# The reply


def test_complete_returns_text_model_as_returned_and_usage(tmp_path: Path) -> None:
    reply = _model(_settings(tmp_path), Recorder(_json_reply(_completion()))).complete(MESSAGES)
    assert reply == Reply("Cancellation is [1].", "mistral-small-2506", 120, 7, "stop")
    assert reply.truncated is False


def test_a_reply_cut_by_the_token_limit_is_marked_truncated(tmp_path: Path) -> None:
    reply = _model(_settings(tmp_path), Recorder(_json_reply(_completion(finish="length")))).complete(MESSAGES)
    assert reply.truncated is True


def test_streaming_yields_text_pieces_and_ends_with_model_and_usage(tmp_path: Path) -> None:
    stream = _model(_settings(tmp_path), Recorder(_stream_reply(STREAM_BODY))).stream(MESSAGES)
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert stream.reply == Reply("Cancellation is [1].", "mistral-small-2506", 120, 4, "stop")
    assert stream.reply.truncated is False


def test_a_stream_cut_by_the_token_limit_is_marked_truncated(tmp_path: Path) -> None:
    body = _sse(_delta("Cancellation "), _delta("is", finish="length"))
    stream = _model(_settings(tmp_path), Recorder(_stream_reply(body))).stream(MESSAGES)
    list(stream)
    assert stream.reply == Reply("Cancellation is", "mistral-small-2506", None, None, "length")
    assert stream.reply.truncated is True


def test_the_reply_of_an_unfinished_stream_is_refused(tmp_path: Path) -> None:
    stream = _model(_settings(tmp_path), Recorder(_stream_reply(STREAM_BODY))).stream(MESSAGES)
    with pytest.raises(RuntimeError):
        _ = stream.reply


def test_a_failed_stream_raises_chat_error_with_the_status(tmp_path: Path) -> None:
    stream = _model(_settings(tmp_path), Recorder(_json_reply({"error": "busy"}, status=503))).stream(MESSAGES)
    with pytest.raises(ChatError) as excinfo:
        list(stream)
    assert "503" in str(excinfo.value)


# The fake model


def test_the_fake_model_records_what_it_is_sent_and_replies_as_scripted() -> None:
    fake = FakeChatModel(["Cancellation ", "is [1]."], model="fake-2026")
    assert fake.complete(MESSAGES) == Reply("Cancellation is [1].", "fake-2026", 0, 0, "stop")
    stream = fake.stream(MESSAGES)
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert stream.reply == Reply("Cancellation is [1].", "fake-2026", 0, 0, "stop")
    assert fake.sent == [list(MESSAGES), list(MESSAGES)]


# One retry before the first token (owner, 2026-10-09)


class Sequenced:
    """Answers each request with the next of `responses`; a callable entry raises instead."""

    def __init__(self, *responses: Callable[[httpx.Request], httpx.Response]) -> None:
        self.recorder = Recorder(self._next)
        self._responses = list(responses)

    def _next(self, request: httpx.Request) -> httpx.Response:
        return self._responses.pop(0)(request)


def _status(code: int) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(code, json={"error": "x"})


def _refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _time_out_connecting(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectTimeout("timed out", request=request)


def _time_out_reading(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize(
    "failure", [_status(429), _status(500), _status(503), _refuse_connection, _time_out_connecting]
)
def test_a_call_failing_before_any_reply_is_retried_once(tmp_path: Path, failure: Callable) -> None:
    sequenced = Sequenced(failure, _json_reply(_completion()))
    reply = _model(_settings(tmp_path), sequenced.recorder).complete(MESSAGES)
    assert reply.text == "Cancellation is [1]."
    assert len(sequenced.recorder.requests) == 2


def test_a_second_failure_is_given_up_after_two_requests(tmp_path: Path) -> None:
    sequenced = Sequenced(_status(503), _status(429))
    with pytest.raises(ChatError) as excinfo:
        _model(_settings(tmp_path), sequenced.recorder).complete(MESSAGES)
    assert "429" in str(excinfo.value)
    assert len(sequenced.recorder.requests) == 2


@pytest.mark.parametrize("failure", [_status(400), _status(401), _time_out_reading])
def test_other_failures_are_not_retried(tmp_path: Path, failure: Callable) -> None:
    sequenced = Sequenced(failure, _json_reply(_completion()))
    with pytest.raises(ChatError):
        _model(_settings(tmp_path), sequenced.recorder).complete(MESSAGES)
    assert len(sequenced.recorder.requests) == 1


def test_a_stream_failing_before_its_first_piece_is_retried_once(tmp_path: Path) -> None:
    sequenced = Sequenced(_status(503), _stream_reply(STREAM_BODY))
    stream = _model(_settings(tmp_path), sequenced.recorder).stream(MESSAGES)
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert len(sequenced.recorder.requests) == 2


def test_a_stream_failing_after_its_first_piece_is_not_retried(tmp_path: Path) -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            yield f"data: {json.dumps(_delta('Cancellation '))}\n\n".encode()
            raise httpx.RemoteProtocolError("peer closed connection", request=request)

        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})

    sequenced = Sequenced(broken, _stream_reply(STREAM_BODY))
    stream = iter(_model(_settings(tmp_path), sequenced.recorder).stream(MESSAGES))
    assert next(stream) == "Cancellation "
    with pytest.raises(ChatError):
        next(stream)
    assert len(sequenced.recorder.requests) == 1


def test_a_stream_without_usage_reports_the_tokens_as_missing_and_does_not_fail(tmp_path: Path) -> None:
    body = _sse(_delta("Cancellation "), _delta("is [1].", finish="stop"))
    stream = _model(_settings(tmp_path), Recorder(_stream_reply(body))).stream(MESSAGES)
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert (stream.reply.prompt_tokens, stream.reply.completion_tokens) == (None, None)


def test_a_second_connect_timeout_is_given_up_as_a_timeout_after_two_requests(tmp_path: Path) -> None:
    sequenced = Sequenced(_time_out_connecting, _time_out_connecting)
    with pytest.raises(ChatTimeout) as excinfo:
        _model(_settings(tmp_path), sequenced.recorder).complete(MESSAGES)
    assert "10 s" in str(excinfo.value)
    assert len(sequenced.recorder.requests) == 2


def test_a_stream_whose_connection_times_out_is_retried_once(tmp_path: Path) -> None:
    sequenced = Sequenced(_time_out_connecting, _stream_reply(STREAM_BODY))
    stream = _model(_settings(tmp_path), sequenced.recorder).stream(MESSAGES)
    assert list(stream) == ["Cancellation ", "is [1]."]
    assert len(sequenced.recorder.requests) == 2
