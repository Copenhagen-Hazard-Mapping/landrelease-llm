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


def test_the_model_and_the_base_url_come_from_env_file_when_the_process_has_none(tmp_path: Path) -> None:
    """Owner, 2026-10-12: one `.env` line sets the model for every entry point; the key stays process-only."""
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODEL=mistral-large-4-0\nLLM_BASE_URL=http://127.0.0.1:8080/v1\n")
    settings = ChatSettings.from_environment({"MISTRAL_API_KEY": FAKE_KEY}, env_file)
    assert (settings.model, settings.base_url, settings.provider.name) == ("mistral-large-4-0", LOCAL_URL, "local")


def test_a_value_in_the_process_environment_wins_over_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODEL=mistral-large-4-0\nLLM_BASE_URL=http://127.0.0.1:8080/v1\n")
    settings = ChatSettings.from_environment(_environ(LLM_MODEL="mistral-medium-2604"), env_file)
    assert (settings.model, settings.base_url) == ("mistral-medium-2604", MISTRAL_URL)


def test_a_model_in_neither_place_is_refused_naming_both(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, LLM_MODEL="")
    assert "LLM_MODEL is not set in .env or in the process environment" in str(excinfo.value)


def test_the_entry_points_read_the_settings_env_file_and_the_tests_never_the_developers() -> None:
    """The interface, `ask --answer` and the smoke command call `from_environment` without a file: `llm.ENV_FILE`,
    which the suite points at an absent file (`conftest.py`)."""
    from landrelease_llm import database

    assert llm.ENV_FILE != database.ENV_FILE
    assert not llm.ENV_FILE.exists()


@pytest.mark.parametrize(
    "environ", [_environ(LLM_BASE_URL=""), _environ() | {"LLM_BASE_URL": ""}], ids=["unset", "empty"]
)
def test_a_missing_base_url_is_refused_rather_than_taken_to_be_the_mistral_api(tmp_path: Path, environ: dict) -> None:
    """Owner, 2026-11-13 (M-11): an external API is reached only when the operator names it in `LLM_BASE_URL`."""
    with pytest.raises(ConfigError, match="LLM_BASE_URL is not set"):
        ChatSettings.from_environment(environ, tmp_path / ".env")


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
    assert env_file.name in str(excinfo.value)
    assert str(env_file.parent) not in str(excinfo.value)  # M-18: the file name only, never the home directory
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


# Step 5a: the request parameters the chosen models need (owner, 2026-10-12)

# Recorded by the owner on 2026-10-12: mistral-large-4-0 streamed with temperature 0, top_p 1, reasoning_effort "none".
LARGE_4_STREAM = (
    'data: {"id":"2e7799828595457c94d5af3fc0258562","object":"chat.completion.chunk","created":1791795534,'
    '"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"role":"assistant","content":""},'
    '"finish_reason":null}]}\n'
    "\n"
    'data: {"id":"2e7799828595457c94d5af3fc0258562","object":"chat.completion.chunk","created":1791795534,'
    '"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":null,'
    '"logprobs":null,"prompt_logprobs":null}],"p":"abcdefghijklmnopqrs"}\n'
    "\n"
    'data: {"id":"2e7799828595457c94d5af3fc0258562","object":"chat.completion.chunk","created":1791795534,'
    '"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop",'
    '"logprobs":null,"prompt_logprobs":null}],"usage":{"prompt_tokens":7,"total_tokens":9,"completion_tokens":2,'
    '"prompt_tokens_details":{"cached_tokens":0},"service_tier":"standard"},"p":"abcdefghij"}\n'
    "\n"
    "data: [DONE]\n"
)
# The shape of the owner's non-streamed reply without reasoning_effort; no stream with thinking was recorded.
THINKING = [{"type": "thinking", "thinking": [{"type": "text", "text": "The user wants"}], "closed": True}]
GREEDY_ERROR = {
    "object": "error",
    "message": "top_p must be 1 when using greedy sampling.",
    "type": "invalid_request_greedy_sampling",
    "param": None,
    "code": "3054",
    "raw_status_code": 400,
}


def test_every_request_sends_top_p_1_with_temperature_0(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    recorder, streamed = Recorder(_json_reply(_completion())), Recorder(_stream_reply(STREAM_BODY))
    _model(settings, recorder).complete(MESSAGES)
    list(_model(settings, streamed).stream(MESSAGES))
    for sent in (recorder, streamed):
        assert (sent.body()["temperature"], sent.body()["top_p"]) == (0, 1)


def test_reasoning_effort_is_set_only_for_the_models_of_the_table() -> None:
    """Phase 9 (owner, 2026-11-12): Mistral now refuses "none" for mistral-large-4-0 ("supported values: high, low,
    medium"), so it gets the lowest it accepts and its reasoning is dropped; mistral-medium-2604 keeps "none"."""
    assert llm.REASONING_EFFORT == {"mistral-large-4-0": "low", "mistral-medium-2604": "none"}


@pytest.mark.parametrize(
    ("model", "effort"),
    [("mistral-large-4-0", "low"), ("mistral-medium-2604", "none"), ("mistral-large-2512", None), (MODEL, None)],
)
def test_reasoning_effort_is_sent_per_the_table_and_otherwise_not_at_all(
    tmp_path: Path, model: str, effort: str | None
) -> None:
    settings = _settings(tmp_path, LLM_MODEL=model)
    recorder, streamed = Recorder(_json_reply(_completion())), Recorder(_stream_reply(STREAM_BODY))
    _model(settings, recorder).complete(MESSAGES)
    list(_model(settings, streamed).stream(MESSAGES))
    for sent in (recorder, streamed):
        assert sent.body().get("reasoning_effort", None) == effort
        assert ("reasoning_effort" in sent.body()) is (effort is not None)


def test_the_recorded_large_4_stream_gives_its_text_finish_reason_and_usage(tmp_path: Path) -> None:
    """Unknown fields (`p`, `logprobs`, `service_tier`) are ignored; the empty first and last pieces yield nothing."""
    model = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_stream_reply(LARGE_4_STREAM.encode())))
    stream = model.stream(MESSAGES)
    assert list(stream) == ["OK"]
    assert stream.reply == Reply("OK", "mistral-large-4-0", 7, 2, "stop")


def test_a_streamed_thinking_chunk_is_refused_naming_the_model_and_the_reasoning(tmp_path: Path) -> None:
    thinking = {"model": "mistral-large-4-0", "choices": [{"index": 0, "delta": {"content": THINKING}}]}
    body = _sse(thinking, _delta("", finish="length"))
    stream = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_stream_reply(body))).stream(MESSAGES)
    with pytest.raises(ChatError) as excinfo:
        list(stream)
    assert type(excinfo.value) is ChatError
    assert str(excinfo.value) == (
        "mistral: model 'mistral-large-4-0' sent reasoning (a thinking chunk) instead of answer text: the token limit"
        " was reached during reasoning"
    )
    assert "The user wants" not in str(excinfo.value)


def test_a_model_name_from_the_reply_reaches_the_refusal_escaped(tmp_path: Path) -> None:
    """M-24 follow-up: the name is the provider's text; the message is printed (`ask --answer`) and logged."""
    thinking = {"model": "m\x1b[2J\r", "choices": [{"index": 0, "delta": {"content": THINKING}}]}
    stream = _model(_settings(tmp_path), Recorder(_stream_reply(_sse(thinking)))).stream(MESSAGES)
    with pytest.raises(ChatError) as excinfo:
        list(stream)
    assert "model 'm\\x1b[2J\\r' sent reasoning" in str(excinfo.value)


def test_a_thinking_chunk_in_a_whole_reply_is_refused_the_same_way(tmp_path: Path) -> None:
    payload = _completion() | {"model": "mistral-large-4-0"}
    payload["choices"][0]["message"]["content"] = THINKING
    model = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_json_reply(payload)))
    with pytest.raises(ChatError) as excinfo:
        model.complete(MESSAGES)
    assert "'mistral-large-4-0' sent reasoning" in str(excinfo.value)


# Phase 9 (owner, 2026-11-12): a model sent a reasoning effort other than "none" has its reasoning dropped, never
# kept as text; every other model's reasoning is refused as before. The streamed shape with reasoning on was never
# recorded: thinking chunks in a list, text as a string or as text chunks, both accepted.
TEXT_CHUNK = [{"type": "text", "text": "Cancellation is [1]."}]


def _thinking_delta(content: list) -> dict:
    return {"model": "mistral-large-4-0", "choices": [{"index": 0, "delta": {"content": content}}]}


@pytest.mark.parametrize("text_event", [_delta("Cancellation is [1].", "stop"), _thinking_delta(TEXT_CHUNK)])
def test_a_reasoning_model_s_thinking_is_dropped_and_only_its_answer_text_kept(tmp_path: Path, text_event) -> None:
    body = _sse(_thinking_delta(THINKING), text_event, _delta("", finish="stop"))
    settings = _settings(tmp_path, LLM_MODEL="mistral-large-4-0")
    stream = _model(settings, Recorder(_stream_reply(body))).stream(MESSAGES)
    assert list(stream) == ["Cancellation is [1]."]
    assert stream.reply.text == "Cancellation is [1]."
    assert stream.reply.reasoning_chars == len("The user wants")
    assert "The user wants" not in repr(stream.reply)


def test_thinking_and_text_in_one_whole_reply_keep_the_text_only(tmp_path: Path) -> None:
    payload = _completion() | {"model": "mistral-large-4-0"}
    payload["choices"][0]["message"]["content"] = THINKING + TEXT_CHUNK
    model = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_json_reply(payload)))
    reply = model.complete(MESSAGES)
    assert (reply.text, reply.reasoning_chars) == ("Cancellation is [1].", len("The user wants"))


def test_reasoning_with_only_blank_text_is_refused_as_reasoning_instead_of_an_answer(tmp_path: Path) -> None:
    body = _sse(_thinking_delta(THINKING), _delta("  \n", finish="length"))
    stream = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_stream_reply(body))).stream(MESSAGES)
    with pytest.raises(ChatError, match="'mistral-large-4-0' sent reasoning \\(a thinking chunk\\) instead of answer"):
        list(stream)


@pytest.mark.parametrize("model", ["mistral-medium-2604", "mistral-large-2512", MODEL])
def test_a_model_without_a_reasoning_effort_above_none_is_still_refused_its_thinking(tmp_path: Path, model) -> None:
    """The protection as before: even with answer text after it, a thinking chunk is refused, never dropped."""
    body = _sse(_thinking_delta(THINKING), _delta("Cancellation is [1].", "stop"))
    stream = _model(_settings(tmp_path, LLM_MODEL=model), Recorder(_stream_reply(body))).stream(MESSAGES)
    with pytest.raises(ChatError, match="sent reasoning"):
        list(stream)


def test_an_unknown_chunk_type_is_refused_as_an_unexpected_shape(tmp_path: Path) -> None:
    body = _sse(_thinking_delta([{"type": "image_url", "image_url": "x"}]))
    stream = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_stream_reply(body))).stream(MESSAGES)
    with pytest.raises(ChatError, match="unexpected stream event shape"):
        list(stream)


def test_a_4xx_keeps_the_providers_message_apart_from_the_error_text(tmp_path: Path) -> None:
    """For the smoke command (owner, 2026-10-12); the error text, which the record never stores, stays the status."""
    settings = _settings(tmp_path, LLM_MODEL="mistral-large-4-0")
    with pytest.raises(ChatError) as whole:
        _model(settings, Recorder(_json_reply(GREEDY_ERROR, status=400))).complete(MESSAGES)
    with pytest.raises(ChatError) as streamed:
        list(_model(settings, Recorder(_json_reply(GREEDY_ERROR, status=400))).stream(MESSAGES))
    for excinfo in (whole, streamed):
        assert str(excinfo.value) == "mistral: HTTP 400"
        assert excinfo.value.provider_message == "top_p must be 1 when using greedy sampling."


def test_the_providers_message_is_none_for_a_5xx_or_a_body_without_one_and_never_holds_the_key(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    cases = [
        Recorder(_json_reply({"message": "busy"}, status=503)),
        Recorder(lambda request: httpx.Response(400, text="not json")),
        Recorder(_json_reply({"message": f"bad key {FAKE_KEY}"}, status=401)),
    ]
    messages = []
    for recorder in cases:
        with pytest.raises(ChatError) as excinfo:
            _model(settings, recorder).complete(MESSAGES)
        messages.append(excinfo.value.provider_message)
    assert messages == [None, None, "bad key [key removed]"]


@pytest.mark.parametrize(("base_url", "proxied"), [(LOCAL_URL, False), (MISTRAL_URL, True)])
def test_proxy_variables_apply_to_the_mistral_api_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base_url: str, proxied: bool
) -> None:
    """M-01 and D1: a local server is reached directly; the Mistral API, which carries public text only, may need the
    network's proxy."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    model = llm.OpenAICompatibleChatModel(_settings(tmp_path, LLM_BASE_URL=base_url))
    try:
        url = httpx.URL(f"{base_url}/chat/completions")
        assert (model._client._transport_for_url(url) is not model._client._transport) is proxied
    finally:
        model.close()


def test_an_external_base_url_without_https_is_refused_without_its_userinfo(tmp_path: Path) -> None:
    """M-18: `LLM_BASE_URL` could carry `user:password@`; the message names the URL without it."""
    with pytest.raises(ConfigError) as excinfo:
        _settings(tmp_path, LLM_BASE_URL="http://fake-user:fake-pw@api.mistral.ai/v1")
    assert "http://api.mistral.ai/v1" in str(excinfo.value)
    assert "fake-user" not in str(excinfo.value)
    assert "fake-pw" not in str(excinfo.value)


# Phase 9, after the fix (owner, 2026-11-12): Large 4's reasoning counts toward max_tokens (smoke run: 234 completion
# tokens for 24 characters), and one question used all 800 before any text (failed call 168).


def test_large_4_gets_the_answer_budget_of_every_other_model_plus_a_reasoning_budget(tmp_path: Path) -> None:
    assert llm.REASONING_TOKENS == {"mistral-large-4-0": 3200}
    large_4 = _settings(tmp_path, LLM_MODEL="mistral-large-4-0")
    assert large_4.max_tokens == llm.MAX_TOKENS + 3200 == 4000
    for model in ("mistral-medium-2604", "mistral-large-2512", MODEL):
        assert _settings(tmp_path, LLM_MODEL=model).max_tokens == llm.MAX_TOKENS == 800
    recorder, streamed = Recorder(_json_reply(_completion())), Recorder(_stream_reply(STREAM_BODY))
    _model(large_4, recorder).complete(MESSAGES)
    list(_model(large_4, streamed).stream(MESSAGES))
    assert [sent.body()["max_tokens"] for sent in (recorder, streamed)] == [4000, 4000]


def test_only_reasoning_cut_by_the_token_limit_says_so_in_a_whole_reply_too(tmp_path: Path) -> None:
    payload = _completion(finish="length") | {"model": "mistral-large-4-0"}
    payload["choices"][0]["message"]["content"] = THINKING
    model = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_json_reply(payload)))
    with pytest.raises(ChatError) as excinfo:
        model.complete(MESSAGES)
    assert str(excinfo.value).endswith("instead of answer text: the token limit was reached during reasoning")


def test_only_reasoning_without_the_token_limit_keeps_the_general_message(tmp_path: Path) -> None:
    body = _sse(_thinking_delta(THINKING), _delta("", finish="stop"))
    stream = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_stream_reply(body))).stream(MESSAGES)
    with pytest.raises(ChatError) as excinfo:
        list(stream)
    assert str(excinfo.value) == (
        "mistral: model 'mistral-large-4-0' sent reasoning (a thinking chunk) instead of answer text"
    )


def _documented(content: object, finish: str | None = None, usage: dict | None = None) -> dict:
    event = {"model": "mistral-large-4-0", "choices": [{"index": 0, "delta": {"content": content}}]}
    event["choices"][0]["finish_reason"] = finish
    return event | ({"usage": usage} if usage else {})


def _think(text: str, closed: bool = False) -> dict:
    return {"type": "thinking", "thinking": [{"type": "text", "text": text}]} | ({"closed": True} if closed else {})


def test_the_documented_reasoning_stream_keeps_the_first_text_after_the_closing_think_chunk(tmp_path: Path) -> None:
    """Mistral's reasoning page: a list with a ThinkChunk, then one list with the closing ThinkChunk and the first
    TextChunk, then plain strings."""
    body = _sse(
        _documented([_think("Colours of")]),
        _documented([_think(" a rainbow.", closed=True), {"type": "text", "text": "Red"}]),
        _documented(", orange"),
        _documented(" and yellow.", "stop", {"prompt_tokens": 20, "completion_tokens": 30}),
    )
    stream = _model(_settings(tmp_path, LLM_MODEL="mistral-large-4-0"), Recorder(_stream_reply(body))).stream(MESSAGES)
    assert list(stream) == ["Red", ", orange", " and yellow."]
    expected = Reply("Red, orange and yellow.", "mistral-large-4-0", 20, 30, "stop", len("Colours of a rainbow."))
    assert stream.reply == expected
