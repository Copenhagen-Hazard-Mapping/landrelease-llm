# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The Ask page's local model, `answer/ollama.py` (Gate 1 package F; VL.4–VL.11): the request body, the streaming
parse, the refusals, the error mapping, the pinned digest and the warm-up.

No network, no model: every call goes to `httpx.MockTransport`; the clock is a stand-in.
"""

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from landrelease_llm.answer import ollama
from landrelease_llm.answer.llm import ChatError, ChatTimeout, ChatUnavailable, Message, Reply
from landrelease_llm.answer.ollama import OllamaAnswerModel, PromptFilledContext, ThinkingRefused
from landrelease_llm.answer.prompt import FLAG_TRUNCATED, assess, load_answer_rules
from landrelease_llm.database import ConfigError
from landrelease_llm.extraction.client import ModelNotPinned, load_extraction_rules

MODEL = "gemma4-26b:q4km"
PREFIX = "001e5dafc3c7"
MESSAGES = [Message("system", "Fixed instructions."), Message("user", "Sources and a synthetic question.")]
SECRET = "text-the-server-sent-back"


def _entry(**changes: Any) -> dict[str, Any]:
    entry = {
        "name": MODEL,
        "digest_prefix": PREFIX,
        "base_url": "http://127.0.0.1:11434",
        "options": {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 7, "num_ctx": 4096},
        "num_predict": 800,
        "keep_alive": "30m",
        "timeouts_s": {"connect": 10, "reply": 120, "warm_up": 600},
    }
    entry.update(changes)
    return entry


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Recorder:
    """A transport answering each request with the next scripted handler, keeping every request."""

    def __init__(self, *handlers: Callable[[httpx.Request], httpx.Response]) -> None:
        self.handlers = list(handlers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handlers.pop(0)(request)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]


def _lines(*lines: dict[str, Any] | str, status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    text = "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines) + "\n"
    return lambda request: httpx.Response(status, content=text.encode())


def _piece(content: str, **message: Any) -> dict[str, Any]:
    return {"model": MODEL, "message": {"role": "assistant", "content": content, **message}, "done": False}


def _last(**changes: Any) -> dict[str, Any]:
    line = {
        "model": MODEL,
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 1710,
        "eval_count": 42,
    }
    line.update(changes)
    return line


def _raise(exc: type[Exception]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc("synthetic", request=request)

    return handler


def _model(recorder: Recorder, clock: Clock | None = None, **changes: Any) -> OllamaAnswerModel:
    settings = ollama.ollama_settings(_entry(**changes))
    return OllamaAnswerModel(settings, transport=httpx.MockTransport(recorder), clock=clock or Clock())


def _read(model: OllamaAnswerModel) -> tuple[list[str], Reply]:
    stream = model.stream(MESSAGES)
    pieces = list(stream)
    return pieces, stream.reply


# The committed rules


def test_the_committed_local_model_is_pinned_as_the_owner_decided_and_as_the_extraction_pins_it() -> None:
    entry = load_answer_rules()["models"]["gemma-local"]
    extraction = load_extraction_rules()["model"]
    assert (entry["name"], entry["digest_prefix"]) == (extraction["name"], extraction["digest_prefix"])
    assert entry["base_url"] == "http://127.0.0.1:11434"
    assert entry["options"] == {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 20261013, "num_ctx": 16384}
    assert entry["num_predict"] == 800
    assert entry["keep_alive"] == "30m"
    assert entry["timeouts_s"] == {"connect": 10, "reply": 120, "warm_up": 600}
    settings = ollama.ollama_settings(entry)
    assert settings.think is False
    assert (settings.reply_timeout_s, settings.warm_up_timeout_s, settings.connect_timeout_s) == (120.0, 600.0, 10.0)


# The request


def test_the_request_streams_with_thinking_off_at_the_top_level_the_options_and_keep_alive() -> None:
    recorder = Recorder(_lines(_piece("A"), _last()))
    _read(_model(recorder))
    (request,) = recorder.requests
    assert (request.method, request.url.path, request.url.host) == ("POST", "/api/chat", "127.0.0.1")
    assert "authorization" not in request.headers
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [{"role": m.role, "content": m.content} for m in MESSAGES],
        "stream": True,
        "think": False,
        "keep_alive": "30m",
        "options": {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 7, "num_ctx": 4096, "num_predict": 800},
    }


def test_nothing_is_sent_until_the_stream_is_read() -> None:
    recorder = Recorder(_lines(_last()))
    _model(recorder).stream(MESSAGES)
    assert recorder.requests == []


def test_a_base_url_that_is_not_loopback_is_refused_before_any_request() -> None:
    recorder = Recorder()
    with pytest.raises(ConfigError, match="not loopback"):
        _model(recorder, base_url="https://ollama.example.org")
    assert recorder.requests == []


# The reply


def test_the_pieces_arrive_in_order_and_the_last_line_gives_model_tokens_and_finish_reason() -> None:
    recorder = Recorder(_lines(_piece("Cancellation "), _piece("applies [1]."), "", _last()))
    pieces, reply = _read(_model(recorder))
    assert pieces == ["Cancellation ", "applies [1]."]
    assert reply == Reply("Cancellation applies [1].", MODEL, 1710, 42, "stop")


def test_a_reply_cut_by_num_predict_is_flagged_truncated_not_refused() -> None:
    recorder = Recorder(_lines(_piece("Cancellation [1] is"), _last(done_reason="length", eval_count=800)))
    _, reply = _read(_model(recorder))
    assert reply.truncated
    assert FLAG_TRUNCATED in assess(reply, 1, "Not in the sources.").flags


def test_a_reply_carrying_thinking_text_is_refused() -> None:
    recorder = Recorder(_lines(_piece("", thinking="Let me reason."), _piece("A [1]."), _last()))
    with pytest.raises(ThinkingRefused, match="thinking") as caught:
        _read(_model(recorder))
    assert "reason" not in str(caught.value)


def test_an_empty_or_blank_thinking_field_is_no_thinking() -> None:
    recorder = Recorder(_lines(_piece("A ", thinking=""), _piece("[1].", thinking="  \n"), _last()))
    assert _read(_model(recorder))[0] == ["A ", "[1]."]


def test_a_prompt_that_reached_num_ctx_is_refused_after_the_text() -> None:
    recorder = Recorder(_lines(_piece("A [1]."), _last(prompt_eval_count=4096)))
    stream = _model(recorder).stream(MESSAGES)
    seen = []
    with pytest.raises(PromptFilledContext, match="num_ctx 4096"):
        seen.extend(stream)
    assert seen == ["A [1]."]
    recorder = Recorder(_lines(_piece("A [1]."), _last(prompt_eval_count=4095)))
    assert _read(_model(recorder))[1].prompt_tokens == 4095


@pytest.mark.parametrize("line", [json.dumps({"error": SECRET}), f"not json {SECRET}", json.dumps([SECRET])])
def test_an_error_line_or_a_line_that_is_not_a_json_object_is_a_chat_error_naming_no_text(line: str) -> None:
    recorder = Recorder(_lines(_piece("A"), line))
    with pytest.raises(ChatError) as caught:
        _read(_model(recorder))
    assert SECRET not in str(caught.value)
    assert len(recorder.requests) == 1


# Errors and the retry


def test_http_503_before_the_first_line_is_retried_once() -> None:
    recorder = Recorder(_lines("busy", status=503), _lines(_piece("A [1]."), _last()))
    assert _read(_model(recorder))[0] == ["A [1]."]
    assert len(recorder.requests) == 2


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_second_unavailable_reply_is_raised_with_its_status_only(status: int) -> None:
    recorder = Recorder(_lines(SECRET, status=status), _lines(SECRET, status=status))
    with pytest.raises(ChatUnavailable, match=f"HTTP {status}") as caught:
        _read(_model(recorder))
    assert SECRET not in str(caught.value)
    assert len(recorder.requests) == 2


def test_a_connect_error_is_retried_once() -> None:
    recorder = Recorder(_raise(httpx.ConnectError), _lines(_piece("A"), _last()))
    assert _read(_model(recorder))[0] == ["A"]
    assert len(recorder.requests) == 2


@pytest.mark.parametrize("status", [400, 404])
def test_a_client_error_is_a_chat_error_and_not_retried(status: int) -> None:
    recorder = Recorder(_lines(SECRET, status=status))
    with pytest.raises(ChatError, match=f"HTTP {status}") as caught:
        _read(_model(recorder))
    assert not isinstance(caught.value, ChatUnavailable)
    assert SECRET not in str(caught.value)
    assert len(recorder.requests) == 1


def test_a_reply_timeout_is_a_chat_timeout_of_120_s_and_not_retried() -> None:
    recorder = Recorder(_raise(httpx.ReadTimeout))
    with pytest.raises(ChatTimeout, match="120 s") as caught:
        _read(_model(recorder))
    assert not isinstance(caught.value, ChatUnavailable)
    assert len(recorder.requests) == 1


class Broken(httpx.SyncByteStream):
    """One line, then the connection drops."""

    def __iter__(self) -> Iterator[bytes]:
        yield (json.dumps(_piece("A")) + "\n").encode()
        raise httpx.ConnectError("synthetic")


def test_a_failure_after_the_first_line_is_not_retried() -> None:
    recorder = Recorder(lambda request: httpx.Response(200, stream=Broken()))
    with pytest.raises(ChatUnavailable):
        _read(_model(recorder))
    assert len(recorder.requests) == 1


def test_the_reply_timeout_and_the_connect_timeout_are_sent_with_the_request() -> None:
    recorder = Recorder(_lines(_last()))
    _read(_model(recorder))
    timeout = recorder.requests[0].extensions["timeout"]
    assert (timeout["read"], timeout["connect"]) == (120.0, 10.0)


# The pinned digest


def _tags(digest: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, json={"models": [{"name": MODEL, "digest": digest}]})


def test_identify_refuses_a_digest_without_the_pinned_prefix_and_sends_no_chat() -> None:
    recorder = Recorder(_tags("ffffffffffff" + "0" * 52))
    with pytest.raises(ModelNotPinned, match=PREFIX):
        _model(recorder).identify()
    assert [request.url.path for request in recorder.requests] == ["/api/tags"]


def test_identify_accepts_the_pinned_prefix() -> None:
    show = lambda request: httpx.Response(200, json={"details": {}, "model_info": {}})  # noqa: E731
    version = lambda request: httpx.Response(200, json={"version": "0.0.0-fake"})  # noqa: E731
    recorder = Recorder(_tags(PREFIX + "0" * 52), show, version)
    assert _model(recorder).identify().digest.startswith(PREFIX)


# The warm-up


def test_the_warm_up_sends_the_answer_options_and_keep_alive_with_the_600_s_timeout() -> None:
    recorder = Recorder(lambda request: httpx.Response(200, json={"model": MODEL, "done": True}), _lines(_last()))
    model = _model(recorder)
    model.warm_up()
    _read(model)
    warm, chat = recorder.bodies()
    assert warm["messages"] == [] and warm["stream"] is False
    assert (warm["options"], warm["keep_alive"]) == (chat["options"], chat["keep_alive"])
    assert recorder.requests[0].extensions["timeout"]["read"] == 600.0


def test_a_warm_up_is_needed_first_and_again_once_the_last_request_is_older_than_keep_alive() -> None:
    clock = Clock()
    ok = lambda request: httpx.Response(200, json={"model": MODEL, "done": True})  # noqa: E731
    model = _model(Recorder(ok, _lines(_last())), clock)
    assert model.needs_warm_up()
    model.warm_up()
    clock.now += 1800
    assert not model.needs_warm_up()
    _read(model)  # a request keeps the model loaded: keep_alive counts from it
    clock.now += 1800
    assert not model.needs_warm_up()
    clock.now += 1
    assert model.needs_warm_up()


def test_a_failed_request_also_counts_as_the_last_request() -> None:
    clock = Clock()
    model = _model(Recorder(_lines("bad", status=400)), clock)
    with pytest.raises(ChatError):
        _read(model)
    assert not model.needs_warm_up()


@pytest.mark.parametrize(("text", "seconds"), [("30m", 1800.0), ("90s", 90.0), ("1h", 3600.0)])
def test_keep_alive_is_read_in_seconds(text: str, seconds: float) -> None:
    assert ollama.keep_alive_s(text) == seconds


@pytest.mark.parametrize("text", ["30", "-1", "1.5h", "30 m", ""])
def test_a_keep_alive_that_is_not_a_whole_number_of_units_is_refused(text: str) -> None:
    with pytest.raises(ConfigError, match="keep_alive"):
        ollama.keep_alive_s(text)
