# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction's Ollama client (P5b, group 1): the request body, the model pinned by its digest, the loopback-only
guard, the thinking rule, refused replies kept raw, and the single retry.

No network: every call goes to `httpx.MockTransport`.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from landrelease_llm.answer.llm import ChatError, ChatTimeout, ChatUnavailable, Message
from landrelease_llm.database import ConfigError
from landrelease_llm.extraction import client
from landrelease_llm.extraction.client import (
    ModelNotPinned,
    OllamaChatModel,
    OllamaSettings,
    ReplyInvalid,
    ReplyTruncated,
    ThinkingNotEmpty,
)

MODEL = "gemma4-26b:q4km"
DIGEST = "001e5dafc3c7" + "a" * 52
MESSAGES = [Message("system", "Fixed instructions."), Message("user", "A synthetic description.")]


class Legs(BaseModel):
    legs: int
    colour: str


def _rules(**changes: Any) -> dict[str, Any]:
    rules = {
        "model": {"name": MODEL, "digest_prefix": "001e5dafc3c7", "base_url": "http://127.0.0.1:11434"},
        "think": False,
        "options": {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 7, "num_ctx": 4096},
        "num_predict": {"think_off": 512, "think_on": 2048},
        "timeouts_s": {"connect": 10, "reply_think_off": 120, "reply_think_on": 300, "warm_up": 600},
        "keep_alive": "30m",
    }
    rules.update(changes)
    return rules


def _chat_reply(content: str = '{"legs": 4, "colour": "grey"}', **changes: Any) -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    if "thinking" in changes:
        message["thinking"] = changes.pop("thinking")
    reply = {
        "model": MODEL,
        "message": message,
        "done": True,
        "done_reason": "stop",
        "total_duration": 3_000_000_000,
        "load_duration": 10_000_000,
        "prompt_eval_count": 120,
        "prompt_eval_duration": 200_000_000,
        "eval_count": 20,
        "eval_duration": 2_500_000_000,
    }
    reply.update(changes)
    return reply


class Recorder:
    """A transport that answers each request with the next scripted handler and keeps every request."""

    def __init__(self, *handlers: Callable[[httpx.Request], httpx.Response]) -> None:
        self.handlers = list(handlers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handlers.pop(0)(request)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]


def _json(payload: dict[str, Any], status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, json=payload)


def _model(recorder: Recorder, **changes: Any) -> OllamaChatModel:
    settings = OllamaSettings.from_rules(_rules(**changes))
    return OllamaChatModel(settings, transport=httpx.MockTransport(recorder))


def _raise(exc: type[Exception]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc("synthetic", request=request)

    return handler


# The rules file


def test_rules_file_pins_the_model_and_switches_thinking_off() -> None:
    rules = client.load_extraction_rules()
    assert rules["model"] == {"name": MODEL, "digest_prefix": "001e5dafc3c7", "base_url": "http://127.0.0.1:11434"}
    assert rules["think"] is False
    assert {key: rules["options"][key] for key in ("temperature", "top_k", "top_p")} == {
        "temperature": 0,
        "top_k": 1,
        "top_p": 1,
    }
    assert isinstance(rules["options"]["seed"], int)
    assert isinstance(rules["options"]["num_ctx"], int)
    assert rules["timeouts_s"]["connect"] == 10
    assert rules["timeouts_s"]["reply_think_off"] == 120
    assert rules["timeouts_s"]["reply_think_on"] == 300


def test_rules_file_gives_settings_without_error() -> None:
    settings = OllamaSettings.from_rules(client.load_extraction_rules())
    assert settings.base_url == "http://127.0.0.1:11434"
    assert settings.think is False


def test_settings_take_num_predict_and_timeout_by_the_thinking_switch() -> None:
    off = OllamaSettings.from_rules(_rules())
    on = OllamaSettings.from_rules(_rules(think=True))
    assert (off.num_predict, off.reply_timeout_s) == (512, 120.0)
    assert (on.num_predict, on.reply_timeout_s) == (2048, 300.0)
    assert off.connect_timeout_s == 10.0


def test_settings_refuse_a_think_value_that_is_not_true_or_false() -> None:
    with pytest.raises(ConfigError, match="think"):
        OllamaSettings.from_rules(_rules(think="false"))


# The loopback-only guard


NOT_LOOPBACK = ["https://api.mistral.ai/v1", "http://203.0.113.20:11434", "http://ollama.example:11434"]


@pytest.mark.parametrize("url", NOT_LOOPBACK)
def test_a_base_url_that_is_not_loopback_is_refused_before_any_request(url: str) -> None:
    recorder = Recorder()
    rules = _rules(model={"name": MODEL, "digest_prefix": "001e5dafc3c7", "base_url": url})
    with pytest.raises(ConfigError, match="loopback"):
        OllamaChatModel(OllamaSettings.from_rules(rules), transport=httpx.MockTransport(recorder))
    assert recorder.requests == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_a_loopback_base_url_is_accepted(url: str) -> None:
    rules = _rules(model={"name": MODEL, "digest_prefix": "001e5dafc3c7", "base_url": url})
    model = OllamaChatModel(OllamaSettings.from_rules(rules), transport=httpx.MockTransport(Recorder()))
    assert model.settings.base_url == url


# The request body


def test_request_carries_model_messages_schema_and_fixed_options_with_thinking_off() -> None:
    recorder = Recorder(_json(_chat_reply()))
    _model(recorder).chat(MESSAGES, Legs)
    assert recorder.requests[0].url.path == "/api/chat"
    assert recorder.bodies() == [
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Fixed instructions."},
                {"role": "user", "content": "A synthetic description."},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "format": Legs.model_json_schema(),
            "options": {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 7, "num_ctx": 4096, "num_predict": 512},
        }
    ]


def test_request_with_thinking_on_carries_think_true_and_the_higher_num_predict() -> None:
    recorder = Recorder(_json(_chat_reply(thinking="Four legs, grey.")))
    _model(recorder, think=True).chat(MESSAGES, Legs)
    body = recorder.bodies()[0]
    assert body["think"] is True
    assert body["options"]["num_predict"] == 2048


# The model pinned by its digest


def _identity_handlers(digest: str = DIGEST) -> list[Callable[[httpx.Request], httpx.Response]]:
    tags = {"models": [{"name": "other:7b", "digest": "ffff" * 16}, {"name": MODEL, "digest": digest}]}
    show = {
        "details": {"quantization_level": "Q4_K_M", "family": "gemma4"},
        "model_info": {"general.architecture": "gemma4", "gemma4.context_length": 262144},
    }
    return [_json(tags), _json(show), _json({"version": "0.12.3"})]


def test_identify_returns_digest_quantisation_context_length_and_version() -> None:
    recorder = Recorder(*_identity_handlers())
    identity = _model(recorder).identify()
    assert identity == client.ModelIdentity(MODEL, DIGEST, "Q4_K_M", 262144, "0.12.3")
    assert [(r.method, r.url.path) for r in recorder.requests] == [
        ("GET", "/api/tags"),
        ("POST", "/api/show"),
        ("GET", "/api/version"),
    ]
    assert json.loads(recorder.requests[1].content) == {"model": MODEL}


def test_identify_refuses_a_digest_with_another_prefix() -> None:
    recorder = Recorder(*_identity_handlers(digest="001e5dafc3c8" + "a" * 52))
    with pytest.raises(ModelNotPinned, match="001e5dafc3c8.*001e5dafc3c7"):
        _model(recorder).identify()
    assert len(recorder.requests) == 1


def test_a_digest_from_the_tags_reaches_the_refusal_escaped() -> None:
    """M-24 follow-up: the digest is Ollama's text, shown in the refusal."""
    recorder = Recorder(*_identity_handlers(digest="\x1b]52;c;x\x07" + "a" * 52))
    with pytest.raises(ModelNotPinned) as excinfo:
        _model(recorder).identify()
    assert "has digest \\x1b]52;c;x\\x07a" in str(excinfo.value)
    assert "\x1b" not in str(excinfo.value)


def test_identify_refuses_a_model_missing_from_the_tags() -> None:
    recorder = Recorder(_json({"models": [{"name": "other:7b", "digest": DIGEST}]}))
    with pytest.raises(ModelNotPinned, match="gemma4-26b:q4km.*not in /api/tags"):
        _model(recorder).identify()


WARM = {"model": MODEL, "message": {"role": "assistant", "content": ""}, "done": True}


def test_warm_up_sends_the_model_with_no_messages_and_the_runs_options_and_keep_alive() -> None:
    recorder = Recorder(_json(WARM))
    _model(recorder).warm_up()
    assert recorder.requests[0].url.path == "/api/chat"
    assert recorder.bodies() == [
        {
            "model": MODEL,
            "messages": [],
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 7, "num_ctx": 4096, "num_predict": 512},
        }
    ]


@pytest.mark.parametrize("think", [False, True])
def test_warm_up_and_chat_send_the_same_options_and_keep_alive_so_the_model_loads_once(think: bool) -> None:
    recorder = Recorder(_json(WARM), _json(_chat_reply(thinking="Four legs." if think else "")))
    model = _model(recorder, think=think)
    model.warm_up()
    model.chat(MESSAGES, Legs)
    warm, chat = recorder.bodies()
    assert warm["options"] == chat["options"]
    assert warm["options"]["num_ctx"] == 4096
    assert warm["keep_alive"] == chat["keep_alive"] == "30m"


def test_the_rules_file_keeps_the_model_loaded_for_thirty_minutes() -> None:
    assert client.load_extraction_rules()["keep_alive"] == "30m"


# The thinking rule


@pytest.mark.parametrize("changes", [{}, {"thinking": ""}, {"thinking": " \n\t "}])
def test_thinking_off_accepts_a_missing_empty_or_whitespace_thinking_field(changes: dict[str, str]) -> None:
    reply = _model(Recorder(_json(_chat_reply(**changes)))).chat(MESSAGES, Legs)
    assert reply.value == Legs(legs=4, colour="grey")


def test_thinking_off_refuses_a_reply_with_thinking_text_and_keeps_it_raw() -> None:
    with pytest.raises(ThinkingNotEmpty) as caught:
        _model(Recorder(_json(_chat_reply(thinking="Let me count.")))).chat(MESSAGES, Legs)
    assert caught.value.raw.thinking == "Let me count."
    assert caught.value.raw.content == '{"legs": 4, "colour": "grey"}'


def test_thinking_on_stores_the_thinking_text_beside_the_reply() -> None:
    reply = _model(Recorder(_json(_chat_reply(thinking="Four legs, grey."))), think=True).chat(MESSAGES, Legs)
    assert reply.raw.thinking == "Four legs, grey."
    assert reply.value == Legs(legs=4, colour="grey")


# Replies refused, kept raw, never repaired


def test_reply_keeps_counts_and_durations_as_ollama_sent_them() -> None:
    raw = _model(Recorder(_json(_chat_reply()))).chat(MESSAGES, Legs).raw
    assert (raw.done_reason, raw.prompt_eval_count, raw.eval_count) == ("stop", 120, 20)
    assert raw.durations_ns == {
        "total_duration": 3_000_000_000,
        "load_duration": 10_000_000,
        "prompt_eval_duration": 200_000_000,
        "eval_duration": 2_500_000_000,
    }


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"legs": 4, "colour": "grey"}\n```',
        "Four legs, grey.",
        '{"legs": "four", "colour": "grey"}',
        '{"legs": 4}',
    ],
)
def test_a_fenced_non_json_or_off_schema_reply_is_refused_and_kept_raw(content: str) -> None:
    with pytest.raises(ReplyInvalid) as caught:
        _model(Recorder(_json(_chat_reply(content)))).chat(MESSAGES, Legs)
    assert caught.value.raw.content == content


def test_a_reply_cut_by_num_predict_is_refused_as_truncated() -> None:
    with pytest.raises(ReplyTruncated, match="done_reason 'length'"):
        _model(Recorder(_json(_chat_reply(done_reason="length")))).chat(MESSAGES, Legs)


def test_a_prompt_that_reaches_num_ctx_is_refused_as_truncated() -> None:
    with pytest.raises(ReplyTruncated, match="4096"):
        _model(Recorder(_json(_chat_reply(prompt_eval_count=4096)))).chat(MESSAGES, Legs)


def test_a_prompt_one_below_num_ctx_is_accepted() -> None:
    reply = _model(Recorder(_json(_chat_reply(prompt_eval_count=4095)))).chat(MESSAGES, Legs)
    assert reply.raw.prompt_eval_count == 4095


def test_a_reply_body_that_is_not_json_is_a_chat_error() -> None:
    recorder = Recorder(lambda request: httpx.Response(200, content=b"not json"))
    with pytest.raises(ChatError, match="not JSON"):
        _model(recorder).chat(MESSAGES, Legs)


def test_a_reply_without_a_message_is_a_chat_error_naming_the_shape() -> None:
    with pytest.raises(ChatError, match="unexpected reply shape"):
        _model(Recorder(_json({"model": MODEL, "done": True}))).chat(MESSAGES, Legs)


def test_a_refused_reply_is_a_chat_error_but_not_unavailable() -> None:
    assert issubclass(ReplyInvalid, ChatError)
    assert not issubclass(ReplyInvalid, ChatUnavailable)


# The single retry before a reply begins


def test_a_connect_error_is_retried_once() -> None:
    recorder = Recorder(_raise(httpx.ConnectError), _json(_chat_reply()))
    reply = _model(recorder).chat(MESSAGES, Legs)
    assert reply.value.legs == 4
    assert len(recorder.requests) == 2


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_429_or_5xx_twice_is_unavailable_after_two_requests(status: int) -> None:
    recorder = Recorder(_json({}, status), _json({}, status))
    with pytest.raises(ChatUnavailable, match=f"HTTP {status}"):
        _model(recorder).chat(MESSAGES, Legs)
    assert len(recorder.requests) == 2


def test_a_4xx_is_not_retried() -> None:
    recorder = Recorder(_json({"error": "model not found"}, 404))
    with pytest.raises(ChatError, match="HTTP 404") as caught:
        _model(recorder).chat(MESSAGES, Legs)
    assert not isinstance(caught.value, ChatUnavailable)
    assert len(recorder.requests) == 1


def test_a_reply_timeout_is_not_retried() -> None:
    recorder = Recorder(_raise(httpx.ReadTimeout))
    with pytest.raises(ChatTimeout, match="120 s"):
        _model(recorder).chat(MESSAGES, Legs)
    assert len(recorder.requests) == 1


def test_a_refused_reply_is_not_retried() -> None:
    recorder = Recorder(_json(_chat_reply("Four legs, grey.")))
    with pytest.raises(ReplyInvalid):
        _model(recorder).chat(MESSAGES, Legs)
    assert len(recorder.requests) == 1


def test_identify_is_retried_once_after_a_connect_error() -> None:
    recorder = Recorder(_raise(httpx.ConnectError), *_identity_handlers())
    assert _model(recorder).identify().quantisation == "Q4_K_M"
    assert len(recorder.requests) == 4


def test_errors_name_the_class_and_never_the_body() -> None:
    recorder = Recorder(_json({"error": "secret body text"}, 400))
    with pytest.raises(ChatError) as caught:
        _model(recorder).chat(MESSAGES, Legs)
    assert "secret body text" not in str(caught.value)


def test_the_ollama_client_ignores_proxy_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """M-01: a proxy in the environment never sees a request to the local model (internal text in plain HTTP)."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    model = OllamaChatModel(OllamaSettings.from_rules(_rules()))
    try:
        url = httpx.URL("http://127.0.0.1:11434/api/chat")
        assert model._client._transport_for_url(url) is model._client._transport
    finally:
        model.close()
