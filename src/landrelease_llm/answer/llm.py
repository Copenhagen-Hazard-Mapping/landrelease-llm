# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The chat-model interface (Gate 1, Q1, owner, 2026-10-08): messages in; text, model and token usage out, also as a
stream.

One implementation, `OpenAICompatibleChatModel`, speaks OpenAI-compatible chat completions over `httpx`; it serves
Mistral now and a local server later by the base URL alone. What differs between the two lives in `PROVIDERS`, chosen
by the base URL's host — an unknown host is refused. Every request carries the model from `LLM_MODEL` (no default, no
"latest" alias), temperature 0, at most 800 completion tokens, a 10-second connect timeout and a 60-second timeout
for the reply.

The key (`MISTRAL_API_KEY`) comes from the process environment only; `.env` holding it is refused. It is sent only as
the `Authorization` header and appears in no `repr`, exception message or log record: an error carries the HTTP status
or the class of the transport error, never the response body.

A call that fails before the first token arrives — a connect error or connect timeout, HTTP 429 or a 5xx — is retried
once, for the live demo (owner, 2026-10-09); never after text has started, and nothing else is retried (a timeout of
the reply neither). A stalled connection so costs at most about 20 s.

This module builds no prompt and checks no citation (`prompt.py`, `answer.py`), and it decides nothing about which
chunks may be sent — it only says whether a provider is external.
"""

import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from landrelease_llm.database import ENV_FILE, LOOPBACK_HOSTS, ConfigError, read_env_file

logger = logging.getLogger("landrelease_llm.answer.llm")

BASE_URL_KEY = "LLM_BASE_URL"
MODEL_KEY = "LLM_MODEL"
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
MAX_TOKENS = 800  # completion tokens (Q2)
TIMEOUT_S = 60.0  # seconds, each of read, write and pool (Q2)
CONNECT_TIMEOUT_S = 10.0  # seconds (owner, 2026-10-09)
TRUNCATED = "length"  # the finish reason of a reply cut by the token limit
STREAM_PREFIX = "data: "
STREAM_END = "[DONE]"


@dataclass(frozen=True)
class Provider:
    """What differs between providers. `key_variable` None: the server takes no key. `stream_options` None: usage
    arrives in the stream's last event without asking (Mistral — unverified until the owner's smoke test)."""

    name: str
    external: bool
    key_variable: str | None
    stream_options: Mapping[str, Any] | None


MISTRAL = Provider("mistral", external=True, key_variable="MISTRAL_API_KEY", stream_options=None)
LOCAL = Provider("local", external=False, key_variable=None, stream_options={"include_usage": True})
PROVIDERS: Mapping[str, Provider] = {"api.mistral.ai": MISTRAL} | {host: LOCAL for host in LOOPBACK_HOSTS}
KEY_VARIABLES = frozenset(p.key_variable for p in PROVIDERS.values() if p.key_variable)


class ChatError(RuntimeError):
    """A call that did not return a reply; the message names the provider and the status or error class only."""


class ChatTimeout(ChatError):
    """No reply within the timeout."""


class ChatUnavailable(ChatError):
    """No reply begun: a connect error or connect timeout, HTTP 429 or a 5xx — the failures retried once."""


class ChatConnectTimeout(ChatTimeout, ChatUnavailable):
    """No connection within the connect timeout; retried once like a connect error."""


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Reply:
    """The model as the provider returned it; token counts and finish reason None when the provider reported none."""

    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None

    @property
    def truncated(self) -> bool:
        """Cut by the token limit."""
        return self.finish_reason == TRUNCATED


def _refuse_keys_in(env_file: Path) -> None:
    found = sorted(KEY_VARIABLES & read_env_file(env_file).keys())
    if found:
        raise ConfigError(f"{env_file} holds {found[0]}; remove it — the key is exported in the shell, never in a file")


def _provider(base_url: str) -> Provider:
    parts = urlsplit(base_url)
    provider = PROVIDERS.get(parts.hostname or "")
    if provider is None:
        known = ", ".join(f"'{host}'" for host in sorted(PROVIDERS))
        raise ConfigError(f"{BASE_URL_KEY} host '{parts.hostname}' is not a known provider; the known hosts: {known}")
    if provider.external and parts.scheme != "https":
        raise ConfigError(f"{BASE_URL_KEY} '{base_url}' is an external provider; use https")
    return provider


def _pinned_model(model: str | None) -> str:
    if not model:
        raise ConfigError(
            f"{MODEL_KEY} is not set in the process environment; set a dated model ID — there is no default"
        )
    if "latest" in model.lower():
        raise ConfigError(f"{MODEL_KEY} '{model}' is an alias; set a dated model ID")
    return model


def _api_key(provider: Provider, environ: Mapping[str, str]) -> str | None:
    if provider.key_variable is None:
        return None
    key = environ.get(provider.key_variable)
    if not key:
        raise ConfigError(f"{provider.key_variable} is not set in the process environment; export it in your shell")
    return key


@dataclass(frozen=True)
class ChatSettings:
    base_url: str
    model: str
    provider: Provider
    api_key: str | None = field(default=None, repr=False)
    max_tokens: int = MAX_TOKENS
    timeout_s: float = TIMEOUT_S
    connect_timeout_s: float = CONNECT_TIMEOUT_S

    @classmethod
    def from_environment(cls, environ: Mapping[str, str], env_file: Path = ENV_FILE) -> "ChatSettings":
        """The settings from the process environment `environ`; `env_file` is only checked for a key, never read."""
        _refuse_keys_in(env_file)
        base_url = (environ.get(BASE_URL_KEY) or MISTRAL_BASE_URL).rstrip("/")
        provider = _provider(base_url)
        return cls(base_url, _pinned_model(environ.get(MODEL_KEY)), provider, _api_key(provider, environ))


@dataclass
class _Accumulated:
    """The stream's pieces, model, usage and finish reason, gathered event by event."""

    pieces: list[str] = field(default_factory=list)
    model: str = ""
    usage: Mapping[str, int] = field(default_factory=dict)
    finish: str | None = None

    def add(self, event: Mapping[str, Any]) -> str:
        """The event's text piece, empty when it carries none."""
        self.model = event.get("model") or self.model
        self.usage = event.get("usage") or self.usage
        choices = event.get("choices") or []
        if not choices:
            return ""
        self.finish = choices[0].get("finish_reason") or self.finish
        piece = choices[0].get("delta", {}).get("content") or ""
        self.pieces.append(piece)
        return piece

    def reply(self) -> Reply:
        text = "".join(self.pieces)
        tokens = self.usage.get("prompt_tokens"), self.usage.get("completion_tokens")
        return Reply(text, self.model, *tokens, self.finish)


class ReplyStream:
    """The text pieces as they arrive; `reply` once the stream has been read to its end."""

    def __init__(self, events: Iterator[Mapping[str, Any]]) -> None:
        self._events = events
        self._reply: Reply | None = None

    def __iter__(self) -> Iterator[str]:
        gathered = _Accumulated()
        for event in self._events:
            piece = _checked(gathered.add, event)
            if piece:
                yield piece
        self._reply = gathered.reply()

    @property
    def reply(self) -> Reply:
        if self._reply is None:
            raise RuntimeError("the stream has not been read to its end; iterate it first")
        return self._reply


def _checked(add: Callable[[Mapping[str, Any]], str], event: Mapping[str, Any]) -> str:
    try:
        return add(event)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ChatError(f"unexpected stream event shape: {type(exc).__name__}") from exc


class ChatModel(Protocol):
    def complete(self, messages: Sequence[Message]) -> Reply: ...

    def stream(self, messages: Sequence[Message]) -> ReplyStream: ...


def _payload(messages: Sequence[Message]) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in messages]


def _completion_reply(payload: Mapping[str, Any]) -> Reply:
    try:
        choice = payload["choices"][0]
        usage = payload.get("usage") or {}
        tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        return Reply(choice["message"]["content"], payload["model"], *tokens, choice.get("finish_reason"))
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ChatError(f"unexpected reply shape: {type(exc).__name__}") from exc


def _stream_events(lines: Iterator[str]) -> Iterator[Mapping[str, Any]]:
    """The JSON events of a server-sent event stream, up to `[DONE]`; comments and blank lines skipped."""
    for line in lines:
        if not line.startswith(STREAM_PREFIX):
            continue
        data = line.removeprefix(STREAM_PREFIX).strip()
        if data == STREAM_END:
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError as exc:
            raise ChatError("a stream event is not JSON") from exc


class OpenAICompatibleChatModel:
    """Chat completions at `<base URL>/chat/completions`; `transport` is for tests (`httpx.MockTransport`)."""

    def __init__(self, settings: ChatSettings, transport: httpx.BaseTransport | None = None) -> None:
        self.settings = settings
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self._client = httpx.Client(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.timeout_s, connect=settings.connect_timeout_s),
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"OpenAICompatibleChatModel({self.settings!r})"

    def close(self) -> None:
        self._client.close()

    def _body(self, messages: Sequence[Message]) -> dict[str, Any]:
        model, max_tokens = self.settings.model, self.settings.max_tokens
        return {"model": model, "messages": _payload(messages), "temperature": 0, "max_tokens": max_tokens}

    @contextmanager
    def _errors(self) -> Iterator[None]:
        """Transport errors as `ChatError`, named by class only."""
        name = self.settings.provider.name
        try:
            yield
        except httpx.ConnectError as exc:
            raise ChatUnavailable(f"{name}: {type(exc).__name__}") from exc
        except httpx.ConnectTimeout as exc:
            raise ChatConnectTimeout(f"{name}: no connection within {self.settings.connect_timeout_s:g} s") from exc
        except httpx.TimeoutException as exc:
            raise ChatTimeout(f"{name}: no reply within {self.settings.timeout_s:g} s") from exc
        except httpx.TransportError as exc:
            raise ChatError(f"{name}: {type(exc).__name__}") from exc

    def _check(self, response: httpx.Response) -> None:
        status = response.status_code
        if status == httpx.codes.TOO_MANY_REQUESTS or status >= httpx.codes.INTERNAL_SERVER_ERROR:
            raise ChatUnavailable(f"{self.settings.provider.name}: HTTP {status}")
        if status != httpx.codes.OK:
            raise ChatError(f"{self.settings.provider.name}: HTTP {status}")

    def complete(self, messages: Sequence[Message]) -> Reply:
        """The whole reply; retried once if no reply was begun."""
        try:
            return self._complete_once(messages)
        except ChatUnavailable as error:
            logger.warning("%s; retrying once", error)
            return self._complete_once(messages)

    def _complete_once(self, messages: Sequence[Message]) -> Reply:
        with self._errors():
            response = self._client.post("/chat/completions", json=self._body(messages) | {"stream": False})
        self._check(response)
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ChatError(f"{self.settings.provider.name}: the reply is not JSON") from exc
        reply = _completion_reply(payload)
        logger.debug("chat reply: %s, %s + %s tokens", reply.model, reply.prompt_tokens, reply.completion_tokens)
        return reply

    def stream(self, messages: Sequence[Message]) -> ReplyStream:
        """The reply as it is generated; nothing is sent until the stream is iterated."""
        return ReplyStream(self._events(messages))

    def _events(self, messages: Sequence[Message]) -> Iterator[Mapping[str, Any]]:
        """The stream's events; retried once if it failed before its first event, never after."""
        body = self._body(messages) | {"stream": True}
        if self.settings.provider.stream_options is not None:
            body["stream_options"] = dict(self.settings.provider.stream_options)
        started = False
        try:
            for event in self._events_once(body):
                started = True
                yield event
        except ChatUnavailable as error:
            if started:
                raise
            logger.warning("%s; retrying once", error)
            yield from self._events_once(body)

    def _events_once(self, body: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
        with self._errors(), self._client.stream("POST", "/chat/completions", json=body) as response:
            self._check(response)
            yield from _stream_events(response.iter_lines())


class FakeChatModel:
    """For tests: replies with the scripted `pieces` and keeps every message list it is sent in `sent`."""

    def __init__(self, pieces: Sequence[str], model: str = "fake") -> None:
        self.pieces = list(pieces)
        self.model = model
        self.sent: list[list[Message]] = []

    def complete(self, messages: Sequence[Message]) -> Reply:
        self.sent.append(list(messages))
        return Reply("".join(self.pieces), self.model, 0, 0, "stop")

    def stream(self, messages: Sequence[Message]) -> ReplyStream:
        self.sent.append(list(messages))
        deltas = [{"model": self.model, "choices": [{"delta": {"content": piece}}]} for piece in self.pieces]
        last = {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }
        return ReplyStream(iter([*deltas, last]))
