# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The chat-model interface (Gate 1, Q1, owner, 2026-10-08): messages in; text, model and token usage out, also as a
stream.

One implementation, `OpenAICompatibleChatModel`, speaks OpenAI-compatible chat completions over `httpx`; it serves
Mistral now and a local server later by the base URL alone. What differs between the two lives in `PROVIDERS`, chosen
by the base URL's host — an unknown host is refused. Every request carries the model from `LLM_MODEL` (no default, no
"latest" alias), temperature 0 with top_p 1, at most 800 completion tokens (plus the model's `REASONING_TOKENS`), a
10-second connect timeout and a 60-second timeout for the reply. A model in `REASONING_EFFORT` also gets its
`reasoning_effort`; no other model gets one — not a
setting, so the model ID and the code revision recorded with an answer fix its request completely (owner, 2026-10-12).
Reasoning (a `thinking` chunk) is never answer text: from a model sent an effort other than "none" it is dropped and
only counted (Phase 9, owner, 2026-11-12), from any other model it is refused; a reply with reasoning and no answer
text is refused either way. Unknown fields of an event are ignored.

`LLM_MODEL` and `LLM_BASE_URL` come from `.env` or the process environment, which wins (owner, 2026-10-12), so one
`.env` line sets the model for every entry point. Neither has a default: without `LLM_BASE_URL` no request is made,
so an external API is reached only when the operator names it (owner, 2026-11-13, M-11). The key (`MISTRAL_API_KEY`)
comes from the process environment only; `.env` holding it is refused. It is sent only as the `Authorization` header
and appears in no `repr`, exception message or log record: an error carries the HTTP status or the class of the
transport error, never the response body. On a 4xx the provider's own message is kept apart, in
`ChatError.provider_message` with the key removed, for the smoke command to print; it is in no error text and no
record.

A call that fails before the first token arrives — a connect error or connect timeout, HTTP 429 or a 5xx — is retried
once, for the live demo (owner, 2026-10-09); never after text has started, and nothing else is retried (a timeout of
the reply neither). A stalled connection so costs at most about 20 s.

This module builds no prompt and checks no citation (`prompt.py`, `answer.py`), and it decides nothing about which
chunks may be sent — it only says whether a provider is external. It is over 500 lines since Phase 9 (the dropped
reasoning): the request and both reply shapes belong to one client, and a split would only move the parsing.
"""

import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx

from landrelease_llm.database import ENV_FILE, LOOPBACK_HOSTS, ConfigError, read_env_file
from landrelease_llm.safe_text import terminal_safe

logger = logging.getLogger("landrelease_llm.answer.llm")

BASE_URL_KEY = "LLM_BASE_URL"
MODEL_KEY = "LLM_MODEL"
MAX_TOKENS = 800  # completion tokens (Q2)
TIMEOUT_S = 60.0  # seconds, each of read, write and pool (Q2)
CONNECT_TIMEOUT_S = 10.0  # seconds (owner, 2026-10-09)
TRUNCATED = "length"  # the finish reason of a reply cut by the token limit
STREAM_PREFIX = "data: "
STREAM_END = "[DONE]"
# The models that get a reasoning effort (owner, 2026-10-12): mistral-large-4-0 reasons by default and then sends a
# `thinking` chunk instead of text; mistral-large-2512 refuses the parameter (HTTP 400, "not enabled for this model").
# Since Phase 9 (owner, 2026-11-12) Mistral refuses "none" for mistral-large-4-0 ("supported values: high, low,
# medium"): it gets "low", and its reasoning is dropped.
REASONING_EFFORT: Mapping[str, str] = {"mistral-large-4-0": "low", "mistral-medium-2604": "none"}
NO_REASONING = "none"
# Completion tokens for reasoning on top of MAX_TOKENS (Phase 9, owner, 2026-11-12): Mistral counts reasoning toward
# max_tokens (smoke: 234 completion tokens for 24 characters), and one question's reasoning at "low" used all 800
# before any text. 3200 is four times the most reasoning seen (at least 800).
REASONING_TOKENS: Mapping[str, int] = {"mistral-large-4-0": 3200}
CUT_IN_REASONING = "the token limit was reached during reasoning"
THINKING = "thinking"
TEXT = "text"
PROVIDER_MESSAGE_CHARS = 500
KEY_REMOVED = "[key removed]"


@dataclass(frozen=True)
class Provider:
    """What differs between providers. `key_variable` None: the server takes no key. `stream_options` None: usage
    arrives in the stream's last event without asking — Mistral, verified for mistral-medium-2604 and
    mistral-large-2512 (the owner's smoke runs) and mistral-large-4-0 (the owner's curl stream), 2026-10-12.
    `named` False: a server known only by its loopback host, whose identity nothing checks, so it is sent what an
    external provider is (M-06); a local model named in `answer/rules/answer.json` is `LOCAL`."""

    name: str
    external: bool
    key_variable: str | None
    stream_options: Mapping[str, Any] | None
    named: bool = True


MISTRAL = Provider("mistral", external=True, key_variable="MISTRAL_API_KEY", stream_options=None)
LOCAL = Provider("local", external=False, key_variable=None, stream_options={"include_usage": True})
UNNAMED_LOCAL = Provider(
    "local", external=False, key_variable=None, stream_options={"include_usage": True}, named=False
)
PROVIDERS: Mapping[str, Provider] = {"api.mistral.ai": MISTRAL} | {host: UNNAMED_LOCAL for host in LOOPBACK_HOSTS}
KEY_VARIABLES = frozenset(p.key_variable for p in PROVIDERS.values() if p.key_variable)


class ChatError(RuntimeError):
    """A call that did not return a reply; the message names the provider and the status or error class only.
    `provider_message`: on a 4xx, the provider's own message, key removed — never part of the message."""

    provider_message: str | None = None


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
    reasoning_chars: int = 0  # the characters of reasoning dropped, never the reasoning itself

    @property
    def truncated(self) -> bool:
        """Cut by the token limit."""
        return self.finish_reason == TRUNCATED


def refuse_keys_in(env_file: Path, values: Mapping[str, str]) -> None:
    """A key variable among the values read from `env_file` is refused."""
    found = sorted(KEY_VARIABLES & values.keys())
    if found:
        raise ConfigError(
            f"{env_file.name} holds {found[0]}; remove it — the key is exported in the shell, never in a file"
        )


def drops_reasoning(model: str) -> bool:
    """The model is sent a reasoning effort other than "none": its reasoning is dropped, not refused."""
    return REASONING_EFFORT.get(model, NO_REASONING) != NO_REASONING


def _reasoning_chars(chunk: Mapping[str, Any]) -> int:
    """The characters of a thinking chunk's text parts."""
    parts = chunk.get(THINKING)
    if isinstance(parts, str):
        return len(parts)
    return sum(len(p["text"]) for p in parts or () if isinstance(p, Mapping) and isinstance(p.get("text"), str))


def answer_text(content: object) -> tuple[str, int]:
    """The answer text of a content field, and the characters of reasoning in it. Text as a string or as text
    chunks; thinking chunks counted, never kept; anything else is not text (`TypeError`)."""
    if content is None or isinstance(content, str):
        return content or "", 0
    if not isinstance(content, list):
        raise TypeError("content is not text")
    texts, reasoning = [], 0
    for chunk in content:
        kind = chunk.get("type") if isinstance(chunk, Mapping) else None
        if kind == TEXT and isinstance(chunk.get(TEXT), str):
            texts.append(chunk[TEXT])
        elif kind == THINKING:
            reasoning += _reasoning_chars(chunk)
        else:
            raise TypeError("content chunk is not text")
    return "".join(texts), reasoning


def _setting(key: str, environ: Mapping[str, str], values: Mapping[str, str]) -> str | None:
    """The process environment's value, else `.env`'s."""
    return environ.get(key) or values.get(key)


def without_userinfo(url: str) -> str:
    """`url` without a `user:password@` part, for a message (M-18); unchanged when it has none."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[1]))


def _provider(base_url: str) -> Provider:
    parts = urlsplit(base_url)
    provider = PROVIDERS.get(parts.hostname or "")
    if provider is None:
        known = ", ".join(f"'{host}'" for host in sorted(PROVIDERS))
        raise ConfigError(f"{BASE_URL_KEY} host '{parts.hostname}' is not a known provider; the known hosts: {known}")
    if provider.external and parts.scheme != "https":
        raise ConfigError(f"{BASE_URL_KEY} '{without_userinfo(base_url)}' is an external provider; use https")
    return provider


def _named_base_url(base_url: str | None) -> str:
    """The base URL the operator set; refused when there is none, so no provider is assumed (M-11)."""
    if not base_url:
        raise ConfigError(
            f"{BASE_URL_KEY} is not set in .env or in the process environment; name the server to use — there is no"
            " default"
        )
    return base_url.rstrip("/")


def _pinned_model(model: str | None) -> str:
    if not model:
        raise ConfigError(
            f"{MODEL_KEY} is not set in .env or in the process environment; set a dated model ID — there is no default"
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
    def from_environment(cls, environ: Mapping[str, str], env_file: Path | None = None) -> "ChatSettings":
        """The settings from the process environment `environ` and `env_file` (default `.env`): model and base URL
        from either, the process environment winning; the key from `environ` only, refused in `env_file`."""
        env_file = env_file or ENV_FILE
        values = read_env_file(env_file)
        refuse_keys_in(env_file, values)
        base_url = _named_base_url(_setting(BASE_URL_KEY, environ, values))
        provider = _provider(base_url)
        model = _pinned_model(_setting(MODEL_KEY, environ, values))
        max_tokens = MAX_TOKENS + REASONING_TOKENS.get(model, 0)
        return cls(base_url, model, provider, _api_key(provider, environ), max_tokens)


@dataclass
class _Accumulated:
    """The stream's pieces, model, usage and finish reason, gathered event by event."""

    pieces: list[str] = field(default_factory=list)
    model: str = ""
    usage: Mapping[str, int] = field(default_factory=dict)
    finish: str | None = None
    reasoning: int = 0
    reasoning_model: str = ""  # the model named by the first event that carried reasoning

    def add(self, event: Mapping[str, Any]) -> str:
        """The event's text piece, empty when it carries none; its reasoning only counted."""
        self.model = event.get("model") or self.model
        self.usage = event.get("usage") or self.usage
        choices = event.get("choices") or []
        if not choices:
            return ""
        self.finish = choices[0].get("finish_reason") or self.finish
        piece, reasoning = answer_text(choices[0].get("delta", {}).get("content"))
        if reasoning and not self.reasoning_model:
            self.reasoning_model = event.get("model") or self.model
        self.reasoning += reasoning
        self.pieces.append(piece)
        return piece

    def reply(self) -> Reply:
        text = "".join(self.pieces)
        tokens = self.usage.get("prompt_tokens"), self.usage.get("completion_tokens")
        return Reply(text, self.model, *tokens, self.finish, self.reasoning)


class ReplyStream:
    """The text pieces as they arrive; `reply` once the stream has been read to its end."""

    def __init__(self, events: Iterator[Mapping[str, Any]], provider: str = "fake") -> None:
        self._events = events
        self._provider = provider
        self._reply: Reply | None = None

    def __iter__(self) -> Iterator[str]:
        gathered = _Accumulated()
        for event in self._events:
            piece = _checked(gathered.add, event)
            if piece:
                yield piece
        reply = gathered.reply()
        _refuse_reasoning_only(reply, gathered.reasoning_model or reply.model, self._provider)
        self._reply = reply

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


def _is_reasoning(content: object) -> bool:
    """Content as a list holding a `thinking` chunk: the model reasoned instead of answering."""
    return isinstance(content, list) and any(
        isinstance(chunk, Mapping) and chunk.get("type") == THINKING for chunk in content
    )


def _reasoning_refused(model: str, provider: str, finish: str | None = None) -> ChatError:
    """The refusal; with finish reason `length`, it says the token limit was reached during reasoning."""
    shown = terminal_safe(str(model))  # the name the reply gave: the provider's text (M-24)
    cause = f": {CUT_IN_REASONING}" if finish == TRUNCATED else ""
    return ChatError(f"{provider}: model '{shown}' sent reasoning (a thinking chunk) instead of answer text{cause}")


def _refuse_reasoning(content: object, model: str, provider: str) -> None:
    if _is_reasoning(content):
        raise _reasoning_refused(model, provider)


def _refuse_reasoning_only(reply: Reply, model: str, provider: str) -> None:
    """Reasoning dropped and no answer text left: refused as reasoning instead of an answer, naming `model`."""
    if reply.reasoning_chars and not reply.text.strip():
        raise _reasoning_refused(model, provider, reply.finish_reason)


def _event_content(event: Mapping[str, Any]) -> object:
    choices = event.get("choices") if isinstance(event, Mapping) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return None
    delta = choices[0].get("delta")
    return delta.get("content") if isinstance(delta, Mapping) else None


def _provider_message(response: httpx.Response, key: str | None) -> str | None:
    """The provider's `message` from a JSON error body, key removed and shortened; None without one."""
    try:
        payload = json.loads(response.read())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    message = payload.get("message") if isinstance(payload, Mapping) else None
    if not isinstance(message, str):
        return None
    if key:
        message = message.replace(key, KEY_REMOVED)
    return message[:PROVIDER_MESSAGE_CHARS]


def _payload(messages: Sequence[Message]) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in messages]


def _completion_reply(payload: Mapping[str, Any], provider: str, drop_reasoning: bool) -> Reply:
    try:
        choice = payload["choices"][0]
        usage = payload.get("usage") or {}
        tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        content = choice["message"]["content"]
        if not drop_reasoning:
            _refuse_reasoning(content, payload["model"], provider)
        text, reasoning = answer_text(content)
        reply = Reply(text, payload["model"], *tokens, choice.get("finish_reason"), reasoning)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ChatError(f"unexpected reply shape: {type(exc).__name__}") from exc
    _refuse_reasoning_only(reply, reply.model, provider)
    return reply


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
    """Chat completions at `<base URL>/chat/completions`; `transport` is for tests (`httpx.MockTransport`). Proxy
    variables apply to an external provider only (D1); a local server is reached directly (M-01)."""

    def __init__(self, settings: ChatSettings, transport: httpx.BaseTransport | None = None) -> None:
        self.settings = settings
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self._client = httpx.Client(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.timeout_s, connect=settings.connect_timeout_s),
            transport=transport,
            trust_env=settings.provider.external,
        )

    def __repr__(self) -> str:
        return f"OpenAICompatibleChatModel({self.settings!r})"

    def close(self) -> None:
        self._client.close()

    def _body(self, messages: Sequence[Message]) -> dict[str, Any]:
        model, max_tokens = self.settings.model, self.settings.max_tokens
        body = {"model": model, "messages": _payload(messages), "temperature": 0, "top_p": 1, "max_tokens": max_tokens}
        if model in REASONING_EFFORT:
            body["reasoning_effort"] = REASONING_EFFORT[model]
        return body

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
            error = ChatError(f"{self.settings.provider.name}: HTTP {status}")
            if httpx.codes.is_client_error(status):
                error.provider_message = _provider_message(response, self.settings.api_key)
            raise error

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
        reply = _completion_reply(payload, self.settings.provider.name, drops_reasoning(self.settings.model))
        logger.debug(
            "chat reply: %s, %s + %s tokens",
            terminal_safe(str(reply.model)),
            reply.prompt_tokens,
            reply.completion_tokens,
        )
        return reply

    def stream(self, messages: Sequence[Message]) -> ReplyStream:
        """The reply as it is generated; nothing is sent until the stream is iterated."""
        return ReplyStream(self._events(messages), self.settings.provider.name)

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
            drop = drops_reasoning(self.settings.model)
            for event in _stream_events(response.iter_lines()):
                model = (event.get("model") if isinstance(event, Mapping) else None) or self.settings.model
                if not drop:
                    _refuse_reasoning(_event_content(event), model, self.settings.provider.name)
                yield event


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
