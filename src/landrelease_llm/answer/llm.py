# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The chat-model interface (Gate 1, Q1, owner, 2026-10-08): messages in; text, model and token usage out, also as a
stream.

The types every chat client shares: the messages, the reply, the stream of text pieces and the errors. The one client
is the local model served by Ollama (`answer/ollama.py`, and the extraction's `extraction/client.py`), which is
reached on loopback only; there is no external client (CHM item 11a, 2026-11-16). A client translates what its server
sends into the event shape `ReplyStream` reads: `model`, `choices[0].delta.content` as text, and in the last event
`choices[0].finish_reason` and `usage` with `prompt_tokens` and `completion_tokens`. Unknown fields of an event are
ignored; content that is not text is refused as an unexpected shape.

This module builds no prompt, checks no citation (`prompt.py`, `answer.py`) and makes no request.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

TRUNCATED = "length"  # the finish reason of a reply cut by the token limit


class ChatError(RuntimeError):
    """A call that did not return a reply; the message names the server and the status or error class only."""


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
    """The model as the server returned it; token counts and finish reason None when the server reported none."""

    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None

    @property
    def truncated(self) -> bool:
        """Cut by the token limit."""
        return self.finish_reason == TRUNCATED


def answer_text(content: object) -> str:
    """The text of a content field; anything but a string or nothing is not text (`TypeError`)."""
    if content is None or isinstance(content, str):
        return content or ""
    raise TypeError("content is not text")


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
        piece = answer_text(choices[0].get("delta", {}).get("content"))
        self.pieces.append(piece)
        return piece

    def reply(self) -> Reply:
        tokens = self.usage.get("prompt_tokens"), self.usage.get("completion_tokens")
        return Reply("".join(self.pieces), self.model, *tokens, self.finish)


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
