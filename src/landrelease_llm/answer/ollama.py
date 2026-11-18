# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The Ask page's local model (Gate 1 package F, owner, 2026-10-16): Ollama's native `/api/chat`, streamed as
newline-delimited JSON.

The extraction's client (`extraction/client.py`) is reused as it is, by subclassing: its settings, the loopback check
in its constructor, `identify` (the model pinned by its digest prefix), `warm_up`, the transport-error mapping and the
single retry. The extraction's files are not changed. What this module adds:

- **The request:** the pinned model, `stream` true, `think` false at the top level (a reply carrying thinking is
  refused, so the switch is no setting), `keep_alive`, and the options with `num_predict` — no `format`, no key.
- **The reply as `llm.Reply`:** each line is translated into the event shape `llm.ReplyStream` reads, so the model,
  the token counts (`prompt_eval_count`, `eval_count`) and the finish reason (`done_reason`) arrive in the shared
  shape, and `done_reason` "length" gives the existing `truncated` flag (`prompt.assess`).
- **Refused, as a failed call:** a non-empty `thinking` field (R1, owner, 2026-10-16), and a prompt that reached
  `num_ctx`, which Ollama reports only in the last line, so after the text has streamed (R8). An `{"error": …}` line
  and a line that is not JSON are `ChatError`s naming no text.
- **One retry before the first line:** a connect error or connect timeout, HTTP 429 or a 5xx, as the extraction; never
  after a line has arrived.
- **Warm-up when cold (R10):** `needs_warm_up` is true until the first request and once the last one is older than
  `keep_alive`, after which Ollama has unloaded the model.

Errors carry the HTTP status or the error class, never a response body.
"""

import json
import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import httpx

from landrelease_llm.answer.llm import ChatError, ChatUnavailable, Message, ReplyStream
from landrelease_llm.database import ConfigError
from landrelease_llm.extraction.client import OllamaChatModel, OllamaSettings

logger = logging.getLogger("landrelease_llm.answer.ollama")

THINK = False  # R1: a reply carrying thinking is refused, so thinking is never asked for
CHAT_PATH = "/api/chat"
KEEP_ALIVE = re.compile(r"(\d+)([smh])")
UNIT_S = {"s": 1, "m": 60, "h": 3600}


class LocalReplyRefused(ChatError):
    """A local reply that arrived but is not accepted; the page replaces its streamed text (R8)."""


class ThinkingRefused(LocalReplyRefused):
    """The reply carried thinking text (R1)."""


class PromptFilledContext(LocalReplyRefused):
    """The prompt reached `num_ctx`, so Ollama cut it."""


def keep_alive_s(keep_alive: str) -> float:
    """`keep_alive` such as "30m" in seconds; refused unless a whole number of s, m or h."""
    match = KEEP_ALIVE.fullmatch(keep_alive)
    if match is None:
        raise ConfigError(f"keep_alive '{keep_alive}' is not a whole number of s, m or h, such as '30m'")
    return float(int(match.group(1)) * UNIT_S[match.group(2)])


def ollama_settings(entry: Mapping[str, Any]) -> OllamaSettings:
    """The settings of a local model's entry in `answer/rules/answer.json`."""
    timeouts = entry["timeouts_s"]
    return OllamaSettings(
        base_url=entry["base_url"],
        model=entry["name"],
        digest_prefix=entry["digest_prefix"],
        think=THINK,
        options=dict(entry["options"]),
        num_predict=int(entry["num_predict"]),
        connect_timeout_s=float(timeouts["connect"]),
        reply_timeout_s=float(timeouts["reply"]),
        warm_up_timeout_s=float(timeouts["warm_up"]),
        keep_alive=entry["keep_alive"],
    )


def _line(text: str) -> Mapping[str, Any]:
    try:
        line = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ChatError("ollama: a stream line is not JSON") from exc
    if not isinstance(line, Mapping):
        raise ChatError("ollama: a stream line is not a JSON object")
    if "error" in line:
        raise ChatError("ollama: the stream reported an error")
    return line


def _event(line: Mapping[str, Any]) -> dict[str, Any]:
    """The line in the event shape `llm.ReplyStream` reads; the counts and the finish reason from the last line."""
    message = line.get("message") or {}
    if not isinstance(message, Mapping):
        raise ChatError("ollama: unexpected stream line shape: message")
    choice: dict[str, Any] = {"delta": {"content": message.get("content") or ""}}
    event: dict[str, Any] = {"model": line.get("model"), "choices": [choice]}
    if line.get("done"):
        choice["finish_reason"] = line.get("done_reason")
        event["usage"] = {"prompt_tokens": line.get("prompt_eval_count"), "completion_tokens": line.get("eval_count")}
    return event


class OllamaAnswerModel(OllamaChatModel):
    """The local model as `llm.ChatModel` streams it; `transport` is for tests, `clock` the time in seconds."""

    def __init__(
        self,
        settings: OllamaSettings,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(settings, transport)
        self._clock = clock
        self._keep_alive_s = keep_alive_s(settings.keep_alive)
        self._last_request: float | None = None

    def __repr__(self) -> str:
        return f"OllamaAnswerModel({self.settings!r})"

    def needs_warm_up(self) -> bool:
        """True before the first request and once the last one is older than `keep_alive` (R10)."""
        return self._last_request is None or self._clock() - self._last_request > self._keep_alive_s

    def warm_up(self) -> None:
        super().warm_up()
        self._last_request = self._clock()

    def stream_body(self, messages: Sequence[Message]) -> dict[str, Any]:
        """The request body: the model, the messages, streamed, thinking off, `keep_alive`, the options."""
        return {
            "model": self.settings.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "stream": True,
            "think": THINK,
            "keep_alive": self.settings.keep_alive,
            "options": self._options(),
        }

    def stream(self, messages: Sequence[Message]) -> ReplyStream:
        """The reply as it is generated; nothing is sent until the stream is iterated."""
        return ReplyStream(self._events(self.stream_body(messages)))

    def _events(self, body: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
        """The events; retried once if the stream failed before its first line, never after."""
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
        finally:
            self._last_request = self._clock()

    def _events_once(self, body: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
        timeout = self._timeout(self.settings.reply_timeout_s)
        with (
            self._errors(self.settings.reply_timeout_s),
            self._client.stream("POST", CHAT_PATH, json=body, timeout=timeout) as response,
        ):
            _check_status(response.status_code)
            for text in filter(str.strip, response.iter_lines()):
                yield self._checked(_line(text))

    def _checked(self, line: Mapping[str, Any]) -> Mapping[str, Any]:
        """The line as an event, unless it carries thinking or reports a prompt that reached `num_ctx`."""
        message = line.get("message")
        thinking = message.get("thinking") if isinstance(message, Mapping) else None
        if isinstance(thinking, str) and thinking.strip():
            raise ThinkingRefused("ollama: the reply carried thinking text")
        num_ctx, prompt = self.settings.options.get("num_ctx"), line.get("prompt_eval_count")
        if line.get("done") and isinstance(num_ctx, int) and isinstance(prompt, int) and prompt >= num_ctx:
            raise PromptFilledContext(f"ollama: the prompt filled num_ctx {num_ctx} ({prompt} tokens)")
        return _event(line)


def _check_status(status: int) -> None:
    """HTTP 429 and 5xx as `ChatUnavailable`, any other non-200 as `ChatError`."""
    if status == httpx.codes.TOO_MANY_REQUESTS or status >= httpx.codes.INTERNAL_SERVER_ERROR:
        raise ChatUnavailable(f"ollama: HTTP {status}")
    if status != httpx.codes.OK:
        raise ChatError(f"ollama: HTTP {status}")
