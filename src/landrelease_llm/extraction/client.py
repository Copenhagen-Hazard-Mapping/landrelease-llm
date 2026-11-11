# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction's chat client (P5b, owner, 2026-10-13): Ollama's `/api/chat`, one request per record, no stream.

Everything that fixes a request lives in `rules/extraction.json`, not in `.env`: the model's name and digest prefix,
the base URL, the thinking switch (`think`, off by default), the options (temperature 0, top_k 1, top_p 1, a seed,
`num_ctx`), `num_predict` and the timeouts, each by the switch, and `keep_alive`, how long Ollama keeps the model
loaded after a request. So `LLM_MODEL` and `LLM_BASE_URL` stay the answer
interface's and cannot send extraction text anywhere.

- **Local only.** The base URL's host goes through the answer interface's provider registry; a host it does not know,
  or an external one, is refused before any request. No key is read.
- **Pinned by digest.** `identify` reads `/api/tags`, `/api/show` and `/api/version`; a model missing from the tags,
  or with a digest that does not start with the rules' prefix, is refused.
- **Loaded once.** `warm_up` sends the same options and `keep_alive` as `chat`: Ollama reloads a model whose
  `num_ctx` changes (the owner, 2026-10-13; unverified here), so a warm-up with other options would load it twice.
- **Plain JSON matching a schema.** `chat` sends the reply model's JSON schema as `format` and validates the reply's
  content against it; a fence is never stripped and nothing is repaired.
- **Refused replies keep their raw text** (`ReplyRefused.raw`): thinking text that is not empty after trimming while
  the switch is off, a reply cut by `num_predict` (`done_reason` `length`) or whose prompt reached `num_ctx`, and
  content that is not JSON or does not match the schema. With the switch on, the thinking is kept beside the reply and
  is never evidence.
- **One retry before a reply begins:** a connect error or connect timeout, HTTP 429 or a 5xx is retried once, as in
  the answer interface (`answer/llm.py`); a refused reply, a reply timeout and a 4xx are not.

Errors carry the HTTP status or the transport error's class, never a response body. This module builds no prompt and
checks no evidence; that is the extraction's own work.
"""

import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from landrelease_llm.answer.llm import (
    PROVIDERS,
    ChatConnectTimeout,
    ChatError,
    ChatTimeout,
    ChatUnavailable,
    Message,
)
from landrelease_llm.database import LOOPBACK_HOSTS, ConfigError
from landrelease_llm.private_rules import load_private, merged
from landrelease_llm.safe_text import terminal_safe

logger = logging.getLogger("landrelease_llm.extraction.client")

TRUNCATED = "length"  # the done reason of a reply cut by num_predict
DURATIONS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")  # nanoseconds, as Ollama sends


def load_extraction_rules() -> dict[str, Any]:
    """`rules/extraction.json` (the model, the thinking switch, the options, `num_predict`, the timeouts) with the
    private rules folder's `extraction.json` laid over it (M-12): the AOAV field mapping, the mine stratum, the
    country and the province aliases."""
    raw = resources.files("landrelease_llm.extraction").joinpath("rules", "extraction.json").read_text(encoding="utf-8")
    return merged(json.loads(raw), load_private("extraction.json"))


def _local_base_url(base_url: str) -> str:
    """`base_url` without a trailing slash, if its host is a local provider; refused otherwise."""
    host = urlsplit(base_url).hostname or ""
    provider = PROVIDERS.get(host)
    if provider is None or provider.external:
        hosts = ", ".join(sorted(LOOPBACK_HOSTS))
        raise ConfigError(f"extraction base URL '{base_url}' is not loopback; the extraction runs only on {hosts}")
    return base_url.rstrip("/")


@dataclass(frozen=True)
class OllamaSettings:
    """One run's request settings. `num_predict` and `reply_timeout_s` (seconds) are the ones for `think`'s value."""

    base_url: str
    model: str
    digest_prefix: str
    think: bool
    options: Mapping[str, Any]
    num_predict: int
    connect_timeout_s: float
    reply_timeout_s: float
    warm_up_timeout_s: float
    keep_alive: str

    @classmethod
    def from_rules(cls, rules: Mapping[str, Any]) -> "OllamaSettings":
        think = rules["think"]
        if not isinstance(think, bool):
            raise ConfigError(f"rules 'think' is {think!r}; set true or false")
        suffix = "think_on" if think else "think_off"
        model, timeouts = rules["model"], rules["timeouts_s"]
        return cls(
            base_url=model["base_url"],
            model=model["name"],
            digest_prefix=model["digest_prefix"],
            think=think,
            options=dict(rules["options"]),
            num_predict=int(rules["num_predict"][suffix]),
            connect_timeout_s=float(timeouts["connect"]),
            reply_timeout_s=float(timeouts[f"reply_{suffix}"]),
            warm_up_timeout_s=float(timeouts["warm_up"]),
            keep_alive=rules["keep_alive"],
        )


@dataclass(frozen=True)
class ModelIdentity:
    """The model as Ollama reports it; `quantisation` and `context_length` None when `/api/show` gives none."""

    name: str
    digest: str
    quantisation: str | None
    context_length: int | None
    ollama_version: str | None


@dataclass(frozen=True)
class RawReply:
    """The reply as Ollama sent it. `thinking` None: the field was missing. Counts are tokens, None when not sent."""

    content: str
    thinking: str | None
    done_reason: str | None
    prompt_eval_count: int | None
    eval_count: int | None
    durations_ns: Mapping[str, int]


@dataclass(frozen=True)
class ChatReply:
    raw: RawReply
    value: BaseModel


class ModelNotPinned(ChatError):
    """The model is missing from `/api/tags`, or its digest does not start with the rules' prefix."""


class ReplyRefused(ChatError):
    """A reply that arrived but is not accepted; `raw` keeps it as sent."""

    def __init__(self, message: str, raw: RawReply) -> None:
        super().__init__(message)
        self.raw = raw


class ThinkingNotEmpty(ReplyRefused):
    """Thinking text that is not empty after trimming, with the switch off."""


class ReplyTruncated(ReplyRefused):
    """Cut by `num_predict`, or the prompt reached `num_ctx`."""


class ReplyInvalid(ReplyRefused):
    """Content that is not JSON or does not match the schema."""


def _raw_reply(payload: Mapping[str, Any]) -> RawReply:
    try:
        message = payload["message"]
        content, thinking = message["content"], message.get("thinking")
        if not isinstance(content, str) or not isinstance(thinking, str | None):
            raise TypeError("content or thinking is not text")
        durations = {key: payload[key] for key in DURATIONS if key in payload}
        counts = payload.get("prompt_eval_count"), payload.get("eval_count")
        return RawReply(content, thinking, payload.get("done_reason"), *counts, durations)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ChatError(f"ollama: unexpected reply shape: {type(exc).__name__}") from exc


def _context_length(show: Mapping[str, Any]) -> int | None:
    info = show.get("model_info") or {}
    return next((value for key, value in info.items() if key.endswith(".context_length")), None)


class OllamaChatModel:
    """Ollama at the settings' base URL; `transport` is for tests (`httpx.MockTransport`). Proxy variables are ignored
    (`trust_env=False`, M-01): the request carries internal text in plain HTTP to loopback, never through a proxy."""

    def __init__(self, settings: OllamaSettings, transport: httpx.BaseTransport | None = None) -> None:
        self.settings = settings
        self._client = httpx.Client(
            base_url=_local_base_url(settings.base_url),
            timeout=httpx.Timeout(settings.reply_timeout_s, connect=settings.connect_timeout_s),
            transport=transport,
            trust_env=False,
        )

    def __repr__(self) -> str:
        return f"OllamaChatModel({self.settings!r})"

    def close(self) -> None:
        self._client.close()

    @contextmanager
    def _errors(self, timeout_s: float) -> Iterator[None]:
        """Transport errors as `ChatError`, named by class only."""
        try:
            yield
        except httpx.ConnectError as exc:
            raise ChatUnavailable(f"ollama: {type(exc).__name__}") from exc
        except httpx.ConnectTimeout as exc:
            raise ChatConnectTimeout(f"ollama: no connection within {self.settings.connect_timeout_s:g} s") from exc
        except httpx.TimeoutException as exc:
            raise ChatTimeout(f"ollama: no reply within {timeout_s:g} s") from exc
        except httpx.TransportError as exc:
            raise ChatError(f"ollama: {type(exc).__name__}") from exc

    def _request(self, method: str, path: str, body: Mapping[str, Any] | None, timeout_s: float) -> Mapping[str, Any]:
        """One request's JSON object; HTTP 429 and 5xx as `ChatUnavailable`, any other non-200 as `ChatError`."""
        with self._errors(timeout_s):
            response = self._client.request(method, path, json=body, timeout=self._timeout(timeout_s))
        status = response.status_code
        if status == httpx.codes.TOO_MANY_REQUESTS or status >= httpx.codes.INTERNAL_SERVER_ERROR:
            raise ChatUnavailable(f"ollama: HTTP {status}")
        if status != httpx.codes.OK:
            raise ChatError(f"ollama: HTTP {status}")
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ChatError(f"ollama: the reply to {path} is not JSON") from exc
        if not isinstance(payload, Mapping):
            raise ChatError(f"ollama: the reply to {path} is not a JSON object")
        return payload

    def _timeout(self, timeout_s: float) -> httpx.Timeout:
        return httpx.Timeout(timeout_s, connect=self.settings.connect_timeout_s)

    def _retried(self, call: Callable[[], Any]) -> Any:
        """`call`, once more if no reply was begun."""
        try:
            return call()
        except ChatUnavailable as error:
            logger.warning("%s; retrying once", error)
            return call()

    def identify(self) -> ModelIdentity:
        """The model's digest, quantisation and context length and Ollama's version; refused unless pinned."""
        return self._retried(self._identify_once)

    def _identify_once(self) -> ModelIdentity:
        timeout = self.settings.reply_timeout_s
        tags = self._request("GET", "/api/tags", None, timeout).get("models") or []
        name, prefix = self.settings.model, self.settings.digest_prefix
        entry = next((tag for tag in tags if tag.get("name") == name), None)
        if entry is None:
            raise ModelNotPinned(f"ollama: model '{name}' is not in /api/tags; pull it under that name")
        digest = entry.get("digest") or ""
        if not digest.startswith(prefix):
            shown = terminal_safe(digest[:12])  # Ollama's text (M-24)
            raise ModelNotPinned(f"ollama: model '{name}' has digest {shown}, expected {prefix}")
        show = self._request("POST", "/api/show", {"model": name}, timeout)
        version = self._request("GET", "/api/version", None, timeout).get("version")
        quantisation = (show.get("details") or {}).get("quantization_level")
        return ModelIdentity(name, digest, quantisation, _context_length(show), version)

    def _options(self) -> dict[str, Any]:
        """The run's options with `num_predict`: the same for the warm-up and every record."""
        return {**self.settings.options, "num_predict": self.settings.num_predict}

    def warm_up(self) -> None:
        """Load the model before the first record, with the run's options and `keep_alive` and the warm-up timeout;
        nothing is generated."""
        body = {
            "model": self.settings.model,
            "messages": [],
            "stream": False,
            "keep_alive": self.settings.keep_alive,
            "options": self._options(),
        }
        self._retried(lambda: self._request("POST", "/api/chat", body, self.settings.warm_up_timeout_s))

    def body(self, messages: Sequence[Message], reply_model: type[BaseModel]) -> dict[str, Any]:
        """The request body: model, messages, no stream, the thinking switch, `keep_alive`, the schema, the options."""
        return {
            "model": self.settings.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "stream": False,
            "think": self.settings.think,
            "keep_alive": self.settings.keep_alive,
            "format": reply_model.model_json_schema(),
            "options": self._options(),
        }

    def chat(self, messages: Sequence[Message], reply_model: type[BaseModel]) -> ChatReply:
        """The validated reply; `ReplyRefused` with the raw reply when it is not accepted."""
        body = self.body(messages, reply_model)
        payload = self._retried(lambda: self._request("POST", "/api/chat", body, self.settings.reply_timeout_s))
        raw = _raw_reply(payload)
        self._refuse(raw)
        try:
            value = reply_model.model_validate_json(raw.content)
        except ValidationError as exc:
            message = f"ollama: the content is not JSON matching the schema ({exc.error_count()} errors)"
            raise ReplyInvalid(message, raw) from exc
        logger.debug("ollama reply: %s + %s tokens", raw.prompt_eval_count, raw.eval_count)
        return ChatReply(raw, value)

    def _refuse(self, raw: RawReply) -> None:
        if not self.settings.think and (raw.thinking or "").strip():
            raise ThinkingNotEmpty("ollama: thinking text with the thinking switch off", raw)
        if raw.done_reason == TRUNCATED:
            message = f"ollama: done_reason '{TRUNCATED}': cut by num_predict {self.settings.num_predict}"
            raise ReplyTruncated(message, raw)
        num_ctx = self.settings.options.get("num_ctx")
        if num_ctx is not None and raw.prompt_eval_count is not None and raw.prompt_eval_count >= num_ctx:
            raise ReplyTruncated(f"ollama: the prompt filled num_ctx {num_ctx} ({raw.prompt_eval_count} tokens)", raw)
