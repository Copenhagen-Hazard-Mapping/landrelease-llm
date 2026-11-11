# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`ask --answer`, the terminal fallback for the demo (Gate 1, VA.8) — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.ask "<question>" --lang <code> --answer \\
        [--model <key>] [--doc-type <concept ID>] [--code-revision <sha>])

`--model` names an entry of `answer/rules/answer.json`'s `models` block, as the Ask page offers them: the entry's
own `sensitivity` decides what it is sent, and a local entry is the pinned Ollama model, its digest checked. Without
it, `LLM_BASE_URL` and `LLM_MODEL` give the model; a loopback server named only by its host is sent public chunks
only (M-06), since nothing checks what listens there.

The same answer as the interface: retrieval, prompt and model through `answer.answer`; the answer streamed to the
terminal, then the retrieval used, the flags, the "not in the sources" state, the token counts and the numbered
sources with an excerpt (note markers as `(note n)`, as in the interface: `answer.display`); every answer and every
failed call recorded with the code revision (`--code-revision`, else `LANDRELEASE_CODE_REVISION`). The code
revision and the model settings are checked before the embedding model loads. Against the development database, as
`ask`.
"""

import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from landrelease_llm.answer.answer import Answered, Prepared, finish, prepare_with, sendable_sensitivity
from landrelease_llm.answer.display import excerpt, flags_label, retrieval_label, tokens_label
from landrelease_llm.answer.llm import ChatError, ChatModel, ChatSettings, OpenAICompatibleChatModel, Provider
from landrelease_llm.answer.models import OLLAMA, mistral_settings, model_choices
from landrelease_llm.answer.ollama import OllamaAnswerModel, ollama_settings
from landrelease_llm.answer.prompt import NO_HEADING, Source, load_answer_rules
from landrelease_llm.answer.record import (
    CallContext,
    ModelCall,
    call_context,
    code_revision,
    model_context,
    record_answer,
    record_failure,
)
from landrelease_llm.database import ConfigError, read_env_file, require_dev_url
from landrelease_llm.extraction.client import OllamaSettings
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.grade import pages_label
from landrelease_llm.safe_text import terminal_safe


@dataclass(frozen=True)
class Chosen:
    """The model `ask --answer` asks: how to open its client, its provider, the sensitivities it may be sent and the
    context its answers are recorded with."""

    open: Callable[[], ChatModel]
    provider: Provider
    allowed: tuple[str, ...]
    context: CallContext


def _source_line(source: Source) -> str:
    view = source.view
    headings = " > ".join(view.heading_path) or NO_HEADING
    return terminal_safe(f"[{source.n}] {view.title} | {headings} | {pages_label(view)} | {excerpt(source)}")


def report(answered: Answered, answer_id: int) -> list[str]:
    """What follows the streamed answer, one line each."""
    lines = [f"retrieval: {retrieval_label(answered.prepared.method)}", f"flags: {flags_label(answered.assessment)}"]
    if answered.assessment.not_in_sources:
        lines.append("state: not in the sources")
    lines.append(f"tokens: {tokens_label(answered.reply)}")
    lines.append("sources:")
    lines += [_source_line(source) for source in answered.prepared.sources]
    lines.append(f"recorded as answer {answer_id}")
    return lines


def _milliseconds(start: float, end: float) -> int:
    return round((end - start) * 1000)


def run(
    conn: psycopg.Connection,
    prepared: Prepared,
    model: ChatModel,
    context: CallContext,
    write: Callable[[str], None],
    clock: Callable[[], float],
) -> int:
    """Stream the answer, record it and report it; 0, or 1 for a failed call (recorded too). `clock` in seconds."""
    started = clock()
    stream = model.stream(prepared.messages)
    try:
        for piece in stream:
            write(terminal_safe(piece))
    except ChatError as error:
        failed_id = record_failure(conn, context, prepared, error, _milliseconds(started, clock()))
        for text in ("\n\n", f"failed: {type(error).__name__} — {error}\n", f"recorded as failed call {failed_id}\n"):
            write(text)
        return 1
    latency_ms = _milliseconds(started, clock())
    answered = finish(prepared, stream.reply)
    answer_id = record_answer(conn, context, answered, latency_ms)
    write("\n\n")
    for line in report(answered, answer_id):
        write(line + "\n")
    return 0


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _open_local(settings: OllamaSettings) -> ChatModel:
    """The named local model, its digest checked and warmed up when cold, as on the Ask page (R10, R11)."""
    model = OllamaAnswerModel(settings)
    model.identify()
    if model.needs_warm_up():
        model.warm_up()
    return model


def _from_environment(
    environ: Mapping[str, str],
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str],
    revision: str,
) -> Chosen:
    """`LLM_BASE_URL` and `LLM_MODEL` as before; an unnamed loopback server is sent public chunks only (M-06)."""
    settings = ChatSettings.from_environment(environ)
    allowed = sendable_sensitivity(settings.provider, defaults, rules)
    context = call_context(settings, defaults, rules, doc_types, revision)
    return Chosen(lambda: OpenAICompatibleChatModel(settings), settings.provider, allowed, context)


def _named(
    key: str,
    environ: Mapping[str, str],
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str],
    revision: str,
) -> Chosen:
    """The entry `key` of `answer.json`'s `models` block, sent what its own `sensitivity` allows, as on the Ask page."""
    choices = model_choices(rules, defaults)
    if key not in choices:
        raise ConfigError(f"--model '{key}' is not one of the models in answer/rules/answer.json: {sorted(choices)}")
    choice = choices[key]
    if choice.client == OLLAMA:
        local = ollama_settings(choice.entry)
        call = ModelCall(choice.provider.name, local.base_url, local.model, choice.sensitivity)
        context = model_context(call, defaults, rules, doc_types, revision)
        return Chosen(lambda: _open_local(local), choice.provider, choice.sensitivity, context)
    api = mistral_settings(environ)
    call = ModelCall(api.provider.name, api.base_url, api.model, choice.sensitivity)
    context = model_context(call, defaults, rules, doc_types, revision)
    return Chosen(lambda: OpenAICompatibleChatModel(api), choice.provider, choice.sensitivity, context)


def choose_model(
    key: str | None,
    environ: Mapping[str, str],
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str],
    revision: str,
) -> Chosen:
    """The model named by `--model`, else the one `LLM_BASE_URL` and `LLM_MODEL` give; ConfigError if not."""
    if key is None:
        return _from_environment(environ, defaults, rules, doc_types, revision)
    return _named(key, environ, defaults, rules, doc_types, revision)


def main(
    question: str, lang: str, doc_types: Sequence[str], given_revision: str | None, model_key: str | None = None
) -> int:
    """`ask --answer [--model <key>]`; 2 when the code revision, the model or the database URL are missing, 1 when the
    named local model is not available."""
    defaults, rules = load_defaults(), load_answer_rules()
    try:
        revision = code_revision(given_revision, os.environ)
        chosen = choose_model(model_key, os.environ, defaults, rules, doc_types, revision)
        url = require_dev_url(read_env_file())
    except ConfigError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    from landrelease_llm.prose.embed import QUIET_LOGGERS, load_query_encoder  # BGE-M3: the `embeddings` extra

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    encode = load_query_encoder()
    try:
        model = chosen.open()
    except ChatError as error:
        sys.stderr.write(f"the model is not available: {error}\n")
        return 1
    try:
        with psycopg.connect(url, connect_timeout=5) as conn:
            vector = encode(question)
            prepared = prepare_with(
                conn, question, lang, vector, chosen.provider, chosen.allowed, defaults, rules, doc_types
            )
            return run(conn, prepared, model, chosen.context, _write, time.monotonic)
    finally:
        model.close()
