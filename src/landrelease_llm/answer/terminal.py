# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`ask --answer`, the terminal fallback for the demo (Gate 1, VA.8) — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.retrieval.ask "<question>" --lang <code> --answer \\
        [--doc-type <concept ID>] [--code-revision <sha>])

The same answer as the interface: retrieval, prompt and model through `answer.answer`; the answer streamed to the
terminal, then the retrieval used, the flags, the "not in the sources" state, the token counts and the numbered
sources with an excerpt (note markers kept, as in the interface's excerpt); every answer and every failed call
recorded with the code revision (`--code-revision`, else `LANDRELEASE_CODE_REVISION`). The code revision and the
model settings are checked before the embedding model loads. Against the development database, as `ask`.
"""

import logging
import os
import sys
import time
from collections.abc import Callable, Sequence

import psycopg

from landrelease_llm.answer.answer import DENSE, Answered, Prepared, finish, prepare
from landrelease_llm.answer.llm import ChatError, ChatModel, ChatSettings, OpenAICompatibleChatModel
from landrelease_llm.answer.prompt import (
    FLAG_NO_CITATION,
    FLAG_OUTSIDE,
    FLAG_TRUNCATED,
    NO_HEADING,
    Source,
    load_answer_rules,
)
from landrelease_llm.answer.record import CallContext, call_context, code_revision, record_answer, record_failure
from landrelease_llm.answer.smoke import MISSING
from landrelease_llm.database import ConfigError, read_env_file, require_dev_url
from landrelease_llm.retrieval.ask import SNIPPET
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.grade import pages_label

FLAG_LABELS = {
    FLAG_OUTSIDE: "citation outside the set",
    FLAG_NO_CITATION: "no citation",
    FLAG_TRUNCATED: "cut by the token limit",
}
RETRIEVAL_LABELS = {
    DENSE: "dense only — the corpus holds no chunks in the question's language",
}
FUSED_LABEL = "RRF over BM25 and dense"


def _or_missing(value: int | None) -> str:
    return MISSING if value is None else str(value)


def _flags(answered: Answered) -> str:
    labels = []
    for flag in answered.assessment.flags:
        label = FLAG_LABELS[flag]
        if flag == FLAG_OUTSIDE:
            label += " (" + ", ".join(str(n) for n in answered.assessment.outside) + ")"
        labels.append(label)
    return "; ".join(labels) or "none"


def _source_line(source: Source) -> str:
    view = source.view
    headings = " > ".join(view.heading_path) or NO_HEADING
    excerpt = " ".join(view.content.split())[:SNIPPET]
    return f"[{source.n}] {view.title} | {headings} | {pages_label(view)} | {excerpt}"


def report(answered: Answered, answer_id: int) -> list[str]:
    """What follows the streamed answer, one line each."""
    reply = answered.reply
    lines = [f"retrieval: {RETRIEVAL_LABELS.get(answered.prepared.method, FUSED_LABEL)}", f"flags: {_flags(answered)}"]
    if answered.assessment.not_in_sources:
        lines.append("state: not in the sources")
    lines.append(
        f"tokens: prompt {_or_missing(reply.prompt_tokens)}, completion {_or_missing(reply.completion_tokens)}"
    )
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
            write(piece)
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


def main(question: str, lang: str, doc_types: Sequence[str], given_revision: str | None) -> int:
    """`ask --answer`; 2 when the code revision, the model settings or the database URL are missing."""
    try:
        revision = code_revision(given_revision, os.environ)
        settings = ChatSettings.from_environment(os.environ)
        url = require_dev_url(read_env_file())
    except ConfigError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    from landrelease_llm.prose.embed import QUIET_LOGGERS, load_query_encoder  # BGE-M3: the `embeddings` extra

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for noisy in QUIET_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    encode, defaults, rules = load_query_encoder(), load_defaults(), load_answer_rules()
    context = call_context(settings, defaults, rules, doc_types, revision)
    model = OpenAICompatibleChatModel(settings)
    try:
        with psycopg.connect(url, connect_timeout=5) as conn:
            vector = encode(question)
            prepared = prepare(conn, question, lang, vector, settings.provider, defaults, rules, doc_types)
            return run(conn, prepared, model, context, _write, time.monotonic)
    finally:
        model.close()
