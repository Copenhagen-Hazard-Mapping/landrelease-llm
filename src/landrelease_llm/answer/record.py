# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The answer record (Gate 1, Q5, owner, 2026-10-08): every answer and every failed call, in revision 0005's
`rag.answer` and `rag.answer_source`.

An answer is stored with its question, language, filters, retrieval parameters, provider, the base URL's host, the
model as requested and as returned, the prompt version, the text, its citations, flags and state, the token counts
(NULL when the provider reported none), the latency and the code revision. A failed call is stored with its error
class only — never its message, which could carry what the provider sent back. Both store the numbered sources sent,
with a snapshot of title, heading path, pages and sensitivity. The key is never stored: the context holds the host.

Writes only; one transaction per record, committed. Opens no connection and calls no model.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from landrelease_llm.answer.answer import Answered, Prepared, sendable_sensitivity
from landrelease_llm.answer.llm import ChatError, ChatSettings
from landrelease_llm.answer.prompt import PROMPT_VERSION, Source
from landrelease_llm.database import ConfigError

RETRIEVAL_KEYS = ("depth", "rrf_k", "fused_depth", "embedding_model_id")
CODE_REVISION_KEY = "LANDRELEASE_CODE_REVISION"


def code_revision(given: str | None, environ: Mapping[str, str]) -> str:
    """The code revision answers are recorded with: `given` (`--code-revision`), else `LANDRELEASE_CODE_REVISION`
    from the process environment (owner, 2026-10-12); refused when neither is set."""
    revision = given or environ.get(CODE_REVISION_KEY)
    if not revision:
        raise ConfigError(
            f"no code revision: pass --code-revision or set {CODE_REVISION_KEY} (scripts/run_ui.sh sets it from git)"
        )
    return revision


@dataclass(frozen=True)
class CallContext:
    """What every record of one setup shares; `retrieval` without the method, which each answer adds."""

    provider: str
    base_url_host: str
    model_requested: str
    retrieval: Mapping[str, Any]
    filters: Mapping[str, Any]
    code_revision: str


def call_context(
    settings: ChatSettings,
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str],
    code_revision: str,
) -> CallContext:
    """The context of the answers asked with these settings, retrieval defaults, answer rules and filters."""
    allowed = sendable_sensitivity(settings.provider, defaults, rules)
    model = ModelCall(settings.provider.name, settings.base_url, settings.model, allowed)
    return model_context(model, defaults, rules, doc_types, code_revision)


@dataclass(frozen=True)
class ModelCall:
    """The model an answer is asked of: provider name, base URL, model as requested, the sensitivities it is sent."""

    provider: str
    base_url: str
    model: str
    sensitivity: Sequence[str]


def model_context(
    model: ModelCall,
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str],
    code_revision: str,
) -> CallContext:
    """As `call_context`, for the model chosen on the Ask page (package F, owner, 2026-10-16)."""
    retrieval = {key: defaults[key] for key in RETRIEVAL_KEYS}
    retrieval["sources_k"] = rules["sources_k"]
    retrieval["sensitivity"] = list(model.sensitivity)
    host = urlsplit(model.base_url).hostname or ""
    filters = {"doc_types": list(doc_types)}
    return CallContext(model.provider, host, model.model, retrieval, filters, code_revision)


def _source_row(answer_id: int, source: Source) -> tuple[Any, ...]:
    """The source's columns; its number is its rank."""
    view = source.view
    snapshot = (view.title, list(view.heading_path), view.page_from, view.page_to, source.sensitivity)
    return (answer_id, source.n, source.n, view.chunk_id, source.score, *snapshot)


def _insert(
    conn: psycopg.Connection, context: CallContext, prepared: Prepared, latency_ms: int, outcome: Mapping[str, Any]
) -> int:
    """One `rag.answer` row and its sources, committed; `outcome` holds the answer's or the failure's columns."""
    columns = {
        "question": prepared.question,
        "lang": prepared.lang,
        "filters": Jsonb(dict(context.filters)),
        "retrieval": Jsonb({"method": prepared.method, **context.retrieval}),
        "provider": context.provider,
        "base_url_host": context.base_url_host,
        "model_requested": context.model_requested,
        "prompt_version": PROMPT_VERSION,
        "latency_ms": latency_ms,
        "code_revision": context.code_revision,
    } | dict(outcome)
    statement = sql.SQL("INSERT INTO rag.answer ({}) VALUES ({}) RETURNING id").format(
        sql.SQL(", ").join(map(sql.Identifier, columns)), sql.SQL(", ").join(sql.Placeholder() * len(columns))
    )
    answer_id = conn.execute(statement, list(columns.values())).fetchone()[0]
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO rag.answer_source (answer_id, n, rank, chunk_id, score, document_title, heading_path, "
            "page_from, page_to, sensitivity) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [_source_row(answer_id, source) for source in prepared.sources],
        )
    conn.commit()
    return answer_id


def record_answer(conn: psycopg.Connection, context: CallContext, answered: Answered, latency_ms: int) -> int:
    """Store an answer with its sources; its ID. `latency_ms` from sending to the last token."""
    reply, assessment = answered.reply, answered.assessment
    outcome = {
        "model_returned": reply.model,
        "answer_text": reply.text,
        "not_in_sources": assessment.not_in_sources,
        "citations": list(assessment.cited),
        "citations_outside": list(assessment.outside),
        "flags": list(assessment.flags),
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
    }
    return _insert(conn, context, answered.prepared, latency_ms, outcome)


def record_failure(
    conn: psycopg.Connection, context: CallContext, prepared: Prepared, error: ChatError, latency_ms: int
) -> int:
    """Store a failed call with the sources it sent and its error class only; its ID."""
    return _insert(conn, context, prepared, latency_ms, {"error_class": type(error).__name__})
