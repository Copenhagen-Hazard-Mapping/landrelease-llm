# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Answering one question from the retrieved chunks (Gate 1; Q3, Q6, Q8, owner, 2026-10-08).

Retrieval as it is (`retrieval.retrieve`, `retrieval.search`), unchanged: a question in a language the corpus holds is
searched by RRF over BM25 and dense; in a language it does not hold, dense only — BM25 has no index there. The
languages come from `rag.chunk.lang`, never from a constant. The sources are the top `sources_k` of that ranking.

What may be sent depends on the provider's own `external` and `named` (`llm.PROVIDERS`), never on its host: an
external provider, and an unnamed loopback server (M-06), get only the sensitivities in `external_sensitivity`
(`public`), and retrieval is restricted to them, so the top `sources_k` stays full. `check_sendable` refuses anything
else once more, before the messages are built. The Ask page and `ask --answer --model` give each model its own
allowlist (`prepare_with`, package F, owner, 2026-10-16); an external provider's sources are still checked against
`external_sensitivity`.

Each question on its own, no history (Q6). `prepare` retrieves and builds the messages; `complete` calls the model,
`finish` assesses a streamed reply. Nothing is recorded here (revision 0005, group 3) and nothing imports Streamlit.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from landrelease_llm.answer.llm import ChatModel, Message, Provider, Reply
from landrelease_llm.answer.prompt import Assessment, Source, assess, build_messages, language_rules
from landrelease_llm.retrieval.grade import chunk_views
from landrelease_llm.retrieval.retrieve import retrieve
from landrelease_llm.retrieval.search import Filters, Hit, dense_search

FUSED = "rrf"
DENSE = "dense"


class NotSendable(ValueError):
    """A source the provider may not be sent."""


@dataclass(frozen=True)
class Prepared:
    """What is sent for one question, and how it was retrieved (`method`: `rrf`, or `dense` for a language without
    sources)."""

    question: str
    lang: str
    method: str
    sources: tuple[Source, ...]
    messages: tuple[Message, ...]
    not_in_sources: str


@dataclass(frozen=True)
class Answered:
    prepared: Prepared
    reply: Reply
    assessment: Assessment


def sendable_sensitivity(provider: Provider, defaults: Mapping[str, Any], rules: Mapping[str, Any]) -> tuple[str, ...]:
    """The sensitivities the provider may be sent: retrieval's allowlist for a named local model; for an external
    provider, and for an unnamed loopback server (M-06), only those in `external_sensitivity`."""
    allowed = tuple(defaults["sensitivity"])
    if not provider.external and provider.named:
        return allowed
    return tuple(value for value in allowed if value in rules["external_sensitivity"])


def check_sendable(sources: Sequence[Source], allowed: Collection[str]) -> None:
    """Refuse sources whose sensitivity the provider may not be sent, naming their chunks."""
    refused = [source for source in sources if source.sensitivity not in allowed]
    if refused:
        named = ", ".join(f"{source.view.chunk_id} ('{source.sensitivity}')" for source in refused)
        raise NotSendable(f"chunks {named} may not be sent to this provider; allowed: {sorted(allowed)}")


def search_method(lang: str, languages: Collection[str]) -> str:
    """RRF for a question in a language the corpus holds, dense only otherwise."""
    return FUSED if lang in languages else DENSE


def corpus_languages(conn: psycopg.Connection, allowed: Sequence[str]) -> set[str]:
    """The languages of the chunks the provider may be sent."""
    rows = conn.execute(
        "SELECT DISTINCT c.lang FROM rag.chunk c JOIN rag.document d ON d.id = c.document_id "
        "WHERE d.sensitivity = ANY(%s)",
        [list(allowed)],
    )
    return {row[0] for row in rows}


def document_types(conn: psycopg.Connection, allowed: Sequence[str]) -> dict[str, str]:
    """The document types of the documents the provider may be sent, concept ID to label, by label; for the filter."""
    rows = conn.execute(
        "SELECT DISTINCT d.doc_type, coalesce(c.pref_label_en, d.doc_type) AS label FROM rag.document d "
        "LEFT JOIN ontology.concept c ON c.id = d.doc_type WHERE d.sensitivity = ANY(%s) ORDER BY label, d.doc_type",
        [list(allowed)],
    )
    return dict(rows.fetchall())


def sendable_documents(conn: psycopg.Connection, allowed: Sequence[str]) -> list[tuple[str, str]]:
    """The documents the provider may be sent, title and document-type label, by title; for the sidebar."""
    rows = conn.execute(
        "SELECT coalesce(d.title, d.source_uri) AS title, coalesce(c.pref_label_en, d.doc_type) FROM rag.document d "
        "LEFT JOIN ontology.concept c ON c.id = d.doc_type WHERE d.sensitivity = ANY(%s) ORDER BY title, d.id",
        [list(allowed)],
    )
    return [(title, label) for title, label in rows.fetchall()]


def _search(
    conn: psycopg.Connection,
    question: str,
    lang: str,
    vector: Sequence[float],
    defaults: Mapping[str, Any],
    allowed: tuple[str, ...],
    doc_types: Sequence[str],
) -> tuple[str, list[Hit]]:
    method = search_method(lang, corpus_languages(conn, allowed))
    if method == FUSED:
        restricted = {**defaults, "sensitivity": list(allowed)}
        return method, retrieve(conn, question, lang, vector, restricted, doc_types)[FUSED]
    filters = Filters(sensitivity=allowed, doc_types=tuple(doc_types))
    return method, dense_search(conn, vector, defaults["embedding_model_id"], filters, defaults["depth"])


def _sources(conn: psycopg.Connection, hits: Sequence[Hit]) -> list[Source]:
    ids = [hit.chunk_id for hit in hits]
    documents = {
        row[0]: row[1:]
        for row in conn.execute(
            "SELECT c.id, d.sensitivity, coalesce(d.attrs ? 'note_markers', false) FROM rag.chunk c "
            "JOIN rag.document d ON d.id = c.document_id WHERE c.id = ANY(%s)",
            [ids],
        )
    }
    views = chunk_views(conn, ids)
    numbered = enumerate(zip(hits, views, strict=True), start=1)
    return [Source(n, hit.score, view, *documents[hit.chunk_id]) for n, (hit, view) in numbered]


def prepare(
    conn: psycopg.Connection,
    question: str,
    lang: str,
    vector: Sequence[float],
    provider: Provider,
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str] = (),
) -> Prepared:
    """Retrieve the sources the provider may be sent and build the messages; `vector` is the encoded question."""
    allowed = sendable_sensitivity(provider, defaults, rules)
    return prepare_with(conn, question, lang, vector, provider, allowed, defaults, rules, doc_types)


def prepare_with(
    conn: psycopg.Connection,
    question: str,
    lang: str,
    vector: Sequence[float],
    provider: Provider,
    allowed: Sequence[str],
    defaults: Mapping[str, Any],
    rules: Mapping[str, Any],
    doc_types: Sequence[str] = (),
) -> Prepared:
    """As `prepare`, with the model's own allowlist (`answer/models.py`, owner, 2026-10-16); the sources are checked
    against it and, for an external provider, against `external_sensitivity` once more."""
    entry = language_rules(rules, lang)
    allowed = tuple(allowed)
    method, hits = _search(conn, question, lang, vector, defaults, allowed, doc_types)
    sources = _sources(conn, hits[: rules["sources_k"]])
    check_sendable(sources, allowed)
    if provider.external:
        check_sendable(sources, rules["external_sensitivity"])
    messages = build_messages(question, lang, sources, rules)
    return Prepared(question, lang, method, tuple(sources), tuple(messages), entry["not_in_sources"])


def finish(prepared: Prepared, reply: Reply) -> Answered:
    """The reply with its citations, state and flags."""
    return Answered(prepared, reply, assess(reply, len(prepared.sources), prepared.not_in_sources))


def complete(prepared: Prepared, model: ChatModel) -> Answered:
    """Send exactly the prepared messages and assess the whole reply."""
    return finish(prepared, model.complete(prepared.messages))
