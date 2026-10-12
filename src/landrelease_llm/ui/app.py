# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The answer interface (Gate 1, VA.9) — started by the owner, from any directory:

    landrelease-llm/scripts/run_ui.sh

The script sets the code revision from git and `HF_HUB_OFFLINE`, and starts Streamlit with the repository's
`.streamlit/config.toml` (127.0.0.1, headless, usage statistics off). The page refuses to start without the code
revision (`LANDRELEASE_CODE_REVISION`), the model settings or `UI_DATABASE_URL` (Q7).

One question at a time, no history sent (Q6); the questions and answers stay on the page as a sequence. The language
(from `answer/rules/answer.json`) and the document types (those the provider may be sent) are chosen in the sidebar.
The answer is streamed; below it the retrieval used, the flags, the "not in the sources" state, the token counts and
the numbered sources with their text, note markers as `(note n)` (`answer.display`). Question, answer and source
text are shown with `dir="auto"`, so Arabic reads right to left. Every answer and every failed call is recorded.

The embedding model is loaded once per process (`st.cache_resource`), after `HF_HUB_OFFLINE` defaults to 1 (F3).
Retrieval, prompt, model and record are `landrelease_llm.answer`'s, as for `ask --answer`; this page only shows them.
"""

import html
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
import streamlit as st

from landrelease_llm.answer.answer import (
    DENSE,
    Answered,
    NotSendable,
    Prepared,
    document_types,
    finish,
    prepare,
    sendable_documents,
    sendable_sensitivity,
)
from landrelease_llm.answer.display import flags_label, retrieval_label, shown_text, tokens_label
from landrelease_llm.answer.llm import ChatError, ChatModel, ChatSettings, OpenAICompatibleChatModel
from landrelease_llm.answer.prompt import NO_HEADING, PROMPT_VERSION, Source, language_rules, load_answer_rules
from landrelease_llm.answer.record import CallContext, call_context, code_revision, record_answer, record_failure
from landrelease_llm.database import ConfigError, GuardError, read_env_file, require_ui_url
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.grade import pages_label

TITLE = "LandRelease Assistant"
SUBTITLE = "Answers only from the documents listed in the sidebar, each statement with its source."
SOURCE_STYLE = "white-space: pre-wrap; font-family: inherit"
DOCUMENTS_LISTED = 10  # titles listed in the sidebar; beyond, the number of documents per type
AUTO = "auto"
TURNS = "turns"
NOT_IN_SOURCES = "Not in the sources."


@dataclass(frozen=True)
class Setup:
    """What the page needs before the first question; checked before the embedding model loads."""

    settings: ChatSettings
    revision: str
    url: str
    defaults: Mapping[str, Any]
    rules: Mapping[str, Any]


@dataclass(frozen=True)
class Turn:
    """One question as shown again on the next run: the answer, or the failure, and its record."""

    question: str
    answered: Answered | None
    failure: str | None
    record_id: int


def configuration(environ: Mapping[str, str]) -> Setup:
    """The code revision, the model settings and the interface's database URL; ConfigError or GuardError if not."""
    revision = code_revision(None, environ)
    settings = ChatSettings.from_environment(environ)
    url = require_ui_url(read_env_file())
    return Setup(settings, revision, url, load_defaults(), load_answer_rules())


def shown(text: str, direction: str = AUTO) -> str:
    """Text as Markdown in a block of the given direction — `auto` follows its first strong character; HTML and `$`
    taken literally, so neither a question nor an answer can add markup or mathematics."""
    literal = html.escape(text, quote=False).replace("$", "\\$")
    return f'<div dir="{direction}">\n\n{literal}\n\n</div>'


def literal(text: str) -> str:
    """Source text as stored, for `st.html`: no Markdown (`1)` stays `1)`), line breaks kept, the page's own font."""
    return f'<div dir="auto" style="{SOURCE_STYLE}">{html.escape(text, quote=False)}</div>'


def answer_direction(rules: Mapping[str, Any], lang: str) -> str:
    """The answer block's direction from the answer rules (`direction`, Arabic `rtl`), else `auto` (owner, 5b)."""
    return language_rules(rules, lang).get("direction", AUTO)


def documents_summary(documents: Sequence[tuple[str, str]]) -> list[str]:
    """Up to `DOCUMENTS_LISTED` titles; beyond, the number of documents per type, by type."""
    if len(documents) <= DOCUMENTS_LISTED:
        return [title for title, _ in documents]
    counts = Counter(label for _, label in documents)
    return [f"{label}: {counts[label]} documents" for label in sorted(counts)]


def _html_list(items: Sequence[str]) -> str:
    return "<ul>" + "".join(f"<li>{html.escape(item, quote=False)}</li>" for item in items) + "</ul>"


def source_label(source: Source) -> str:
    view = source.view
    headings = " > ".join(view.heading_path) or NO_HEADING
    return f"[{source.n}] {view.title} · {headings} · {pages_label(view)}"


@st.cache_resource(show_spinner="Loading the embedding model …")
def _encoder() -> Callable[[str], list[float]]:
    from landrelease_llm.prose.embed import load_query_encoder  # BGE-M3: the `embeddings` extra

    return load_query_encoder()


@st.cache_resource
def _model(_settings: ChatSettings) -> ChatModel:
    return OpenAICompatibleChatModel(_settings)


def _show_text(text: str, direction: str = AUTO) -> None:
    st.markdown(shown(text, direction), unsafe_allow_html=True)


def _show_answer(answered: Answered, record_id: int) -> None:
    """Below the streamed answer: the retrieval, the flags, the state, the tokens, then the sources."""
    method, assessment = answered.prepared.method, answered.assessment
    show_method = st.info if method == DENSE else st.caption
    show_method(f"Retrieval: {retrieval_label(method)}")
    if assessment.flags:
        st.warning(f"Flags: {flags_label(assessment)}")
    if assessment.not_in_sources:
        st.info(NOT_IN_SOURCES)
    st.caption(f"Tokens: {tokens_label(answered.reply)} · recorded as answer {record_id}")
    _show_sources(answered.prepared.sources)


def _show_sources(sources: Sequence[Source]) -> None:
    st.markdown("**Sources**")
    for source in sources:
        with st.expander(source_label(source)):
            st.html(literal(shown_text(source)))


def _show_turn(turn: Turn, rules: Mapping[str, Any]) -> None:
    with st.chat_message("user"):
        _show_text(turn.question)
    with st.chat_message("assistant"):
        if turn.answered is None:
            st.error(f"{turn.failure} · recorded as failed call {turn.record_id}")
            return
        _show_text(turn.answered.reply.text, answer_direction(rules, turn.answered.prepared.lang))
        _show_answer(turn.answered, turn.record_id)


def _milliseconds(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


def _stream(
    conn: psycopg.Connection, prepared: Prepared, model: ChatModel, context: CallContext, direction: str
) -> Turn:
    """Stream the answer into the page and record it, or record the failed call."""
    placeholder, text = st.empty(), ""
    started = time.monotonic()
    stream = model.stream(prepared.messages)
    try:
        for piece in stream:
            text += piece
            placeholder.markdown(shown(text, direction), unsafe_allow_html=True)
    except ChatError as error:
        record_id = record_failure(conn, context, prepared, error, _milliseconds(started))
        return Turn(prepared.question, None, f"Failed: {type(error).__name__} — {error}", record_id)
    latency_ms = _milliseconds(started)
    answered = finish(prepared, stream.reply)
    return Turn(prepared.question, answered, None, record_answer(conn, context, answered, latency_ms))


def _ask(setup: Setup, question: str, lang: str, doc_types: Sequence[str]) -> Turn:
    """Retrieve, stream, record and show one question's answer."""
    context = call_context(setup.settings, setup.defaults, setup.rules, doc_types, setup.revision)
    encode, model = _encoder(), _model(setup.settings)
    with st.chat_message("assistant"), psycopg.connect(setup.url, connect_timeout=5) as conn:
        vector = encode(question)
        provider = setup.settings.provider
        prepared = prepare(conn, question, lang, vector, provider, setup.defaults, setup.rules, doc_types)
        turn = _stream(conn, prepared, model, context, answer_direction(setup.rules, lang))
        if turn.answered is None:
            st.error(f"{turn.failure} · recorded as failed call {turn.record_id}")
        else:
            _show_answer(turn.answered, turn.record_id)
    return turn


def _sidebar(setup: Setup) -> tuple[str, list[str]]:
    """The language and the document types chosen; with the model, the prompt version and the code revision."""
    languages = setup.rules["languages"]
    lang = st.sidebar.selectbox("Language of the question", list(languages), format_func=lambda c: languages[c]["name"])
    allowed = sendable_sensitivity(setup.settings.provider, setup.defaults, setup.rules)
    with psycopg.connect(setup.url, connect_timeout=5) as conn:
        types = document_types(conn, allowed)
        documents = sendable_documents(conn, allowed)
    chosen = st.sidebar.multiselect("Document types (empty: all)", list(types), format_func=types.get)
    st.sidebar.markdown("**Documents**")
    st.sidebar.html(_html_list(documents_summary(documents)))
    st.sidebar.caption(
        f"Model {setup.settings.model} ({setup.settings.provider.name}) · prompt {PROMPT_VERSION} · "
        f"code {setup.revision}"
    )
    return lang, chosen


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    st.set_page_config(page_title=TITLE)
    st.title(TITLE)
    st.markdown(SUBTITLE)
    try:
        setup = configuration(os.environ)
    except (ConfigError, GuardError) as error:
        st.error(f"Not started: {error}")
        st.stop()
    try:
        lang, doc_types = _sidebar(setup)
    except psycopg.Error as error:
        st.error(f"The database could not be read: {type(error).__name__}")
        st.stop()
    turns: list[Turn] = st.session_state.setdefault(TURNS, [])
    for turn in turns:
        _show_turn(turn, setup.rules)
    question = st.chat_input("Ask a question about mine action")
    if not question:
        return
    with st.chat_message("user"):
        _show_text(question)
    try:
        turns.append(_ask(setup, question, lang, doc_types))
    except psycopg.Error as error:
        st.error(f"The database could not be read or written: {type(error).__name__}; nothing recorded")
    except NotSendable as error:
        st.error(f"Not sent: {error}; nothing recorded")


if __name__ == "__main__":  # `streamlit run` executes the page as `__main__`; importing it runs nothing
    main()
