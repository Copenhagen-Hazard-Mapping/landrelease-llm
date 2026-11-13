# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The answer interface (Gate 1, VA.9) — started by the owner, from any directory:

    landrelease-llm/scripts/run_ui.sh

The script sets the code revision from git and `HF_HUB_OFFLINE`, and starts Streamlit with the repository's
`.streamlit/config.toml` (127.0.0.1, headless, usage statistics off). The page refuses to start without the code
revision (`LANDRELEASE_CODE_REVISION`), the model settings or `UI_DATABASE_URL` (Q7).

One question at a time, no history sent (Q6); the questions and answers stay on the page as a sequence. The model,
the language (from `answer/rules/answer.json`) and the document types (those the model may be sent) are chosen in the
sidebar.

Two models (package F, owner, 2026-10-16), from the rules' `models` block (`answer.models`): Gemma served locally by
Ollama, the default, and Mistral over its API. Each has its own documents and its own refusal: without the key the
Mistral choice is refused and Gemma still answers; with Ollama unreachable or the digest wrong, the Gemma choice is
refused and Mistral still answers. A refused model gets no question, and nothing goes to the other model in its place.
The code revision, `UI_DATABASE_URL` and a key in `.env` still stop the page. While Gemma is chosen, every run checks
its digest (`identify`, R11) and, when the model is cold — first, or the last request older than `keep_alive` (R10) —
warms it up under "Loading the local model …"; the warm-up blocks the page until it returns (R12). Each turn names
the model that answered.
The answer is streamed; below it the retrieval used, the flags, the "not in the sources" state, the token counts and
the numbered sources with their text, note markers as `(note n)` (`answer.display`). Question, answer and source
text are shown as plain text, never Markdown (D2, M-02: no image, no link, no markup from a model or a document),
with `dir="auto"`, so Arabic reads right to left; a source's expander label is Markdown-escaped. Every answer and
every failed call is recorded. Beneath the subtitle, on every run, the AI notice (`answer.display.AI_NOTICE`) as
plain text; it is never sent to the model or recorded.

The embedding model is loaded once per process (`st.cache_resource`), after `HF_HUB_OFFLINE` defaults to 1 (F3).
Retrieval, prompt, model and record are `landrelease_llm.answer`'s, as for `ask --answer`; this page only shows them.
"""

import html
import os
import re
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
    prepare_with,
    sendable_documents,
)
from landrelease_llm.answer.display import AI_NOTICE, flags_label, retrieval_label, shown_text, tokens_label
from landrelease_llm.answer.llm import (
    MODEL_KEY,
    ChatError,
    ChatModel,
    ChatSettings,
    OpenAICompatibleChatModel,
    refuse_keys_in,
)
from landrelease_llm.answer.models import OLLAMA, ModelChoice, mistral_label, mistral_settings, model_choices
from landrelease_llm.answer.ollama import LocalReplyRefused, OllamaAnswerModel, ollama_settings
from landrelease_llm.answer.prompt import NO_HEADING, PROMPT_VERSION, Source, language_rules, load_answer_rules
from landrelease_llm.answer.record import (
    CallContext,
    ModelCall,
    code_revision,
    model_context,
    record_answer,
    record_failure,
)
from landrelease_llm.database import ENV_FILE, ConfigError, GuardError, read_env_file, require_ui_url
from landrelease_llm.extraction.client import OllamaSettings
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.grade import pages_label
from landrelease_llm.ui import serving

TITLE = "LandRelease Assistant"
SUBTITLE = "Answers only from the documents listed in the sidebar, each statement with its source."
SOURCE_STYLE = "white-space: pre-wrap; font-family: inherit"
DOCUMENTS_LISTED = 10  # titles listed in the sidebar; beyond, the number of documents per type
AUTO = "auto"
TURNS = "turns"
NOT_IN_SOURCES = "Not in the sources."
LOADING = "Loading the local model …"
CHOICE = "model"
MARKDOWN_PUNCTUATION = re.compile(r"[!-/:-@\[-`{-~]")


@dataclass(frozen=True)
class Setup:
    """What the page needs before the first question; checked before the embedding model loads. `mistral_model`:
    `LLM_MODEL` as set, for the Mistral label (R2)."""

    revision: str
    url: str
    defaults: Mapping[str, Any]
    rules: Mapping[str, Any]
    choices: Mapping[str, ModelChoice]
    mistral_model: str | None


@dataclass(frozen=True)
class Ready:
    """The chosen model: its client and what its answers are recorded with, or why it is refused."""

    choice: ModelChoice
    label: str
    model: ChatModel | None
    call: ModelCall | None
    refusal: str | None


@dataclass(frozen=True)
class Turn:
    """One question as shown again on the next run: the answer, or the failure, its record and the model's label."""

    question: str
    answered: Answered | None
    failure: str | None
    record_id: int
    label: str


def configuration(environ: Mapping[str, str]) -> Setup:
    """The code revision, the interface's database URL and the models offered; ConfigError or GuardError if not. A
    key in `.env` stops the page (R4); each model's own settings are its own refusal (`_ready`)."""
    revision = code_revision(None, environ)
    values = read_env_file()
    refuse_keys_in(ENV_FILE, values)
    url = require_ui_url(values)
    defaults, rules = load_defaults(), load_answer_rules()
    mistral_model = environ.get(MODEL_KEY) or values.get(MODEL_KEY)
    return Setup(revision, url, defaults, rules, model_choices(rules, defaults), mistral_model)


def shown(text: str, direction: str = AUTO) -> str:
    """Text as plain text, for `st.html` (D2, M-02): HTML escaped, no Markdown, so neither a question nor an answer
    can add markup, an image or a link; line breaks kept, the page's own font, in a block of the given direction —
    `auto` follows its first strong character."""
    return f'<div dir="{direction}" style="{SOURCE_STYLE}">{html.escape(text, quote=False)}</div>'


def literal(text: str) -> str:
    """Source text as stored, for `st.html`: no Markdown (`1)` stays `1)`), line breaks kept, the page's own font."""
    return shown(text)


def markdown_escaped(text: str) -> str:
    """`text` with every ASCII punctuation character backslash-escaped, for a label Streamlit reads as Markdown (an
    expander's): no image, link, emphasis, colour or icon directive can come from it (M-02)."""
    return MARKDOWN_PUNCTUATION.sub(r"\\\g<0>", text)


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
    """The expander label of a source; its title and headings come from the document, so it is escaped (M-02)."""
    view = source.view
    headings = " > ".join(view.heading_path) or NO_HEADING
    return markdown_escaped(f"[{source.n}] {view.title} · {headings} · {pages_label(view)}")


@st.cache_resource(show_spinner="Loading the embedding model …")
def _encoder() -> Callable[[str], list[float]]:
    from landrelease_llm.prose.embed import load_query_encoder  # BGE-M3: the `embeddings` extra

    return load_query_encoder()


@st.cache_resource
def _chat_model(key: str, model: str, _settings: ChatSettings) -> ChatModel:
    """One client per model choice and model ID (R5): the settings themselves are not part of the cache key."""
    return OpenAICompatibleChatModel(_settings)


@st.cache_resource
def _local_model(key: str, _settings: OllamaSettings) -> OllamaAnswerModel:
    """One local client per model choice (R5), so its last request is known across runs (R10)."""
    return OllamaAnswerModel(_settings)


def label(setup: Setup, choice: ModelChoice) -> str:
    """The choice's label; the Mistral one names the model in use unless it is the labelled one (R2)."""
    return choice.label if choice.client == OLLAMA else mistral_label(choice, setup.mistral_model)


def _mistral(choice: ModelChoice, name: str, environ: Mapping[str, str]) -> Ready:
    try:
        settings = mistral_settings(environ)
    except ConfigError as error:
        return Ready(choice, name, None, None, str(error))
    call = ModelCall(settings.provider.name, settings.base_url, settings.model, choice.sensitivity)
    return Ready(choice, name, _chat_model(choice.key, settings.model, settings), call, None)


def _warm_up_when_cold(model: OllamaAnswerModel) -> None:
    """Under the loading state, if the model has not been loaded or Ollama has unloaded it (R10)."""
    if model.needs_warm_up():
        with st.spinner(LOADING):
            model.warm_up()


def _local(choice: ModelChoice, name: str) -> Ready:
    """The local model, its digest checked on every run (R11) and warmed up when cold (R10)."""
    try:
        settings = ollama_settings(choice.entry)
        model = _local_model(choice.key, settings)
        model.identify()
        _warm_up_when_cold(model)
    except (ConfigError, ChatError) as error:
        return Ready(choice, name, None, None, str(error))
    call = ModelCall(choice.provider.name, settings.base_url, settings.model, choice.sensitivity)
    return Ready(choice, name, model, call, None)


def _ready(setup: Setup, key: str, environ: Mapping[str, str]) -> Ready:
    choice = setup.choices[key]
    if choice.client == OLLAMA:
        return _local(choice, label(setup, choice))
    return _mistral(choice, label(setup, choice), environ)


def _show_text(text: str, direction: str = AUTO) -> None:
    st.html(shown(text, direction))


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
        else:
            _show_text(turn.answered.reply.text, answer_direction(rules, turn.answered.prepared.lang))
            _show_answer(turn.answered, turn.record_id)
        st.caption(f"Model: {turn.label}")


def _milliseconds(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


def _stream(conn: psycopg.Connection, prepared: Prepared, ready: Ready, context: CallContext, direction: str) -> Turn:
    """Stream the answer into the page and record it, or record the failed call; a refused local reply's streamed
    text is taken off the page (R8)."""
    placeholder, text = st.empty(), ""
    started = time.monotonic()
    stream = ready.model.stream(prepared.messages)
    try:
        for piece in stream:
            text += piece
            placeholder.html(shown(text, direction))
    except ChatError as error:
        if isinstance(error, LocalReplyRefused):
            placeholder.empty()
        record_id = record_failure(conn, context, prepared, error, _milliseconds(started))
        return Turn(prepared.question, None, f"Failed: {type(error).__name__} — {error}", record_id, ready.label)
    latency_ms = _milliseconds(started)
    answered = finish(prepared, stream.reply)
    record_id = record_answer(conn, context, answered, latency_ms)
    return Turn(prepared.question, answered, None, record_id, ready.label)


def _ask(setup: Setup, ready: Ready, question: str, lang: str, doc_types: Sequence[str]) -> Turn:
    """Retrieve what the chosen model may be sent, stream, record and show one question's answer."""
    context = model_context(ready.call, setup.defaults, setup.rules, doc_types, setup.revision)
    encode, choice = _encoder(), ready.choice
    with st.chat_message("assistant"), psycopg.connect(setup.url, connect_timeout=5) as conn:
        vector = encode(question)
        allowed = ready.call.sensitivity
        prepared = prepare_with(
            conn, question, lang, vector, choice.provider, allowed, setup.defaults, setup.rules, doc_types
        )
        turn = _stream(conn, prepared, ready, context, answer_direction(setup.rules, lang))
        if turn.answered is None:
            st.error(f"{turn.failure} · recorded as failed call {turn.record_id}")
        else:
            _show_answer(turn.answered, turn.record_id)
        st.caption(f"Model: {turn.label}")
    return turn


def _choose(setup: Setup) -> str:
    """The model chosen in the sidebar, the rules' `default_model` first; kept across runs."""
    keys = list(setup.choices)
    default = keys.index(setup.rules["default_model"])
    return st.sidebar.radio(
        "Model", keys, index=default, format_func=lambda key: label(setup, setup.choices[key]), key=CHOICE
    )


def _sidebar(setup: Setup, ready: Ready) -> tuple[str, list[str]]:
    """The language and the document types chosen; the chosen model's documents, the model, the prompt version and
    the code revision."""
    languages = setup.rules["languages"]
    lang = st.sidebar.selectbox("Language of the question", list(languages), format_func=lambda c: languages[c]["name"])
    allowed = ready.choice.sensitivity
    with psycopg.connect(setup.url, connect_timeout=5) as conn:
        types = document_types(conn, allowed)
        documents = sendable_documents(conn, allowed)
    chosen = st.sidebar.multiselect("Document types (empty: all)", list(types), format_func=types.get)
    st.sidebar.markdown(f"**Documents** ({', '.join(allowed)})")
    st.sidebar.html(_html_list(documents_summary(documents)))
    model = f"{ready.call.model} ({ready.call.provider})" if ready.call else "not available"
    st.sidebar.caption(f"Model {model} · prompt {PROMPT_VERSION} · code {setup.revision}")
    return lang, chosen


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # F3: before anything imports transformers or huggingface_hub
    st.set_page_config(page_title=TITLE)
    st.title(TITLE)
    st.markdown(SUBTITLE)
    _show_text(AI_NOTICE)
    refused = serving.refusal(st.get_option)
    if refused is not None:
        st.error(f"Not started: {refused}")
        st.stop()
    try:
        setup = configuration(os.environ)
    except (ConfigError, GuardError) as error:
        st.error(f"Not started: {error}")
        st.stop()
    ready = _ready(setup, _choose(setup), os.environ)
    try:
        lang, doc_types = _sidebar(setup, ready)
    except psycopg.Error as error:
        st.error(f"The database could not be read: {type(error).__name__}")
        st.stop()
    if ready.refusal is not None:
        st.error(f"{ready.label} is not available: {ready.refusal}")
    turns: list[Turn] = st.session_state.setdefault(TURNS, [])
    for turn in turns:
        _show_turn(turn, setup.rules)
    question = st.chat_input("Ask a question about mine action", disabled=ready.model is None)
    if not question or ready.model is None:
        return
    with st.chat_message("user"):
        _show_text(question)
    try:
        turns.append(_ask(setup, ready, question, lang, doc_types))
    except psycopg.Error as error:
        st.error(f"The database could not be read or written: {type(error).__name__}; nothing recorded")
    except NotSendable as error:
        st.error(f"Not sent: {error}; nothing recorded")


if __name__ == "__main__":  # `streamlit run` executes the page as `__main__`; importing it runs nothing
    main()
