# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The answer interface, `ui/app.py` (Gate 1, VA.9), run with Streamlit's own test runner (`streamlit.testing`).

No server, no browser, no database, no model: the database URL, the connection, the document types, retrieval, the
record, the chat model and the embedding model are stand-ins, set on the modules the page imports them from. What the
page does with them is tested here; retrieval, prompt, model and record are tested in groups 1–4. How the page looks
in a browser — Arabic right to left among them — is the owner's run.

Package F (owner, 2026-10-16): the committed default is the local model. The fixture makes Mistral the default
(`default_model`), so every test written before F asks Mistral as it did, its assertions unchanged (R16); the local
model is always a stand-in (`Local`), so no test reaches Ollama. The tests of the choice are at the end.
"""

import contextlib
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import psycopg
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from landrelease_llm import database
from landrelease_llm.answer import answer, llm, ollama, prompt, record
from landrelease_llm.answer.llm import ChatError, ChatUnavailable, FakeChatModel, Message, ReplyStream
from landrelease_llm.answer.prompt import Source
from landrelease_llm.extraction.client import ModelNotPinned
from landrelease_llm.prose import embed
from landrelease_llm.retrieval.grade import ChunkView
from landrelease_llm.ui import app

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "src" / "landrelease_llm" / "ui" / "app.py"
UI_URL = "postgresql://landrelease_llm_ui@127.0.0.1:5433/landrelease_llm_dev"
ENVIRON = {
    "LANDRELEASE_CODE_REVISION": "abc1234-dirty",
    "LLM_BASE_URL": "https://api.mistral.ai/v1",
    "LLM_MODEL": "m-2506",
    "MISTRAL_API_KEY": "sk-FAKE-ui",
}
TYPES = {"vocab-document-type:report": "report", "vocab-document-type:standard": "standard"}
DOCUMENTS = [("Field Report on Marked Areas", "report"), ("IMAS 07.11 Land release", "standard")]
SOURCES = (
    Source(1, 0.03, ChunkView(2, "Title p1", ("A", "B"), 4, 5, "Cancellation applies [38] to land."), "public", True),
    Source(2, 0.02, ChunkView(1, "Title p2", (), None, None, "Costs were $5 and <b>high</b>."), "public"),
    Source(
        3, 0.025, ChunkView(5, "Title p3", ("11.1",), 9, 9, "Steps:\n1) survey\n2) *clear* \uf02d # done"), "public"
    ),
)
NOT_IN = "The sources provided do not contain the answer to this question."


class Stack:
    """The stand-ins, and what the page handed them."""

    def __init__(self) -> None:
        self.model: Any = FakeChatModel(["Cancellation ", "applies [1]."], model="m-2506")
        self.prepared: list[tuple[str, str, list[str]]] = []
        self.allowed: list[list[str]] = []
        self.documents = DOCUMENTS
        self.recorded: list[tuple[str, Any, Any, int]] = []
        self.loads = 0
        self.local = Local()
        self.providers: list[str] = []
        self.sent_allowed: list[list[str]] = []
        self.spinners: list[str] = []

    def prepare(self, conn: object, question: str, lang: str, vector: object, provider: object, *rest: Any) -> Any:
        doc_types = list(rest[2])
        self.prepared.append((question, lang, doc_types))
        method = answer.FUSED if lang == "en" else answer.DENSE
        return answer.Prepared(question, lang, method, SOURCES, (Message("user", question),), NOT_IN)

    def prepare_with(self, conn: object, question: str, lang: str, vector: object, provider: Any, *rest: Any) -> Any:
        allowed, doc_types = rest[0], rest[3]
        self.providers.append(provider.name)
        self.sent_allowed.append(list(allowed))
        return self.prepare(conn, question, lang, vector, provider, None, None, doc_types)

    @contextlib.contextmanager
    def spinner(self, text: str, *args: Any, **kwargs: Any) -> Iterator[None]:
        self.spinners.append(text)
        yield

    def document_types(self, conn: object, allowed: list[str]) -> dict[str, str]:
        self.allowed.append(list(allowed))
        return TYPES

    def sendable_documents(self, conn: object, allowed: list[str]) -> list[tuple[str, str]]:
        self.allowed.append(list(allowed))
        return self.documents

    def record_answer(self, conn: object, context: Any, answered: Any, latency_ms: int) -> int:
        self.recorded.append(("answer", context, answered, latency_ms))
        return 31

    def record_failure(self, conn: object, context: Any, prepared: Any, error: Exception, latency_ms: int) -> int:
        self.recorded.append(("failure", context, type(error).__name__, latency_ms))
        return 32

    def encoder(self) -> Any:
        self.loads += 1
        return lambda text: [0.0]


class Local:
    """The local model's stand-in: counts `identify` and `warm_up`, cold until warmed, replies with `pieces`."""

    def __init__(self) -> None:
        self.pieces = ["Gemma ", "answers [1]."]
        self.identified = self.warmed = 0
        self.cold = True
        self.identify_error: ChatError | None = None
        self.stream_error: ChatError | None = None
        self.sent: list[object] = []

    def identify(self) -> None:
        self.identified += 1
        if self.identify_error is not None:
            raise self.identify_error

    def needs_warm_up(self) -> bool:
        return self.cold

    def warm_up(self) -> None:
        self.warmed += 1
        self.cold = False

    def stream(self, messages: object) -> ReplyStream:
        self.sent.append(messages)
        return ReplyStream(self._events())

    def _events(self) -> Iterator[Mapping[str, Any]]:
        for piece in self.pieces:
            yield {"model": LOCAL_MODEL, "choices": [{"delta": {"content": piece}}]}
        if self.stream_error is not None:
            raise self.stream_error
        usage = {"prompt_tokens": 1710, "completion_tokens": 42}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}


LOCAL_MODEL = "gemma4-26b:q4km"
COMMITTED_RULES = prompt.load_answer_rules()
#: The Mistral entry as an operator would add it to `answer.json`; the committed rules hold none (M-11, 2026-11-13).
API_ENTRY = {
    "label": "Mistral Large 4 (API)",
    "labelled_model": "mistral-large-4-0",
    "client": "openai_compatible",
    "sensitivity": ["public"],
}
OPERATOR_RULES = COMMITTED_RULES | {"models": COMMITTED_RULES["models"] | {"mistral-api": API_ENTRY}}


@pytest.fixture
def stack(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stack]:
    fakes = Stack()
    for key, value in ENVIRON.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # the page sets a default; monkeypatch restores the environment
    monkeypatch.setattr(database, "read_env_file", lambda: {"UI_DATABASE_URL": UI_URL})
    monkeypatch.setattr(psycopg, "connect", lambda *args, **kwargs: contextlib.nullcontext(None))
    monkeypatch.setattr(answer, "document_types", fakes.document_types)
    monkeypatch.setattr(answer, "sendable_documents", fakes.sendable_documents)
    monkeypatch.setattr(answer, "prepare", fakes.prepare)
    monkeypatch.setattr(answer, "prepare_with", fakes.prepare_with)
    monkeypatch.setattr(prompt, "load_answer_rules", lambda: OPERATOR_RULES | {"default_model": "mistral-api"})
    monkeypatch.setattr(ollama, "OllamaAnswerModel", lambda settings: fakes.local)
    monkeypatch.setattr(st, "spinner", fakes.spinner)
    monkeypatch.setattr(record, "record_answer", fakes.record_answer)
    monkeypatch.setattr(record, "record_failure", fakes.record_failure)
    monkeypatch.setattr(llm, "OpenAICompatibleChatModel", lambda settings: fakes.model)
    monkeypatch.setattr(embed, "load_query_encoder", fakes.encoder)
    st.cache_resource.clear()
    yield fakes
    st.cache_resource.clear()


def _page() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=30).run()


def _ask(page: AppTest, question: str) -> AppTest:
    return page.chat_input[0].set_value(question).run()


def _markdown(page: AppTest) -> list[str]:
    return [element.value for element in page.markdown]


def _html(elements: Any) -> list[str]:
    return [element.proto.body for element in elements.get("html")]


# Starting


def test_the_page_is_the_landrelease_assistant_with_one_line_beneath(stack: Stack) -> None:
    page = _page()
    assert app.TITLE == "LandRelease Assistant"
    assert page.title[0].value == "LandRelease Assistant"
    assert page.markdown[0].value == (
        "Answers only from the documents listed in the sidebar, each statement with its source."
    )


def test_the_sidebar_lists_the_documents_the_model_may_be_sent_and_the_filter_says_empty_is_all(stack: Stack) -> None:
    page = _page()
    assert page.sidebar.multiselect[0].label == "Document types (empty: all)"
    assert _html(page.sidebar) == ["<ul><li>Field Report on Marked Areas</li><li>IMAS 07.11 Land release</li></ul>"]


def test_beyond_ten_documents_the_sidebar_counts_them_per_type(stack: Stack) -> None:
    stack.documents = [(f"Report {i}", "report") for i in range(9)] + [("A & B", "standard"), ("C", "standard")]
    assert _html(_page().sidebar) == ["<ul><li>report: 9 documents</li><li>standard: 2 documents</li></ul>"]
    assert app.documents_summary([("T", "report")] * 10) == ["T"] * 10
    assert app.documents_summary([("T", "report")] * 11) == ["report: 11 documents"]
    assert app.documents_summary([("T1", "report"), ("T2", "standard")] * 5 + [("T3", "standard")]) == [
        "report: 5 documents",
        "standard: 6 documents",
    ]


def test_without_a_code_revision_the_page_does_not_start_and_loads_no_model(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LANDRELEASE_CODE_REVISION")
    page = _page()
    assert "LANDRELEASE_CODE_REVISION" in page.error[0].value
    assert len(page.chat_input) == 0
    assert stack.loads == 0


def test_without_the_interface_database_url_the_page_does_not_start(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(database, "read_env_file", lambda: {"DEV_DATABASE_URL": UI_URL})
    page = _page()
    assert "UI_DATABASE_URL" in page.error[0].value
    assert len(page.chat_input) == 0


def test_a_database_url_that_is_not_local_is_refused(stack: Stack, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(database, "read_env_file", lambda: {"UI_DATABASE_URL": "postgresql://u@db.example.org/x"})
    assert "'db.example.org'" in _page().error[0].value


def test_the_sidebar_offers_the_languages_of_the_answer_rules_and_the_sendable_document_types(stack: Stack) -> None:
    page = _page()
    assert page.exception == []
    assert page.sidebar.selectbox[0].options == ["English", "Arabic"]
    assert page.sidebar.multiselect[0].options == ["report", "standard"]
    assert stack.allowed == [["public"], ["public"]]  # an external provider: public only (Q8), filter and list
    assert "code abc1234-dirty" in page.sidebar.caption[0].value
    assert stack.loads == 0  # the embedding model loads with the first question, not with the page


AI_NOTICE = "Answers are generated by an AI model and can be wrong. Check the sources."


def test_the_ai_notice_is_shown_as_plain_text_before_the_first_question(stack: Stack) -> None:
    """Release addition (2026-11-13): the notice in the page's own plain-text block, not as Markdown."""
    page = _page()
    assert page.exception == []
    assert app.AI_NOTICE == AI_NOTICE
    assert _html(page).count(app.shown(AI_NOTICE)) == 1
    assert not any(AI_NOTICE in text for text in _markdown(page))
    assert stack.prepared == []


def test_the_ai_notice_stays_while_answers_are_shown_and_reaches_neither_the_model_nor_the_record(
    stack: Stack,
) -> None:
    page = _ask(_ask(_page(), "What is cancellation?"), "What is release?")
    assert page.exception == []
    assert _html(page).count(app.shown(AI_NOTICE)) == 1
    assert app.shown("Cancellation applies [1].") in _html(page)
    assert len(stack.recorded) == 2
    for _, _, answered, _ in stack.recorded:
        assert AI_NOTICE not in answered.reply.text
        assert all(AI_NOTICE not in message.content for message in answered.prepared.messages)
    assert all(AI_NOTICE not in message.content for sent in stack.model.sent for message in sent)


# Answering


def test_a_question_is_answered_and_shown_with_its_sources_below_and_recorded(stack: Stack) -> None:
    page = _ask(_page(), "What is cancellation?")
    assert page.exception == []
    assert stack.prepared == [("What is cancellation?", "en", [])]
    bodies = _html(page)
    assert app.shown("What is cancellation?") in bodies
    assert app.shown("Cancellation applies [1].") in bodies
    assert [expander.label for expander in page.expander] == [  # Markdown escaped in the labels (M-02)
        "\\[1\\] Title p1 · A \\> B · pages 4–5",
        "\\[2\\] Title p2 · no heading · pages unknown",
        "\\[3\\] Title p3 · 11\\.1 · page 9",
    ]
    assert page.caption[0].value == "Retrieval: RRF over BM25 and dense"
    assert page.caption[1].value == "Tokens: prompt 0, completion 0 · recorded as answer 31"
    kind, context, answered, _ = stack.recorded[0]
    assert (kind, context.code_revision) == ("answer", "abc1234-dirty")
    assert answered.reply.text == "Cancellation applies [1]."


def test_source_text_shows_note_markers_as_notes_only_where_the_document_has_notes(stack: Stack) -> None:
    bodies = _html(_ask(_page(), "What is cancellation?"))
    assert app.literal("Cancellation applies (note 38) to land.") in bodies
    assert app.literal("Costs were $5 and <b>high</b>.") in bodies


def test_source_text_is_shown_as_stored_without_markdown_line_breaks_kept_list_marks_as_bullets(stack: Stack) -> None:
    """Owner, 2026-10-12 (5b, items 8 and 9): `1)` stays `1)`, `*clear*` and `#` stay; U+F02D shows as `•`."""
    bodies = _html(_ask(_page(), "What is cancellation?"))
    style = app.SOURCE_STYLE
    assert f'<div dir="auto" style="{style}">Steps:\n1) survey\n2) *clear* • # done</div>' in bodies
    assert app.literal("a <b> & $5") == f'<div dir="auto" style="{style}">a &lt;b&gt; &amp; $5</div>'
    assert style == "white-space: pre-wrap; font-family: inherit"


def test_an_arabic_question_is_searched_dense_only_and_shown_with_its_direction_from_its_text(stack: Stack) -> None:
    page = _page()
    page.sidebar.selectbox[0].set_value("ar").run()
    page = _ask(page, "ما هو الإلغاء؟")
    assert stack.prepared == [("ما هو الإلغاء؟", "ar", [])]
    assert page.info[0].value == "Retrieval: dense only — the corpus holds no chunks in the question's language"
    assert app.shown("ما هو الإلغاء؟") in _html(page)
    assert app.shown("ما هو الإلغاء؟").startswith('<div dir="auto" ')


def test_an_arabic_answer_is_shown_right_to_left_as_a_whole_and_an_english_one_by_its_text(stack: Stack) -> None:
    """Owner, 2026-10-12 (5b, item 7): bullets, items and paragraphs in one direction; from the answer rules."""
    stack.model = FakeChatModel(["- الإلغاء [1]"])
    page = _page()
    page.sidebar.selectbox[0].set_value("ar").run()
    assert app.shown("- الإلغاء [1]", "rtl") in _html(_ask(page, "ما هو الإلغاء؟"))
    stack.model = FakeChatModel(["- Cancellation [1]"])
    st.cache_resource.clear()  # the page keeps one chat model per process
    assert app.shown("- Cancellation [1]") in _html(_ask(_page(), "What is it?"))


def test_the_document_types_chosen_go_to_retrieval_and_to_the_record(stack: Stack) -> None:
    page = _page()
    page.sidebar.multiselect[0].set_value(["vocab-document-type:standard"]).run()
    _ask(page, "What is cancellation?")
    assert stack.prepared[0][2] == ["vocab-document-type:standard"]
    assert stack.recorded[0][1].filters == {"doc_types": ["vocab-document-type:standard"]}


class Scripted:
    """A model replying with the given stream events."""

    def __init__(self, events: list[Mapping[str, Any]], fail: bool = False) -> None:
        self.events, self.fail = events, fail

    def stream(self, messages: object) -> ReplyStream:
        return ReplyStream(self._events())

    def _events(self) -> Iterator[Mapping[str, Any]]:
        yield from self.events
        if self.fail:
            raise ChatUnavailable("mistral: HTTP 503")


def _delta(text: str) -> dict[str, Any]:
    return {"model": "m-2506", "choices": [{"delta": {"content": text}}]}


def test_the_flags_and_missing_token_counts_are_shown(stack: Stack) -> None:
    stack.model = Scripted([_delta("Cancellation [9] is"), {"choices": [{"delta": {}, "finish_reason": "length"}]}])
    page = _ask(_page(), "What is cancellation?")
    assert page.warning[0].value == "Flags: citation outside the set (9); cut by the token limit"
    assert page.caption[1].value == "Tokens: prompt missing, completion missing · recorded as answer 31"


def test_the_not_in_the_sources_state_is_shown(stack: Stack) -> None:
    stack.model = FakeChatModel([NOT_IN])
    page = _ask(_page(), "Who won the 1954 World Cup?")
    assert [element.value for element in page.info] == ["Not in the sources."]
    assert len(page.warning) == 0


def test_a_failed_call_is_shown_and_recorded_with_its_error_class(stack: Stack) -> None:
    stack.model = Scripted([_delta("Cancel")], fail=True)
    page = _ask(_page(), "What is cancellation?")
    assert page.error[0].value == "Failed: ChatUnavailable — mistral: HTTP 503 · recorded as failed call 32"
    assert [entry[0] for entry in stack.recorded] == ["failure"]
    assert stack.recorded[0][2] == "ChatUnavailable"


def test_earlier_questions_stay_on_the_page_and_the_embedding_model_loads_once(stack: Stack) -> None:
    page = _ask(_ask(_page(), "What is cancellation?"), "Who is a victim?")
    assert page.exception == []
    assert [entry[0] for entry in stack.prepared] == ["What is cancellation?", "Who is a victim?"]
    assert [message.name for message in page.chat_message] == ["user", "assistant", "user", "assistant"]
    assert app.shown("What is cancellation?") in _html(page)
    assert stack.loads == 1


def test_a_database_failure_while_answering_is_shown_and_nothing_is_recorded(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = _page()

    def unreachable(*args: object, **kwargs: object) -> Any:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(answer, "prepare_with", unreachable)  # package F: the page prepares with the model's allowlist
    page = _ask(page, "What is cancellation?")
    assert page.error[0].value == "The database could not be read or written: OperationalError; nothing recorded"
    assert stack.recorded == []


# The model choice (package F, owner, 2026-10-16; VL.2, VL.3, VL.7, VL.9, VL.11, VL.12)


def _committed_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The committed rules with the operator's Mistral entry added, Gemma the default."""
    monkeypatch.setattr(prompt, "load_answer_rules", lambda: OPERATOR_RULES)


def _model_captions(page: AppTest) -> list[str]:
    return [caption.value for caption in page.caption if caption.value.startswith("Model: ")]


def test_the_committed_rules_offer_only_gemma_even_with_mistral_configured_and_nothing_reaches_an_api(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner, 2026-11-13 (M-11): with the committed rules the page offers the local model only, although the
    environment names the Mistral API, a model and a key; no API client is made."""
    monkeypatch.setattr(prompt, "load_answer_rules", lambda: COMMITTED_RULES)
    made: list[object] = []
    monkeypatch.setattr(llm, "OpenAICompatibleChatModel", lambda settings: made.append(settings) or stack.model)
    page = _ask(_page(), "What is cancellation?")
    assert page.exception == []
    radio = page.sidebar.radio[0]
    assert (radio.options, radio.value) == (["Gemma 4 26B A4B (local)"], "gemma-local")
    assert (stack.providers, stack.sent_allowed) == (["local"], [["public", "internal"]])
    assert (made, stack.model.sent) == ([], [])


def test_the_sidebar_offers_both_models_gemma_first_and_by_default_with_its_documents(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    page = _page()
    assert page.exception == []
    radio = page.sidebar.radio[0]
    assert (radio.label, radio.options, radio.value) == (
        "Model",
        ["Gemma 4 26B A4B (local)", "Mistral m-2506 (API)"],
        "gemma-local",
    )
    assert stack.allowed == [["public", "internal"], ["public", "internal"]]
    assert "**Documents** (public, internal)" in _markdown(page.sidebar)
    assert f"Model {LOCAL_MODEL} (local)" in page.sidebar.caption[0].value
    assert (stack.local.identified, stack.local.warmed) == (1, 1)
    assert stack.spinners == ["Loading the local model …"] and app.LOADING == "Loading the local model …"


def test_the_mistral_label_is_the_owners_only_while_the_model_is_mistral_large_4(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "mistral-large-4-0")
    page = _page()
    assert page.sidebar.radio[0].options == ["Gemma 4 26B A4B (local)", "Mistral Large 4 (API)"]
    assert "Model mistral-large-4-0 (mistral)" in page.sidebar.caption[0].value
    assert stack.local.identified == 0  # Mistral chosen: the local model is neither checked nor warmed up


def test_a_question_to_gemma_is_sent_public_and_internal_documents_and_recorded_as_local(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    page = _ask(_page(), "What is cancellation?")
    assert page.exception == []
    assert app.shown("Gemma answers [1].") in _html(page)
    assert (stack.providers, stack.sent_allowed) == (["local"], [["public", "internal"]])
    assert (len(stack.local.sent), stack.model.sent) == (1, [])
    kind, context, answered, _ = stack.recorded[0]
    assert kind == "answer"
    assert (context.provider, context.base_url_host, context.model_requested) == ("local", "127.0.0.1", LOCAL_MODEL)
    assert context.retrieval["sensitivity"] == ["public", "internal"]
    assert (answered.reply.model, answered.reply.prompt_tokens) == (LOCAL_MODEL, 1710)
    assert page.caption[2].value == "Model: Gemma 4 26B A4B (local)"


def test_gemmas_digest_is_checked_on_every_run_and_it_is_warmed_up_again_only_when_cold(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    page = _ask(_ask(_page(), "One?"), "Two?")
    assert (stack.local.identified, stack.local.warmed) == (3, 1)
    stack.local.cold = True  # the last local request is older than keep_alive
    page.run()
    assert (stack.local.identified, stack.local.warmed) == (4, 2)
    assert stack.spinners == [app.LOADING, app.LOADING]


def test_the_owner_switches_models_between_turns_and_each_turn_names_the_model_that_answered(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    page = _ask(_page(), "One?")
    page.sidebar.radio[0].set_value("mistral-api").run()
    page = _ask(page, "Two?")
    assert page.exception == []
    assert stack.providers == ["local", "mistral"]
    assert stack.sent_allowed == [["public", "internal"], ["public"]]  # Mistral is never sent an internal chunk
    assert (len(stack.local.sent), len(stack.model.sent)) == (1, 1)  # one client per model (R5)
    assert [entry[1].provider for entry in stack.recorded] == ["local", "mistral"]
    assert _model_captions(page) == ["Model: Gemma 4 26B A4B (local)", "Model: Mistral m-2506 (API)"]
    assert stack.local.identified == 2  # not on the runs with Mistral chosen


def test_each_mistral_question_is_sent_as_one_turn_with_no_earlier_turn(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 9 (owner, 2026-11-12): no history and no earlier reply is sent, so Mistral's rule on sending thinking
    chunks back in a multi-turn chat does not apply. Each call is exactly that question's prepared messages."""
    _committed_default(monkeypatch)
    page = _page()
    page.run()
    page.sidebar.radio[0].set_value("mistral-api").run()
    page = _ask(_ask(page, "One?"), "Two?")
    assert page.exception == []
    assert stack.model.sent == [[Message("user", "One?")], [Message("user", "Two?")]]


def test_without_the_key_mistral_is_refused_gemma_still_answers_and_the_page_goes_on(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    monkeypatch.delenv("MISTRAL_API_KEY")
    page = _ask(_page(), "One?")
    assert [entry[0] for entry in stack.recorded] == ["answer"]
    page.sidebar.radio[0].set_value("mistral-api").run()
    assert page.exception == []
    assert page.error[0].value.startswith("Mistral m-2506 (API) is not available: MISTRAL_API_KEY is not set")
    assert page.chat_input[0].proto.disabled
    assert _model_captions(page) == ["Model: Gemma 4 26B A4B (local)"]  # the earlier turn stays
    assert [entry[0] for entry in stack.prepared] == ["One?"]  # no question can be asked: nothing sent to either
    assert (len(stack.local.sent), len(stack.recorded)) == (1, 1)


def test_with_ollama_unreachable_gemma_is_refused_without_a_warm_up_and_mistral_still_answers(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    stack.local.identify_error = ChatUnavailable("ollama: ConnectError")
    page = _page()
    assert page.exception == []
    assert page.error[0].value == "Gemma 4 26B A4B (local) is not available: ollama: ConnectError"
    assert page.chat_input[0].proto.disabled
    assert stack.local.warmed == 0 and stack.spinners == []
    assert "Model not available" in page.sidebar.caption[0].value
    page.sidebar.radio[0].set_value("mistral-api").run()
    page = _ask(page, "One?")
    assert len(page.error) == 0
    assert (stack.providers, stack.local.sent) == (["mistral"], [])


def test_a_digest_without_the_pinned_prefix_refuses_gemma_and_nothing_is_sent(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    stack.local.identify_error = ModelNotPinned(f"ollama: model '{LOCAL_MODEL}' has digest ffffffffffff, expected x")
    page = _page()
    assert "has digest ffffffffffff" in page.error[0].value
    assert page.chat_input[0].proto.disabled  # a browser user cannot ask; AppTest refuses to, too
    assert (stack.prepared, stack.local.sent, stack.recorded, stack.local.warmed) == ([], [], [], 0)


def test_a_base_url_that_is_not_the_mistral_api_refuses_the_mistral_choice(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    page = _page()
    assert page.exception == []
    assert "is not the Mistral API" in page.error[0].value
    assert page.chat_input[0].proto.disabled


def test_a_key_in_the_env_file_stops_the_whole_page_and_no_model_is_checked(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    monkeypatch.setattr(database, "read_env_file", lambda: {"UI_DATABASE_URL": UI_URL, "MISTRAL_API_KEY": "sk-FAKE"})
    page = _page()
    assert page.error[0].value.startswith("Not started: ") and "holds MISTRAL_API_KEY" in page.error[0].value
    assert "sk-FAKE" not in page.error[0].value
    assert (len(page.chat_input), len(page.sidebar.radio), stack.local.identified) == (0, 0, 0)


def test_without_a_code_revision_the_local_model_is_neither_checked_nor_warmed_up(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _committed_default(monkeypatch)
    monkeypatch.delenv("LANDRELEASE_CODE_REVISION")
    _page()
    assert (stack.local.identified, stack.local.warmed) == (0, 0)


@pytest.mark.parametrize(
    "error",
    [
        ollama.PromptFilledContext("ollama: the prompt filled num_ctx 16384 (16384 tokens)"),
        ollama.ThinkingRefused("ollama: the reply carried thinking text"),
    ],
)
def test_a_refused_local_reply_is_taken_off_the_page_and_recorded_as_a_failed_call(
    stack: Stack, monkeypatch: pytest.MonkeyPatch, error: ChatError
) -> None:
    _committed_default(monkeypatch)
    stack.local.stream_error = error
    page = _ask(_page(), "One?")
    assert app.shown("Gemma answers [1].") not in _html(page)
    assert page.error[0].value == f"Failed: {type(error).__name__} — {error} · recorded as failed call 32"
    assert [(entry[0], entry[2]) for entry in stack.recorded] == [("failure", type(error).__name__)]
    assert _model_captions(page) == ["Model: Gemma 4 26B A4B (local)"]


# What the page shows, and how it is served


def test_shown_text_is_taken_literally_and_its_direction_follows_its_text() -> None:
    """D2 (M-02): plain text in an HTML block, not Markdown; `$` needs no escape, since nothing renders mathematics."""
    style = app.SOURCE_STYLE
    assert app.shown("a <script>x</script> & $5 or $6") == (
        f'<div dir="auto" style="{style}">a &lt;script&gt;x&lt;/script&gt; &amp; $5 or $6</div>'
    )
    assert app.shown("x", "rtl") == f'<div dir="rtl" style="{style}">x</div>'


IMAGE = "![a](https://example.invalid/x)"
LINK = "[a](https://example.invalid)"


@pytest.mark.parametrize("reply", [IMAGE, LINK, f"See {IMAGE} and {LINK}."])
def test_an_answer_with_a_markdown_image_or_link_is_shown_as_plain_text_both_streamed_and_again(
    stack: Stack, reply: str
) -> None:
    """M-02: neither the streamed answer nor the turn shown again on the next run is Markdown, so no image loads and
    no link is made."""
    stack.model = FakeChatModel([reply])
    page = _ask(_page(), "What is cancellation?")
    again = page.run()
    for shown_page in (page, again):
        assert app.shown(reply) in _html(shown_page)
        assert not [text for text in _markdown(shown_page) if "example.invalid" in text]
        assert shown_page.get("imgs") == []


def test_a_source_title_or_heading_with_markdown_is_escaped_in_its_expander_label() -> None:
    """M-02: an expander label is Markdown (images included); a title or heading from a document is not."""
    source = Source(1, 0.1, ChunkView(9, IMAGE, (LINK, "**b**"), 1, 1, "text"), "public")
    label = app.source_label(source)
    assert label == (
        "\\[1\\] \\!\\[a\\]\\(https\\:\\/\\/example\\.invalid\\/x\\) · "
        "\\[a\\]\\(https\\:\\/\\/example\\.invalid\\) \\> \\*\\*b\\*\\* · page 1"
    )
    assert app.markdown_escaped("Arabic: \u0627 \u2013 1") == "Arabic\\: \u0627 \u2013 1"  # only ASCII is escaped


def test_streamlit_started_from_the_repository_binds_to_loopback_headless_without_usage_statistics() -> None:
    """The configuration as Streamlit itself resolves it, from the directory `scripts/run_ui.sh` starts it in."""
    code = (
        "from streamlit import config; config.get_config_options(force_reparse=True); "
        "print(config.get_option('server.address'), config.get_option('server.headless'), "
        "config.get_option('browser.gatherUsageStats'), config.get_option('server.fileWatcherType'), "
        "config.get_option('client.toolbarMode'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60, check=True
    )
    assert result.stdout.split() == ["127.0.0.1", "True", "False", "none", "minimal"]
