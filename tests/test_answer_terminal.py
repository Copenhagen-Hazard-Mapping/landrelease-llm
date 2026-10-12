# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`ask --answer`, the terminal fallback (Gate 1, VA.8): the answer streamed, its flags, the numbered sources,
recorded like the interface's answers; the code revision required (owner, 2026-10-12).

Tests without a mark need no database: the fake model, and the record functions replaced by stand-ins. The test
marked `db` records into the test database at the head revision.
"""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.answer import record, terminal
from landrelease_llm.answer.answer import Prepared, finish
from landrelease_llm.answer.llm import ChatSettings, ChatUnavailable, FakeChatModel, Message, Reply, ReplyStream
from landrelease_llm.answer.prompt import Source
from landrelease_llm.database import ConfigError
from landrelease_llm.prose import embed
from landrelease_llm.retrieval import ask
from landrelease_llm.retrieval.grade import ChunkView

SOURCES = (
    Source(
        n=1,
        score=0.03,
        view=ChunkView(2, "Title p1", ("A", "B"), 4, 5, "Cancellation  applies [38]\nto land."),
        sensitivity="public",
    ),
    Source(n=2, score=0.02, view=ChunkView(1, "Title p1", (), None, None, "text"), sensitivity="public"),
)
MESSAGES = (Message("system", "instructions"), Message("user", "sources and question"))


def _prepared(method: str = "rrf") -> Prepared:
    return Prepared("What is cancellation?", "en", method, SOURCES, MESSAGES, "Not in the sources.")


def _answered(text: str, finish_reason: str = "stop", method: str = "rrf", tokens: tuple = (120, 7)):
    return finish(_prepared(method), Reply(text, "m-2506", *tokens, finish_reason))


# The code revision


def test_the_code_revision_given_wins_over_the_variable() -> None:
    assert record.code_revision("abc1234", {"LANDRELEASE_CODE_REVISION": "def5678"}) == "abc1234"


def test_the_code_revision_falls_back_to_the_variable() -> None:
    assert record.code_revision(None, {"LANDRELEASE_CODE_REVISION": "def5678-dirty"}) == "def5678-dirty"


def test_without_a_code_revision_the_start_is_refused_naming_the_variable_and_the_option() -> None:
    with pytest.raises(ConfigError) as excinfo:
        record.code_revision(None, {})
    assert "LANDRELEASE_CODE_REVISION" in str(excinfo.value)
    assert "--code-revision" in str(excinfo.value)


# The report


def test_the_report_names_the_retrieval_the_flags_the_tokens_the_sources_and_the_record() -> None:
    assert terminal.report(_answered("Cancellation [1] [4]."), 17) == [
        "retrieval: RRF over BM25 and dense",
        "flags: citation outside the set (4)",
        "tokens: prompt 120, completion 7",
        "sources:",
        "[1] Title p1 | A > B | pages 4–5 | Cancellation applies [38] to land.",
        "[2] Title p1 | no heading | pages unknown | text",
        "recorded as answer 17",
    ]


def test_a_note_marker_in_a_document_with_notes_is_shown_as_a_note_in_the_source_line() -> None:
    """Q4 (owner, 2026-10-12): `(note 38)`, so it cannot be read as source 38; the stored text keeps ` [38]`."""
    noted = Source(n=1, score=0.03, view=SOURCES[0].view, sensitivity="public", notes=True)
    prepared = Prepared("What is cancellation?", "en", "rrf", (noted,), MESSAGES, "Not in the sources.")
    lines = terminal.report(finish(prepared, Reply("Cancellation [1].", "m-2506", 1, 1, "stop")), 21)
    assert lines[4] == "[1] Title p1 | A > B | pages 4–5 | Cancellation applies (note 38) to land."


def test_a_dense_only_search_every_flag_and_missing_tokens_are_reported() -> None:
    answered = _answered("Cancellation [9] is", finish_reason="length", method="dense", tokens=(None, None))
    assert terminal.report(answered, 18)[:3] == [
        "retrieval: dense only — the corpus holds no chunks in the question's language",
        "flags: citation outside the set (9); cut by the token limit",
        "tokens: prompt missing, completion missing",
    ]
    assert terminal.report(_answered("Cancellation is a release."), 19)[1] == "flags: no citation"


def test_the_not_in_the_sources_state_is_reported_without_a_flag() -> None:
    assert terminal.report(_answered("Not in the sources."), 20)[1:3] == [
        "flags: none",
        "state: not in the sources",
    ]


# The run, with stand-ins for the record


class Stored:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def answer(self, conn: object, context: object, answered: object, latency_ms: int) -> int:
        self.calls.append(("answer", answered, latency_ms))
        return 17

    def failure(self, conn: object, context: object, prepared: object, error: Exception, latency_ms: int) -> int:
        self.calls.append(("failure", type(error).__name__, latency_ms))
        return 18


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> Stored:
    store = Stored()
    monkeypatch.setattr(terminal, "record_answer", store.answer)
    monkeypatch.setattr(terminal, "record_failure", store.failure)
    return store


def _clock(*values: float) -> Callable[[], float]:
    return iter(values).__next__


def test_the_answer_is_streamed_then_reported_and_recorded_with_its_latency(stored: Stored) -> None:
    written: list[str] = []
    fake = FakeChatModel(["Cancellation ", "[1]."], model="m-2506")
    status = terminal.run(None, _prepared(), fake, None, written.append, _clock(10.0, 10.84))
    assert status == 0
    assert written[:3] == ["Cancellation ", "[1].", "\n\n"]
    assert written[-1] == "recorded as answer 17\n"
    assert fake.sent == [list(MESSAGES)]
    kind, answered, latency = stored.calls[0]
    assert (kind, answered.reply.text, answered.assessment.flags, latency) == ("answer", "Cancellation [1].", (), 840)


class FailingAfterOnePiece:
    def stream(self, messages: object) -> ReplyStream:
        return ReplyStream(self._events())

    def _events(self) -> Iterator[Mapping[str, Any]]:
        yield {"model": "m-2506", "choices": [{"delta": {"content": "Cancel"}}]}
        raise ChatUnavailable("mistral: HTTP 503")


def test_a_failed_call_is_reported_and_recorded_with_its_error_class(stored: Stored) -> None:
    written: list[str] = []
    status = terminal.run(None, _prepared(), FailingAfterOnePiece(), None, written.append, _clock(1.0, 1.5))
    assert status == 1
    assert written == [
        "Cancel",
        "\n\n",
        "failed: ChatUnavailable — mistral: HTTP 503\n",
        "recorded as failed call 18\n",
    ]
    assert stored.calls == [("failure", "ChatUnavailable", 500)]


# The command


@pytest.fixture
def no_model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    loaded: list[str] = []
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # `ask.main` sets it; monkeypatch restores the process environment
    monkeypatch.setattr(embed, "load_query_encoder", lambda: loaded.append("loaded"))
    return loaded


def test_ask_answer_without_a_code_revision_stops_before_loading_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, no_model: list[str]
) -> None:
    monkeypatch.delenv("LANDRELEASE_CODE_REVISION", raising=False)
    assert ask.main(["What is cancellation?", "--lang", "en", "--answer"]) == 2
    assert "LANDRELEASE_CODE_REVISION" in capsys.readouterr().err
    assert no_model == []


def test_ask_answer_without_a_model_stops_before_loading_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, no_model: list[str]
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert ask.main(["What is cancellation?", "--lang", "en", "--answer", "--code-revision", "abc1234"]) == 2
    assert "LLM_MODEL" in capsys.readouterr().err
    assert no_model == []


@pytest.mark.parametrize(
    "extra",
    [["--answer", "--method", "dense"], ["--answer", "--k", "5"], ["--code-revision", "abc1234"]],
)
def test_options_that_do_not_go_together_are_refused(extra: list[str], no_model: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        ask.main(["What is cancellation?", "--lang", "en", *extra])
    assert excinfo.value.code == 2
    assert no_model == []


# Against the test database


@pytest.fixture
def corpus(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        conn.execute("INSERT INTO ontology.scheme (id, title) VALUES ('vocab-document-type', 'Document type')")
        conn.execute(
            "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth) VALUES "
            "('vocab-document-type:report', 'vocab-document-type', 'document', 'report', '{report}', 1)"
        )
        conn.execute(
            "INSERT INTO rag.document (sha256, source_uri, title, doc_type, lang, sensitivity, parser, parser_version) "
            "VALUES ('p1', 'test://p1', 'Title p1', 'vocab-document-type:report', 'en', 'public', 'manual', '0')"
        )
        for seq in (1, 2):
            conn.execute(
                "INSERT INTO rag.chunk (document_id, seq, lang, heading_path, content, content_norm) "
                "VALUES (1, %s, 'en', '{H}', 'text', 'text')",
                [seq],
            )
    return empty_database_url


@pytest.mark.db
def test_the_run_records_the_answer_it_reports(corpus: str, tmp_path: Path) -> None:
    environ = {"LLM_BASE_URL": "https://api.mistral.ai/v1", "LLM_MODEL": "m-2506", "MISTRAL_API_KEY": "sk-FAKE-t"}
    settings = ChatSettings.from_environment(environ, tmp_path / ".env")
    defaults = {"sensitivity": ["public"], "depth": 50, "rrf_k": 60, "fused_depth": 50, "embedding_model_id": 1}
    rules = {"sources_k": 10, "external_sensitivity": ["public"], "languages": {}}
    context = record.call_context(settings, defaults, rules, [], "abc1234-dirty")
    written: list[str] = []
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        status = terminal.run(
            conn, _prepared(), FakeChatModel(["Cancellation [1]."]), context, written.append, _clock(0.0, 0.25)
        )
        rows = conn.execute("SELECT id, answer_text, code_revision, latency_ms FROM rag.answer").fetchall()
    assert status == 0
    assert rows == [(1, "Cancellation [1].", "abc1234-dirty", 250)]
    assert written[-1] == "recorded as answer 1\n"
