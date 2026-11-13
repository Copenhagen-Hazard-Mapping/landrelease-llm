# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`ask --answer`, the terminal fallback (Gate 1, VA.8): the answer streamed, its flags, the numbered sources,
recorded like the interface's answers; the code revision required (owner, 2026-10-12).

Tests without a mark need no database: the fake model, and the record functions replaced by stand-ins. The test
marked `db` records into the test database at the head revision.
"""

import contextlib
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.answer import record, terminal
from landrelease_llm.answer.answer import Prepared, finish
from landrelease_llm.answer.llm import (
    LOCAL,
    MISTRAL,
    ChatSettings,
    ChatUnavailable,
    FakeChatModel,
    Message,
    Reply,
    ReplyStream,
)
from landrelease_llm.answer.prompt import Source, load_answer_rules
from landrelease_llm.database import ConfigError
from landrelease_llm.prose import embed
from landrelease_llm.retrieval import ask
from landrelease_llm.retrieval.defaults import load_defaults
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


def test_ask_answer_without_a_model_asks_the_local_default_and_needs_no_llm_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, no_model: list[str]
) -> None:
    """M-11 (owner, 2026-11-13): the local default needs no `LLM_MODEL`; the run still stops before the embedding
    model loads when the rest of the configuration is missing (here the database URL)."""
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert ask.main(["What is cancellation?", "--lang", "en", "--answer", "--code-revision", "abc1234"]) == 2
    err = capsys.readouterr().err
    assert "LLM_MODEL" not in err and "DEV_DATABASE_URL" in err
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


# The model asked: a named entry is sent what its entry allows; without a name, the rules' default (M-11: local)

ANSWER_RULES = load_answer_rules()
GEMMA = ANSWER_RULES["models"]["gemma-local"]
#: An external entry as an operator would add it to `answer.json` (the committed rules hold none, M-11).
API_ENTRY = {"label": "Mistral Large 4 (API)", "client": "openai_compatible", "sensitivity": ["public"]}
OPERATOR_RULES = ANSWER_RULES | {"models": ANSWER_RULES["models"] | {"mistral-api": API_ENTRY}}
API_ENVIRON = {
    "LLM_BASE_URL": "https://api.mistral.ai/v1",
    "LLM_MODEL": "mistral-large-4-0",
    "MISTRAL_API_KEY": "sk-FAKE-terminal-key",
}
RELAY_ENVIRON = {"LLM_BASE_URL": "http://127.0.0.1:4000/v1", "LLM_MODEL": "relay-model-1"}
DEV_URL = "postgresql://u@127.0.0.1:5433/landrelease_llm_dev"


def _choose(key: str | None, environ: Mapping[str, str], rules: Mapping[str, Any] = ANSWER_RULES) -> terminal.Chosen:
    return terminal.choose_model(key, environ, load_defaults(), rules, ["vocab-document-type:report"], "abc1234")


def test_a_named_local_entry_is_sent_what_its_entry_allows() -> None:
    chosen = _choose("gemma-local", {})
    assert (chosen.provider, chosen.allowed) == (LOCAL, tuple(GEMMA["sensitivity"]))
    context = chosen.context
    assert (context.provider, context.base_url_host, context.model_requested) == ("local", "127.0.0.1", GEMMA["name"])
    assert context.retrieval["sensitivity"] == GEMMA["sensitivity"]
    assert "internal" in chosen.allowed


def test_a_named_local_entry_takes_nothing_from_llm_base_url_or_llm_model() -> None:
    chosen = _choose("gemma-local", RELAY_ENVIRON | API_ENVIRON)
    context = chosen.context
    assert (context.base_url_host, context.model_requested) == ("127.0.0.1", GEMMA["name"])
    assert chosen.allowed == tuple(GEMMA["sensitivity"])


def test_a_named_api_entry_is_sent_public_chunks_only_and_only_over_the_mistral_api() -> None:
    chosen = _choose("mistral-api", API_ENVIRON, OPERATOR_RULES)
    assert (chosen.provider, chosen.allowed) == (MISTRAL, ("public",))
    assert chosen.context.retrieval["sensitivity"] == ["public"]
    with pytest.raises(ConfigError, match="not the Mistral API"):
        _choose("mistral-api", API_ENVIRON | {"LLM_BASE_URL": RELAY_ENVIRON["LLM_BASE_URL"]}, OPERATOR_RULES)


def test_the_committed_rules_name_no_api_entry() -> None:
    with pytest.raises(ConfigError, match="'mistral-api' is not one of the models"):
        _choose("mistral-api", API_ENVIRON)


def test_an_unknown_model_key_is_refused_naming_the_known_ones() -> None:
    with pytest.raises(ConfigError) as excinfo:
        _choose("other-model", API_ENVIRON)
    assert all(name in str(excinfo.value) for name in ("'other-model'", "gemma-local"))


@pytest.mark.parametrize("environ", [{}, API_ENVIRON, RELAY_ENVIRON], ids=["nothing", "mistral", "relay"])
def test_without_a_model_key_the_rules_default_is_asked_whatever_the_environment_names(environ: dict) -> None:
    """Owner, 2026-11-13 (M-11): `LLM_BASE_URL`, `LLM_MODEL` and a key in the environment no longer choose the model;
    only an entry of `answer.json` does, and the committed default is the local one."""
    chosen = _choose(None, environ)
    assert (chosen.provider, chosen.allowed) == (LOCAL, tuple(GEMMA["sensitivity"]))
    assert (chosen.context.base_url_host, chosen.context.model_requested) == ("127.0.0.1", GEMMA["name"])


def test_ask_answer_hands_the_model_key_to_the_terminal(monkeypatch: pytest.MonkeyPatch, no_model: list[str]) -> None:
    seen: list[tuple] = []
    monkeypatch.setattr(terminal, "main", lambda *arguments: seen.append(arguments) or 0)
    argv = ["What is cancellation?", "--lang", "en", "--answer", "--model", "gemma-local", "--code-revision", "abc1234"]
    assert ask.main(argv) == 0
    assert seen == [("What is cancellation?", "en", [], "abc1234", "gemma-local")]


def test_a_model_key_without_answer_is_refused(no_model: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        ask.main(["What is cancellation?", "--lang", "en", "--model", "gemma-local"])
    assert excinfo.value.code == 2


def test_with_a_named_local_model_the_digest_is_checked_and_internal_chunks_are_retrieved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    class Local:
        """Stands in for `OllamaAnswerModel`: no request."""

        def __init__(self, settings: Any) -> None:
            calls["model"] = settings.model

        def identify(self) -> None:
            calls["identified"] = True

        def needs_warm_up(self) -> bool:
            return False

        def close(self) -> None:
            calls["closed"] = True

    def prepare_with(conn: Any, question: str, lang: str, vector: Any, provider: Any, allowed: Any, *rest: Any) -> Any:
        calls["allowed"] = allowed
        return _prepared()

    monkeypatch.setattr(terminal, "OllamaAnswerModel", Local)
    monkeypatch.setattr(terminal, "read_env_file", lambda: {"DEV_DATABASE_URL": DEV_URL})
    monkeypatch.setattr(embed, "load_query_encoder", lambda: lambda question: [0.0])
    monkeypatch.setattr(terminal.psycopg, "connect", lambda url, connect_timeout: contextlib.nullcontext("conn"))
    monkeypatch.setattr(terminal, "prepare_with", prepare_with)
    monkeypatch.setattr(terminal, "run", lambda conn, prepared, model, context, write, clock: 0)

    assert terminal.main("What is cancellation?", "en", [], "abc1234", "gemma-local") == 0
    assert calls == {
        "model": GEMMA["name"],
        "identified": True,
        "allowed": tuple(GEMMA["sensitivity"]),
        "closed": True,
    }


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
