# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The answer record (Q5, VA.2, VA.7): every answer and every failed call, with its sources as a snapshot.

Tests without a mark need no database. Tests marked `db` use the test database at the head revision with one
document and two chunks; the prepared answer is built by hand, the reply by the fake model.
"""

from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.answer import record
from landrelease_llm.answer.answer import Prepared, complete, finish
from landrelease_llm.answer.llm import ChatSettings, ChatTimeout, FakeChatModel, Message, Reply
from landrelease_llm.answer.prompt import Source
from landrelease_llm.retrieval.grade import ChunkView

FAKE_KEY = "sk-FAKE-recognisable-record-51d0"
DEFAULTS = {
    "sensitivity": ["public", "internal"],
    "depth": 50,
    "rrf_k": 60,
    "fused_depth": 50,
    "embedding_model_id": 1,
}
RULES = {"sources_k": 10, "external_sensitivity": ["public"], "languages": {}}


def _settings(tmp_path: Path) -> ChatSettings:
    environ = {"LLM_BASE_URL": "https://api.mistral.ai/v1", "LLM_MODEL": "m-2506", "MISTRAL_API_KEY": FAKE_KEY}
    return ChatSettings.from_environment(environ, tmp_path / ".env")


def _context(tmp_path: Path) -> record.CallContext:
    return record.call_context(_settings(tmp_path), DEFAULTS, RULES, ["vocab-document-type:report"], "abc1234")


def test_the_call_context_holds_the_host_and_the_parameters_but_never_the_key(tmp_path: Path) -> None:
    context = _context(tmp_path)
    assert context == record.CallContext(
        provider="mistral",
        base_url_host="api.mistral.ai",
        model_requested="m-2506",
        retrieval={
            "sources_k": 10,
            "depth": 50,
            "rrf_k": 60,
            "fused_depth": 50,
            "embedding_model_id": 1,
            "sensitivity": ["public"],
        },
        filters={"doc_types": ["vocab-document-type:report"]},
        code_revision="abc1234",
    )
    assert FAKE_KEY not in repr(context)


LOCAL_MODEL = record.ModelCall("local", "http://127.0.0.1:11434", "gemma4-26b:q4km", ("public", "internal"))


def test_the_context_of_a_model_chosen_on_the_page_holds_its_provider_host_model_and_allowlist() -> None:
    context = record.model_context(LOCAL_MODEL, DEFAULTS, RULES, [], "abc1234")
    assert (context.provider, context.base_url_host, context.model_requested) == (
        "local",
        "127.0.0.1",
        "gemma4-26b:q4km",
    )
    assert context.retrieval["sensitivity"] == ["public", "internal"]


def test_the_call_context_is_the_model_context_of_its_settings(tmp_path: Path) -> None:
    mistral = record.ModelCall("mistral", "https://api.mistral.ai/v1", "m-2506", ("public",))
    expected = record.model_context(mistral, DEFAULTS, RULES, ["vocab-document-type:report"], "abc1234")
    assert _context(tmp_path) == expected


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


def _prepared() -> Prepared:
    sources = (
        Source(n=1, score=0.03, view=ChunkView(2, "Title p1", ("A", "B"), 4, 5, "text"), sensitivity="public"),
        Source(n=2, score=0.02, view=ChunkView(1, "Title p1", (), None, None, "text"), sensitivity="public"),
    )
    messages = (Message("system", "instructions"), Message("user", "sources and question"))
    return Prepared("What is cancellation?", "en", "rrf", sources, messages, "Not in the sources.")


ANSWER_COLUMNS = (
    "SELECT question, lang, filters, retrieval, provider, base_url_host, model_requested, model_returned, "
    "prompt_version, answer_text, not_in_sources, citations, citations_outside, flags, prompt_tokens, "
    "completion_tokens, latency_ms, code_revision, error_class FROM rag.answer WHERE id = %s"
)
SOURCE_COLUMNS = (
    "SELECT n, rank, chunk_id, score, document_title, heading_path, page_from, page_to, sensitivity "
    "FROM rag.answer_source WHERE answer_id = %s ORDER BY n"
)
STORED_SOURCES = [
    (1, 1, 2, 0.03, "Title p1", ["A", "B"], 4, 5, "public"),
    (2, 2, 1, 0.02, "Title p1", [], None, None, "public"),
]


@pytest.mark.db
def test_an_answer_is_recorded_with_every_field_and_its_sources(corpus: str, tmp_path: Path) -> None:
    answered = complete(_prepared(), FakeChatModel(["Cancellation [1] [4]."], model="m-2506"))
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        answer_id = record.record_answer(conn, _context(tmp_path), answered, latency_ms=840)
        row = conn.execute(ANSWER_COLUMNS, [answer_id]).fetchone()
        sources = conn.execute(SOURCE_COLUMNS, [answer_id]).fetchall()
    assert row == (
        "What is cancellation?",
        "en",
        {"doc_types": ["vocab-document-type:report"]},
        {
            "method": "rrf",
            "sources_k": 10,
            "depth": 50,
            "rrf_k": 60,
            "fused_depth": 50,
            "embedding_model_id": 1,
            "sensitivity": ["public"],
        },
        "mistral",
        "api.mistral.ai",
        "m-2506",
        "m-2506",
        "2026-10-12.2",
        "Cancellation [1] [4].",
        False,
        [1, 4],
        [4],
        ["citation_outside_set"],
        0,
        0,
        840,
        "abc1234",
        None,
    )
    assert sources == STORED_SOURCES


@pytest.mark.db
def test_a_failed_call_is_recorded_with_its_error_class_and_no_message_text(corpus: str, tmp_path: Path) -> None:
    error = ChatTimeout(f"mistral: no reply within 60 s {FAKE_KEY}")
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        answer_id = record.record_failure(conn, _context(tmp_path), _prepared(), error, latency_ms=60000)
        row = conn.execute(ANSWER_COLUMNS, [answer_id]).fetchone()
        sources = conn.execute(SOURCE_COLUMNS, [answer_id]).fetchall()
    assert row[7:] == (None, "2026-10-12.2", None, None, [], [], [], None, None, 60000, "abc1234", "ChatTimeout")
    assert sources == STORED_SOURCES


@pytest.mark.db
def test_the_key_appears_in_no_recorded_column(corpus: str, tmp_path: Path) -> None:
    answered = complete(_prepared(), FakeChatModel(["Cancellation [1]."]))
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        record.record_answer(conn, _context(tmp_path), answered, latency_ms=1)
        record.record_failure(conn, _context(tmp_path), _prepared(), ChatTimeout(FAKE_KEY), latency_ms=1)
        rows = conn.execute(
            "SELECT row_to_json(a)::text FROM rag.answer a "
            "UNION ALL SELECT row_to_json(s)::text FROM rag.answer_source s"
        ).fetchall()
    assert len(rows) == 6
    assert all(FAKE_KEY not in text for (text,) in rows)


@pytest.mark.db
def test_missing_usage_is_recorded_as_missing(corpus: str, tmp_path: Path) -> None:
    reply = Reply("Cancellation [1].", "m-2506", None, None, "stop")
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        answer_id = record.record_answer(conn, _context(tmp_path), finish(_prepared(), reply), latency_ms=1)
        tokens = conn.execute("SELECT prompt_tokens, completion_tokens FROM rag.answer WHERE id = %s", [answer_id])
        assert tokens.fetchone() == (None, None)


@pytest.mark.db
def test_a_local_answer_is_recorded_with_its_provider_model_and_sensitivity(corpus: str) -> None:
    """VL.15 (package F, owner, 2026-10-16)."""
    context = record.model_context(LOCAL_MODEL, DEFAULTS, RULES, [], "abc1234")
    reply = Reply("Cancellation [1].", "gemma4-26b:q4km", 1710, 42, "stop")
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        answer_id = record.record_answer(conn, context, finish(_prepared(), reply), latency_ms=4500)
        row = conn.execute(ANSWER_COLUMNS, [answer_id]).fetchone()
        sources = conn.execute(SOURCE_COLUMNS, [answer_id]).fetchall()
    assert row[3]["sensitivity"] == ["public", "internal"]
    assert row[4:9] == ("local", "127.0.0.1", "gemma4-26b:q4km", "gemma4-26b:q4km", "2026-10-12.2")
    assert row[13:] == ([], 1710, 42, 4500, "abc1234", None)
    assert sources == STORED_SOURCES
