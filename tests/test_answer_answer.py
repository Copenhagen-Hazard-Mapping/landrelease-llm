# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Answering: what may be sent to which provider (Q8), how a question is searched (Q3), the call and its flags.

Tests without a mark need no database and use the fake model. Tests marked `db` use the test database at the head
revision and a synthetic English-only corpus: two documents, one `public`, one `internal`; hand-made unit vectors.
"""

from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.answer import answer
from landrelease_llm.answer.answer import NotSendable, Prepared
from landrelease_llm.answer.llm import LOCAL, MISTRAL, ChatSettings, FakeChatModel, Message
from landrelease_llm.answer.prompt import Source
from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.grade import ChunkView

RULES = {
    "sources_k": 10,
    "external_sensitivity": ["public"],
    "languages": {
        "en": {"name": "English", "not_in_sources": "Not in the sources."},
        "ar": {"name": "Arabic", "not_in_sources": "ليس في المصادر."},
    },
}
DEFAULTS = {"sensitivity": ["public", "internal"]}


def _source(n: int, sensitivity: str) -> Source:
    return Source(n=n, score=0.5, view=ChunkView(100 + n, "Doc", ("H",), 1, 1, "text"), sensitivity=sensitivity)


# What may be sent (Q8): the provider's own `external`, never its host


def test_an_external_provider_may_be_sent_public_chunks_only() -> None:
    assert answer.sendable_sensitivity(MISTRAL, DEFAULTS, RULES) == ("public",)


def test_a_local_provider_may_be_sent_what_retrieval_allows() -> None:
    assert answer.sendable_sensitivity(LOCAL, DEFAULTS, RULES) == ("public", "internal")


def test_an_unnamed_loopback_server_is_sent_public_chunks_only(tmp_path: Path) -> None:
    """M-06: what listens on a loopback port is not checked, so it is not trusted with internal chunks; only a model
    named in the rules is (`ask --answer --model`, the Ask page)."""
    environ = {"LLM_BASE_URL": "http://127.0.0.1:4000/v1", "LLM_MODEL": "relay-model-1"}
    settings = ChatSettings.from_environment(environ, tmp_path / ".env")
    allowed = answer.sendable_sensitivity(settings.provider, DEFAULTS, RULES)
    assert allowed == ("public",)
    with pytest.raises(NotSendable):
        answer.check_sendable([_source(1, "internal")], allowed)


def test_a_source_not_allowed_for_the_provider_is_refused_before_sending_naming_its_chunk() -> None:
    with pytest.raises(NotSendable) as excinfo:
        answer.check_sendable([_source(1, "public"), _source(2, "internal")], ("public",))
    assert "102" in str(excinfo.value)
    assert "'internal'" in str(excinfo.value)


def test_sources_all_allowed_pass() -> None:
    assert answer.check_sendable([_source(1, "public")], ("public",)) is None


@pytest.mark.parametrize("sensitivity", [None, "", "restricted", "Public", "public "])
def test_a_missing_unknown_misspelled_or_padded_sensitivity_is_refused(sensitivity: str | None) -> None:
    """Deny by default (M-17): only an exact allowlisted value passes."""
    with pytest.raises(NotSendable):
        answer.check_sendable([_source(1, sensitivity)], ("public", "internal"))


# Each model's own allowlist (package F, owner, 2026-10-16): `prepare_with`


def _prepare_with_stubs(monkeypatch: pytest.MonkeyPatch, sources: list[Source]) -> None:
    monkeypatch.setattr(answer, "_search", lambda *args: ("rrf", [object()] * len(sources)))
    monkeypatch.setattr(answer, "_sources", lambda conn, hits: sources)


def test_an_external_provider_is_refused_an_internal_source_even_if_its_allowlist_names_internal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare_with_stubs(monkeypatch, [_source(1, "internal"), _source(2, "public")])
    with pytest.raises(NotSendable, match="101"):
        answer.prepare_with(None, "q", "en", [0.0], MISTRAL, ("public", "internal"), DEFAULTS, RULES)


def test_a_local_provider_with_internal_in_its_allowlist_is_sent_the_internal_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare_with_stubs(monkeypatch, [_source(1, "internal"), _source(2, "public")])
    prepared = answer.prepare_with(None, "q", "en", [0.0], LOCAL, ("public", "internal"), DEFAULTS, RULES)
    assert [source.sensitivity for source in prepared.sources] == ["internal", "public"]


def test_a_source_outside_the_models_allowlist_is_refused_for_a_local_provider_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare_with_stubs(monkeypatch, [_source(1, "internal")])
    with pytest.raises(NotSendable):
        answer.prepare_with(None, "q", "en", [0.0], LOCAL, ("public",), DEFAULTS, RULES)


# How a question is searched (Q3)


def test_a_question_in_a_language_the_corpus_holds_is_searched_by_rrf() -> None:
    assert answer.search_method("en", {"en"}) == "rrf"


def test_a_question_in_a_language_without_sources_is_searched_dense_only() -> None:
    assert answer.search_method("ar", {"en"}) == "dense"


# The call, with the fake model


def _prepared() -> Prepared:
    messages = (Message("system", "instructions"), Message("user", "sources and question"))
    return Prepared(
        question="What is cancellation?",
        lang="en",
        method="rrf",
        sources=(_source(1, "public"), _source(2, "public")),
        messages=messages,
        not_in_sources="Not in the sources.",
    )


def test_complete_sends_exactly_the_prepared_messages_and_assesses_the_reply() -> None:
    fake = FakeChatModel(["Cancellation [1] [7]."], model="fake-2026")
    answered = answer.complete(_prepared(), fake)
    assert fake.sent == [[Message("system", "instructions"), Message("user", "sources and question")]]
    assert answered.reply.text == "Cancellation [1] [7]."
    assert (answered.assessment.cited, answered.assessment.outside) == ((1, 7), (7,))
    assert answered.assessment.flags == ("citation_outside_set",)


def test_a_streamed_reply_is_assessed_like_a_complete_one() -> None:
    fake = FakeChatModel(["Not in the ", "sources."])
    stream = fake.stream(_prepared().messages)
    assert list(stream) == ["Not in the ", "sources."]
    answered = answer.finish(_prepared(), stream.reply)
    assert (answered.assessment.not_in_sources, answered.assessment.flags) == (True, ())


# Against the test database


def vector(weights: dict[int, float]) -> list[float]:
    values = [0.0] * 1024
    for axis, weight in weights.items():
        values[axis] = weight
    return values


# (sha, sensitivity)
DOCUMENTS = [("p1", "public"), ("i1", "internal")]
# (name, document, content, vector)
CHUNKS = [
    ("public-near", 1, "Cancellation of a suspected hazardous area [12] after a desk assessment.", {0: 0.8, 1: 0.6}),
    ("public-far", 1, "The weather was dry in spring.", {2: 1.0}),
    ("internal-nearest", 2, "Cancellation records of the internal review.", {0: 1.0}),
]


def _seed(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO ontology.scheme (id, title) VALUES ('vocab-document-type', 'Document type')")
    conn.execute(
        "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth) VALUES "
        "('vocab-document-type:report', 'vocab-document-type', 'document', 'report', '{report}', 1)"
    )
    for sha, sensitivity in DOCUMENTS:
        conn.execute(
            "INSERT INTO rag.document (sha256, source_uri, title, doc_type, lang, sensitivity, parser, parser_version) "
            "VALUES (%s, %s, %s, 'vocab-document-type:report', 'en', %s, 'manual', '0')",
            [sha, f"test://{sha}", f"Title {sha}", sensitivity],
        )
    for seq, (name, document, content, weights) in enumerate(CHUNKS, start=1):
        chunk_id = conn.execute(
            "INSERT INTO rag.chunk (document_id, seq, lang, heading_path, content, content_norm, page_from, page_to) "
            "VALUES (%s, %s, 'en', %s, %s, %s, 2, 2) RETURNING id",
            [document, seq, [name], content, content],
        ).fetchone()[0]
        literal = "[" + ",".join(repr(x) for x in vector(weights)) + "]"
        conn.execute(
            "INSERT INTO rag.chunk_embedding (chunk_id, model_id, embedding) VALUES (%s, 1, %s::vector)",
            [chunk_id, literal],
        )


@pytest.fixture
def corpus(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        _seed(conn)
    return empty_database_url


def _prepare(url: str, question: str, lang: str, provider, rules: dict = RULES) -> Prepared:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return answer.prepare(conn, question, lang, vector({0: 1.0}), provider, load_defaults(), rules)


def _names(prepared: Prepared) -> list[str]:
    return [source.view.heading_path[0] for source in prepared.sources]


@pytest.mark.db
def test_an_external_provider_never_gets_the_internal_chunk_even_when_it_is_nearest(corpus: str) -> None:
    prepared = _prepare(corpus, "cancellation", "en", MISTRAL)
    assert "internal-nearest" not in _names(prepared)
    assert {source.sensitivity for source in prepared.sources} == {"public"}
    assert "internal review" not in prepared.messages[1].content


@pytest.mark.db
def test_a_local_provider_gets_the_internal_chunk(corpus: str) -> None:
    assert "internal-nearest" in _names(_prepare(corpus, "cancellation", "en", LOCAL))


@pytest.mark.db
def test_an_english_question_is_searched_by_rrf_and_its_sources_numbered_in_rank_order(corpus: str) -> None:
    prepared = _prepare(corpus, "cancellation", "en", MISTRAL)
    assert prepared.method == "rrf"
    assert _names(prepared) == ["public-near", "public-far"]
    assert [source.n for source in prepared.sources] == [1, 2]
    assert prepared.messages[1].content.startswith(
        "Sources:\n\n[1] Title p1 | public-near | page 2\n"
        "Cancellation of a suspected hazardous area after a desk assessment.\n\n"
    )


@pytest.mark.db
def test_an_arabic_question_over_an_english_corpus_is_searched_dense_only_and_answered_in_arabic(corpus: str) -> None:
    prepared = _prepare(corpus, "ما هو الإلغاء؟", "ar", MISTRAL)
    assert prepared.method == "dense"
    assert _names(prepared) == ["public-near", "public-far"]
    assert prepared.not_in_sources == "ليس في المصادر."
    assert "Write the whole answer in Arabic, translating" in prepared.messages[0].content


@pytest.mark.db
def test_at_most_sources_k_chunks_are_sent(corpus: str) -> None:
    prepared = _prepare(corpus, "cancellation", "en", LOCAL, RULES | {"sources_k": 2})
    assert len(prepared.sources) == 2


@pytest.mark.db
def test_a_source_knows_whether_its_document_records_note_markers(corpus: str) -> None:
    """Q4 (owner, 2026-10-12): only for showing `(note n)`; what is sent drops the markers either way."""
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        conn.execute("""UPDATE rag.document SET attrs = '{"note_markers": 1}' WHERE sha256 = 'p1'""")
    prepared = _prepare(corpus, "cancellation", "en", LOCAL)
    assert {source.view.heading_path[0]: source.notes for source in prepared.sources} == {
        "internal-nearest": False,
        "public-near": True,
        "public-far": True,
    }


@pytest.mark.db
def test_the_document_types_offered_are_those_of_the_documents_the_provider_may_be_sent(corpus: str) -> None:
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        conn.execute(
            "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth) VALUES "
            "('vocab-document-type:standard', 'vocab-document-type', 'document', 'standard', '{standard}', 1)"
        )
        conn.execute("UPDATE rag.document SET doc_type = 'vocab-document-type:standard' WHERE sha256 = 'i1'")
        external = answer.document_types(conn, ["public"])
        local = answer.document_types(conn, ["public", "internal"])
    assert external == {"vocab-document-type:report": "report"}
    assert list(local.items()) == [
        ("vocab-document-type:report", "report"),
        ("vocab-document-type:standard", "standard"),
    ]


@pytest.mark.db
def test_the_documents_listed_are_those_the_provider_may_be_sent_with_their_type(corpus: str) -> None:
    """Owner, 2026-10-12 (5b): the sidebar's list, by the same rule as the document-type filter."""
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        external = answer.sendable_documents(conn, ["public"])
        local = answer.sendable_documents(conn, ["public", "internal"])
    assert external == [("Title p1", "report")]
    assert local == [("Title i1", "report"), ("Title p1", "report")]


def _prepare_with(url: str, provider, allowed: tuple[str, ...]) -> Prepared:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return answer.prepare_with(
            conn, "cancellation", "en", vector({0: 1.0}), provider, allowed, load_defaults(), RULES
        )


@pytest.mark.db
def test_with_the_models_own_allowlists_mistral_never_gets_the_nearest_internal_chunk_and_gemma_does(
    corpus: str,
) -> None:
    mistral = _prepare_with(corpus, MISTRAL, ("public",))
    assert "internal-nearest" not in _names(mistral)
    assert "internal review" not in mistral.messages[1].content
    gemma = _prepare_with(corpus, LOCAL, ("public", "internal"))
    assert _names(gemma)[0] == "internal-nearest"
    assert "internal review" in gemma.messages[1].content


@pytest.mark.db
def test_an_external_provider_given_internal_in_its_allowlist_is_refused_before_sending(corpus: str) -> None:
    with pytest.raises(NotSendable, match="'internal'"):
        _prepare_with(corpus, MISTRAL, ("public", "internal"))
