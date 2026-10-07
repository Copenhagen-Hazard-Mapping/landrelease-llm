# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""BM25 and dense search with metadata filters inside each query (P4, owner, 2026-10-05).

BM25 needs the query's language, which names its index; dense search does not, so an English question can
find chunks of any language. Tests marked `db` use the test database at the head revision and a synthetic
corpus: four documents, six chunks named in `heading_path`, hand-made unit vectors.
"""

import dataclasses
import math

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.retrieval.search import Filters, bm25_index, bm25_search, dense_search, filter_conditions

PUBLIC_INTERNAL = ("public", "internal")
DOCUMENT_TYPES = (
    "INSERT INTO ontology.scheme (id, title) VALUES ('vocab-document-type', 'Document type')",
    (
        "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth) VALUES "
        "('vocab-document-type:report', 'vocab-document-type', 'document', 'report', '{report}', 1), "
        "('vocab-document-type:glossary', 'vocab-document-type', 'document', 'glossary', '{glossary}', 1)"
    ),
)
# (sha, document type, language, country, sensitivity)
DOCUMENTS = [
    ("d1", "report", "en", "IQ", "public"),
    ("d2", "glossary", "en", None, "internal"),
    ("d3", "report", "en", "IQ", "restricted"),
    ("d4", "report", "ar", "IQ", "public"),
]
# (name, document, content, model-1 vector as {axis: weight})
CHUNKS = [
    ("c1", 1, "Minefield markers near the village road.", {0: 1.0}),
    ("c2", 1, "Anti-personnel mines were found in the minefield.", {0: 0.8, 1: 0.6}),
    ("c3", 1, "The weather was dry in spring.", {2: 1.0}),
    ("c4", 2, "Minefield: an area containing mines.", {0: 0.6, 1: 0.8}),
    ("c5", 3, "Minefield records of the restricted survey.", {0: 1.0}),
    ("c6", 4, "حقل ألغام قرب الطريق", {0: 0.9, 1: math.sqrt(0.19)}),
]


def vector(weights: dict[int, float]) -> list[float]:
    values = [0.0] * 1024
    for axis, weight in weights.items():
        values[axis] = weight
    return values


def _literal(weights: dict[int, float]) -> str:
    return "[" + ",".join(repr(x) for x in vector(weights)) + "]"


def _seed(conn: psycopg.Connection) -> None:
    for statement in DOCUMENT_TYPES:
        conn.execute(statement)
    for sha, kind, lang, country, sensitivity in DOCUMENTS:
        conn.execute(
            "INSERT INTO rag.document (sha256, source_uri, doc_type, lang, country, sensitivity, parser, "
            "parser_version) VALUES (%s, %s, %s, %s, %s, %s, 'manual', '0')",
            [sha, f"test://{sha}", f"vocab-document-type:{kind}", lang, country, sensitivity],
        )
    for seq, (name, document, content, weights) in enumerate(CHUNKS, start=1):
        lang = DOCUMENTS[document - 1][2]
        chunk_id = conn.execute(
            "INSERT INTO rag.chunk (document_id, seq, lang, heading_path, content, content_norm) "
            "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            [document, seq, lang, [name], content, content],
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO rag.chunk_embedding (chunk_id, model_id, embedding) VALUES (%s, 1, %s::vector)",
            [chunk_id, _literal(weights)],
        )


@pytest.fixture
def corpus(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        _seed(conn)
    return empty_database_url


def _names(url: str, hits: list) -> list[str]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        names = dict(conn.execute("SELECT id, heading_path[1] FROM rag.chunk").fetchall())
    return [names[hit.chunk_id] for hit in hits]


def _bm25(url: str, query: str, filters: Filters, depth: int = 10) -> list[str]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        hits = bm25_search(conn, query, filters, depth)
    assert all(hit.score > 0 for hit in hits)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    return _names(url, hits)


def _dense(url: str, weights: dict[int, float], filters: Filters, depth: int = 10, model_id: int = 1) -> list[str]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        hits = dense_search(conn, vector(weights), model_id, filters, depth)
    return _names(url, hits)


def test_the_bm25_index_is_named_by_the_language_as_rag_ensure_bm25_index_names_it() -> None:
    """The rule of `rag.ensure_bm25_index` (`migrations/versions/0002_multilingual.py:63`)."""
    assert bm25_index("en") == "chunk_bm25_en"
    assert bm25_index("pt-BR") == "chunk_bm25_pt_br"


def test_bm25_refuses_a_query_without_a_language_before_it_touches_the_database() -> None:
    with pytest.raises(ValueError, match="language"):
        bm25_search(None, "minefield", Filters(sensitivity=PUBLIC_INTERNAL), 10)


def test_filters_become_parameterised_conditions_and_only_given_ones_appear() -> None:
    conditions, params = filter_conditions(
        Filters(sensitivity=("public",), lang="en", doc_types=("vocab-document-type:report",), countries=("IQ",))
    )

    assert conditions == [
        "d.sensitivity = ANY(%(sensitivity)s)",
        "c.lang = %(lang)s",
        "d.doc_type = ANY(%(doc_types)s)",
        "d.country = ANY(%(countries)s)",
    ]
    assert params == {
        "sensitivity": ["public"],
        "lang": "en",
        "doc_types": ["vocab-document-type:report"],
        "countries": ["IQ"],
    }
    assert filter_conditions(Filters(sensitivity=("public",), document_ids=(4,))) == (
        ["d.sensitivity = ANY(%(sensitivity)s)", "c.document_id = ANY(%(document_ids)s)"],
        {"sensitivity": ["public"], "document_ids": [4]},
    )


@pytest.mark.db
def test_bm25_returns_only_matching_chunks_of_the_language_ranked_by_score(corpus: str) -> None:
    found = _bm25(corpus, "minefield", Filters(sensitivity=PUBLIC_INTERNAL, lang="en"))

    # c3 has no query term, c5 is restricted, c6 is Arabic.
    assert sorted(found) == ["c1", "c2", "c4"]


@pytest.mark.db
def test_bm25_ranks_the_chunk_with_more_query_terms_first(corpus: str) -> None:
    """Whether a more negative `<@>` score is the better match: c1 holds both query terms, c2 and c4 one each.
    Were the order reversed, c1 would come last."""
    found = _bm25(corpus, "minefield markers", Filters(sensitivity=PUBLIC_INTERNAL, lang="en"))

    assert found[0] == "c1"
    assert sorted(found[1:]) == ["c2", "c4"]


@pytest.mark.db
def test_bm25_searches_the_index_of_the_language_asked(corpus: str) -> None:
    assert _bm25(corpus, "ألغام", Filters(sensitivity=PUBLIC_INTERNAL, lang="ar")) == ["c6"]
    assert _bm25(corpus, "ألغام", Filters(sensitivity=PUBLIC_INTERNAL, lang="en")) == []


@pytest.mark.db
def test_dense_returns_the_nearest_first_across_languages_unless_one_is_asked(corpus: str) -> None:
    unfiltered = _dense(corpus, {0: 1.0}, Filters(sensitivity=PUBLIC_INTERNAL))
    english = _dense(corpus, {0: 1.0}, Filters(sensitivity=PUBLIC_INTERNAL, lang="en"))

    # Cosine with the query: c1 1.0, c6 0.9, c2 0.8, c4 0.6, c3 0; c5 (1.0) is restricted.
    assert unfiltered == ["c1", "c6", "c2", "c4", "c3"]
    assert english == ["c1", "c2", "c4", "c3"]


@pytest.mark.db
def test_dense_scores_are_cosine_similarities(corpus: str) -> None:
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        hits = dense_search(conn, vector({0: 1.0}), 1, Filters(sensitivity=PUBLIC_INTERNAL), 3)

    assert [round(hit.score, 6) for hit in hits] == [1.0, 0.9, 0.8]


@pytest.mark.db
def test_dense_searches_only_the_embeddings_of_the_model_asked(corpus: str) -> None:
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        conn.execute("INSERT INTO rag.embedding_model (id, name, dims) VALUES (2, 'test/other', 1024)")
        conn.execute(
            "INSERT INTO rag.chunk_embedding (chunk_id, model_id, embedding) "
            "SELECT id, 2, %s::vector FROM rag.chunk WHERE heading_path[1] = 'c3'",
            [_literal({0: 1.0})],
        )

    assert _dense(corpus, {0: 1.0}, Filters(sensitivity=PUBLIC_INTERNAL), model_id=2) == ["c3"]


@pytest.mark.db
def test_a_query_vector_of_another_dimension_is_refused_naming_both(corpus: str) -> None:
    with psycopg.connect(corpus, connect_timeout=5) as conn, pytest.raises(ValueError) as excinfo:
        dense_search(conn, [1.0] * 768, 1, Filters(sensitivity=PUBLIC_INTERNAL), 10)

    assert "768" in str(excinfo.value) and "1024" in str(excinfo.value)


@pytest.mark.db
@pytest.mark.parametrize(
    ("changes", "bm25", "dense"),
    [
        ({"doc_types": ("vocab-document-type:report",)}, ["c1", "c2"], ["c1", "c6", "c2", "c3"]),
        ({"document_ids": (2,)}, ["c4"], ["c4"]),
        ({"countries": ("IQ",)}, ["c1", "c2"], ["c1", "c6", "c2", "c3"]),
        ({"sensitivity": ("public",)}, ["c1", "c2"], ["c1", "c6", "c2", "c3"]),
        ({"sensitivity": ("public", "internal", "restricted")}, ["c1", "c2", "c4", "c5"], None),
    ],
)
def test_every_filter_applies_to_both_searches(corpus: str, changes: dict, bm25: list, dense: list | None) -> None:
    filters = Filters(**{"sensitivity": PUBLIC_INTERNAL, **changes})

    assert sorted(_bm25(corpus, "minefield", dataclasses.replace(filters, lang="en"))) == bm25
    if dense is not None:
        assert _dense(corpus, {0: 1.0}, filters) == dense


@pytest.mark.db
def test_a_selective_filter_still_returns_the_full_depth_through_the_indexes(corpus: str) -> None:
    """200 report chunks lie nearer the query and repeat its term; 12 glossary chunks match the filter."""
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        noise = [(1, "Minefield minefield minefield survey.", {0: 0.95, 3: math.sqrt(1 - 0.95**2)})] * 200
        target = [(2, "One minefield entry.", {0: 0.9, 4: math.sqrt(1 - 0.9**2)})] * 12
        for seq, (document, content, weights) in enumerate(noise + target, start=100):
            chunk_id = conn.execute(
                "INSERT INTO rag.chunk (document_id, seq, lang, content, content_norm) "
                "VALUES (%s, %s, 'en', %s, %s) RETURNING id",
                [document, seq, content, content],
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO rag.chunk_embedding (chunk_id, model_id, embedding) VALUES (%s, 1, %s::vector)",
                [chunk_id, _literal(weights)],
            )
    glossary = Filters(sensitivity=PUBLIC_INTERNAL, lang="en", doc_types=("vocab-document-type:glossary",))

    with psycopg.connect(corpus, connect_timeout=5) as conn:
        conn.execute("ANALYZE rag.chunk, rag.chunk_embedding")
        conn.execute("SET enable_seqscan = off")  # the index paths, where a post-filter could run empty
        lexical = bm25_search(conn, "minefield", glossary, 10)
        semantic = dense_search(conn, vector({0: 1.0}), 1, glossary, 10)

    assert (len(lexical), len(semantic)) == (10, 10)


@pytest.mark.db
def test_a_kept_hyphen_is_found_by_its_parts_but_not_by_the_joined_word(corpus: str) -> None:
    """Q2 (owner, 2026-10-06): `under-writing` is indexed as `under-writing`, `under` and `writing`; a query for
    `underwriting` matches none of them. Recorded here as the cost of a hyphen wrongly kept."""
    with psycopg.connect(corpus, connect_timeout=5) as conn:
        for seq, (name, content) in enumerate(
            [("h1", "Insurance under-writing rules."), ("h2", "Insurance underwriting rules.")], start=50
        ):
            conn.execute(
                "INSERT INTO rag.chunk (document_id, seq, lang, heading_path, content, content_norm) "
                "VALUES (1, %s, 'en', %s, %s, %s)",
                [seq, [name], content, content],
            )
    english = Filters(sensitivity=PUBLIC_INTERNAL, lang="en")

    assert _bm25(corpus, "underwriting", english) == ["h2"]
    assert _bm25(corpus, "writing", english) == ["h1"]
