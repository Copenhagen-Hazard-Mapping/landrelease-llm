# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Embeddings: what is embedded, which chunks, and that an updated chunk loses its stale embedding.

A stand-in encoder replaces BGE-M3, so no model is loaded. Tests marked `db` use the test database at
revision 0003.
"""

import dataclasses
import os

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from test_prose_store import META, _rows, _seed_document_type, words

from landrelease_llm.prose.embed import load_model, load_query_encoder
from landrelease_llm.prose.embedding import embed_missing, embedding_text, load_embedding_settings
from landrelease_llm.prose.store import ChunkRow, chunk_rows, document_row, store_document

DIMS = 1024
# test_prose_store's fixture stores 4 chunks: sections 1 and 2 (heading only, added for F9), the governorate with
# section 3 (heading only) at its start (group 4), the entry. The counts below follow from it; the guard in the first
# test keeps them from holding on an empty store.
FIXTURE_CHUNKS = 4
EMBEDDED_SEQS = "SELECT count(*) FROM rag.chunk_embedding e JOIN rag.chunk c ON c.id = e.chunk_id"


class StandIn:
    """Records the texts it is given; returns one fixed vector per text."""

    def __init__(self, dims: int = DIMS) -> None:
        self.dims, self.texts = dims, []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return [[0.5] * self.dims for _ in texts]


def test_the_embedded_text_is_the_context_then_the_content() -> None:
    assert embedding_text("NORTH FIELD\nArea: hillside", "Findings: mines.") == (
        "NORTH FIELD\nArea: hillside\n\nFindings: mines."
    )
    assert embedding_text(None, "Findings: mines.") == "Findings: mines."


def test_the_embedding_model_is_pinned_to_the_tokenizers_revision_as_model_1() -> None:
    assert load_embedding_settings() == ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1)


def test_the_model_loads_at_the_pinned_revision_without_the_safetensors_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner's decision 2026-10-01: BAAI's pytorch_model.bin at the pinned revision; no conversion download."""
    seen = {}

    class FakeModel:
        def __init__(self, name: str, **kwargs: object) -> None:
            seen.update(name=name, conversion=os.environ.get("DISABLE_SAFETENSORS_CONVERSION"), **kwargs)

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", FakeModel)
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "0")  # restored after the test

    load_model("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")

    assert seen == {
        "name": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "conversion": "1",
    }


def test_a_query_is_encoded_by_the_pinned_model_normalised_as_the_chunks_are(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retrieval (P4) embeds a question with the chunks' model, revision and normalisation; no download."""
    seen = {}

    class FakeModel:
        def __init__(self, name: str, **kwargs: object) -> None:
            seen.update(name=name, **kwargs)

        def encode(self, texts: list[str], **kwargs: object) -> object:
            import numpy

            seen.update(texts=texts, **kwargs)
            return numpy.array([[0.6, 0.8]])

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", FakeModel)
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "0")  # restored after the test

    vector = load_query_encoder()("What is a minefield?")

    assert vector == [0.6, 0.8] and all(type(x) is float for x in vector)
    assert seen == {
        "name": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "texts": ["What is a minefield?"],
        "normalize_embeddings": True,
    }


@pytest.fixture
def stored(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "0003")
    _seed_document_type(empty_database_url)
    _restore(empty_database_url, _chunk_rows())
    return empty_database_url


def _chunk_rows() -> list[ChunkRow]:
    document, spans, chunks = _rows()
    return chunk_rows(document, chunks, spans, "en", words)


def _restore(url: str, rows: list[ChunkRow]) -> dict[str, int]:
    document, spans, _ = _rows()
    with psycopg.connect(url, connect_timeout=5) as conn:
        return store_document(conn, document_row(META, document, spans, "pdfplumber 0.11.10"), rows)


def _embed(url: str, encoder: StandIn) -> int:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return embed_missing(conn, 1, encoder, 2)


def _count(url: str, query: str) -> int:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(query).fetchone()[0]


@pytest.mark.db
def test_every_chunk_without_an_embedding_gets_one_of_1024_dimensions_from_context_and_content(stored: str) -> None:
    encoder = StandIn()

    added = _embed(stored, encoder)

    assert len(_chunk_rows()) == FIXTURE_CHUNKS  # every stored chunk, none skipped
    assert added == FIXTURE_CHUNKS  # every chunk embedded once
    assert _count(stored, "SELECT count(*) FROM rag.chunk_embedding WHERE model_id = 1") == FIXTURE_CHUNKS
    assert _count(stored, "SELECT min(vector_dims(embedding)) FROM rag.chunk_embedding") == DIMS
    entry = next(text for text in encoder.texts if "NORTH FIELD" in text)
    assert entry.startswith("NORTH FIELD\nA. Zedmoor Governorate\nArea: hillside where [PERSON-1] lived\n\nNORTH FIELD")


@pytest.mark.db
def test_a_second_embedding_run_adds_none(stored: str) -> None:
    _embed(stored, StandIn())
    encoder = StandIn()

    assert _embed(stored, encoder) == 0
    assert encoder.texts == []


@pytest.mark.db
def test_an_updated_chunk_loses_its_embedding_and_only_it_is_embedded_again(stored: str) -> None:
    _embed(stored, StandIn())
    rows = _chunk_rows()
    rows[0] = dataclasses.replace(rows[0], page_to=2)  # nothing embedded changes; the embedding still goes

    counts = _restore(stored, rows)

    assert counts["chunks_updated"] == 1
    assert _count(stored, f"{EMBEDDED_SEQS} WHERE c.seq = {rows[0].seq}") == 0
    assert _count(stored, "SELECT count(*) FROM rag.chunk_embedding") == FIXTURE_CHUNKS - 1  # only the updated one gone
    encoder = StandIn()
    assert _embed(stored, encoder) == 1
    assert len(encoder.texts) == 1


@pytest.mark.db
def test_a_chunk_that_is_gone_takes_its_embedding_with_it(stored: str) -> None:
    _embed(stored, StandIn())

    counts = _restore(stored, _chunk_rows()[:-1])

    assert counts["chunks_deleted"] == 1
    assert _count(stored, "SELECT count(*) FROM rag.chunk_embedding") == FIXTURE_CHUNKS - 1  # only the deleted one gone


@pytest.mark.db
def test_a_vector_of_the_wrong_dimension_is_refused_naming_both(stored: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        _embed(stored, StandIn(dims=768))

    assert "768" in str(excinfo.value) and "1024" in str(excinfo.value)
    assert _count(stored, "SELECT count(*) FROM rag.chunk_embedding") == 0
