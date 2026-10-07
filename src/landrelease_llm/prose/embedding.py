# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Embed every chunk that has no embedding for a model.

The ingestion deletes the embeddings of the chunks it updates, so "no embedding" covers new and changed chunks alike.
For a document whose `attrs` record note markers, the embedded content drops them (A5, Q5); the stored context has
none already.
"""

import json
from collections.abc import Callable, Sequence
from importlib import resources

import psycopg

from landrelease_llm.prose.markers import without_markers

Encoder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def embedding_text(context: str | None, content: str) -> str:
    """The text a chunk is embedded as: its context, a blank line, its content."""
    return f"{context}\n\n{content}" if context else content


def load_embedding_settings() -> tuple[str, str, int]:
    """The embedding model, its pinned revision, and its id in `rag.embedding_model`."""
    raw = resources.files("landrelease_llm.prose").joinpath("rules", "documents.json").read_text(encoding="utf-8")
    rules = json.loads(raw)["embedding"]
    return rules["model"], rules["revision"], rules["model_id"]


def embed_missing(conn: psycopg.Connection, model_id: int, encode: Encoder, batch_size: int) -> int:
    """Embed every chunk without an embedding for `model_id`, `batch_size` at a time; return how many.

    Each batch is committed on its own, so an interrupted run leaves only whole batches and the next run resumes.
    A vector whose dimension differs from the model's in `rag.embedding_model` is refused before its batch is written.
    """
    dims = conn.execute("SELECT dims FROM rag.embedding_model WHERE id = %s", [model_id]).fetchone()[0]
    missing = conn.execute(
        "SELECT c.id, c.context, c.content, d.attrs ? 'note_markers' FROM rag.chunk c"
        " JOIN rag.document d ON d.id = c.document_id WHERE NOT EXISTS"
        " (SELECT 1 FROM rag.chunk_embedding e WHERE e.chunk_id = c.id AND e.model_id = %s) ORDER BY c.id",
        [model_id],
    ).fetchall()
    conn.commit()
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        texts = [
            embedding_text(context, without_markers(content) if marked else content)
            for _, context, content, marked in batch
        ]
        vectors = encode(texts)
        literals = [_vector_literal(vector, dims) for vector in vectors]
        with conn.transaction():
            for (chunk_id, *_), literal in zip(batch, literals, strict=True):
                conn.execute(
                    "INSERT INTO rag.chunk_embedding (chunk_id, model_id, embedding) VALUES (%s, %s, %s::vector)",
                    [chunk_id, model_id, literal],
                )
    return len(missing)


def _vector_literal(vector: Sequence[float], dims: int) -> str:
    if len(vector) != dims:
        raise ValueError(f"the encoder gave {len(vector)} dimensions; the model is registered with {dims}")
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"
