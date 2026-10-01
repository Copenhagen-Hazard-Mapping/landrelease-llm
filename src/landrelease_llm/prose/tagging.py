# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Lexical tagging of chunks with the ontology's taggable labels (`use_for_tagging`).

The content is normalised as the labels are (`ontology.parse.normalise`); a label matches as a whole word; a
concept's score is the number of matches of all its taggable labels, each label counted on its own.
`tag_chunks` recomputes every chunk's lexical tags and writes only the differences; tags of other methods are
never touched. Known limit: no plural or inflected forms (`minefields` does not tag `minefield`), no stemming.
"""

import re
from collections.abc import Iterable, Mapping, Sequence

import psycopg

from landrelease_llm.ontology.parse import normalise

METHOD = "lexical"
Tag = tuple[int, str]  # (chunk ID, concept ID)
TAGGABLE_LABELS = (
    "SELECT id, concept_id, label_norm FROM ontology.concept_label WHERE use_for_tagging"
    " ORDER BY concept_id, label_norm, id"
)
CHUNKS = "SELECT id, content_norm FROM rag.chunk ORDER BY id"


def compile_labels(labels: Sequence[tuple[str, str]]) -> list[tuple[str, re.Pattern[str]]]:
    """One whole-word pattern per (concept ID, normalised label)."""
    return [(concept, re.compile(rf"(?<!\w){re.escape(label)}(?!\w)")) for concept, label in labels]


def lexical_scores(content: str, patterns: Sequence[tuple[str, re.Pattern[str]]]) -> dict[str, int]:
    """Per concept, the whole-word matches of its labels in the normalised content; no entry without a match."""
    text, scores = normalise(content), {}
    for concept, pattern in patterns:
        found = len(pattern.findall(text))
        if found:
            scores[concept] = scores.get(concept, 0) + found
    return scores


def chunks_per_label(contents: Iterable[str], patterns: Sequence[tuple[str, re.Pattern[str]]]) -> list[int]:
    """Per pattern, in order, how many of the contents it matches at least once."""
    counts = [0] * len(patterns)
    for content in contents:
        text = normalise(content)
        for i, (_, pattern) in enumerate(patterns):
            counts[i] += pattern.search(text) is not None
    return counts


def frequent_labels(conn: psycopg.Connection, more_than: int) -> list[tuple[int, str, int]]:
    """Taggable labels matching more than `more_than` chunks: (label ID, concept ID, chunks), most chunks first."""
    labels = conn.execute(TAGGABLE_LABELS).fetchall()
    contents = [content_norm for _, content_norm in conn.execute(CHUNKS)]
    counts = chunks_per_label(contents, compile_labels([(concept, norm) for _, concept, norm in labels]))
    frequent = [
        (label_id, concept, n) for (label_id, concept, _), n in zip(labels, counts, strict=True) if n > more_than
    ]
    return sorted(frequent, key=lambda row: (-row[2], row[1], row[0]))


def tag_chunks(conn: psycopg.Connection) -> dict[str, int]:
    """Bring every chunk's lexical tags in line with the taggable labels in one transaction; return the changes."""
    with conn.transaction():
        return _write(conn, _wanted(conn))


def _wanted(conn: psycopg.Connection) -> dict[Tag, int]:
    patterns = compile_labels([(concept, norm) for _, concept, norm in conn.execute(TAGGABLE_LABELS)])
    wanted = {}
    for chunk_id, content_norm in conn.execute(CHUNKS):
        for concept, score in lexical_scores(content_norm, patterns).items():
            wanted[chunk_id, concept] = score
    return wanted


def _write(conn: psycopg.Connection, wanted: Mapping[Tag, int]) -> dict[str, int]:
    have = {
        (chunk_id, concept): score
        for chunk_id, concept, score in conn.execute(
            "SELECT chunk_id, concept_id, score FROM rag.chunk_concept WHERE method = %s", [METHOD]
        )
    }
    inserts = [(c, k, METHOD, s) for (c, k), s in wanted.items() if (c, k) not in have]
    updates = [(s, c, k, METHOD) for (c, k), s in wanted.items() if (c, k) in have and have[c, k] != s]
    deletes = [(c, k, METHOD) for c, k in have if (c, k) not in wanted]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO rag.chunk_concept (chunk_id, concept_id, method, score) VALUES (%s, %s, %s, %s)", inserts
        )
        cur.executemany(
            "UPDATE rag.chunk_concept SET score = %s WHERE chunk_id = %s AND concept_id = %s AND method = %s", updates
        )
        cur.executemany(
            "DELETE FROM rag.chunk_concept WHERE chunk_id = %s AND concept_id = %s AND method = %s", deletes
        )
    return {"tags_inserted": len(inserts), "tags_updated": len(updates), "tags_deleted": len(deletes)}
