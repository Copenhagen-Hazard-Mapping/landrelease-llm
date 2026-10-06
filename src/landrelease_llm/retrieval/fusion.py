# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reciprocal rank fusion (Cormack, Clarke and Büttcher, 2009; recorded in `PROVENANCE.md`).

A chunk scores the sum of 1 / (k + rank) over the ranked lists it appears in, ranks counted from 1; the
lists' own scores are not read. Equal scores are ordered by chunk ID, so the result is deterministic.
"""

from collections import defaultdict
from collections.abc import Sequence

from landrelease_llm.retrieval.search import Hit


def rrf(rankings: Sequence[Sequence[Hit]], k: int, depth: int) -> list[Hit]:
    """Fuse ranked lists by the sum of 1 / (k + rank) over the lists a chunk appears in; the top `depth`."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] += 1 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [Hit(chunk_id, score) for chunk_id, score in fused[:depth]]
