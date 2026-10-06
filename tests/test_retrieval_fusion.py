# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reciprocal rank fusion, the committed retrieval defaults, and the provenance of RRF. No database."""

from pathlib import Path

import pytest

from landrelease_llm.retrieval.defaults import load_defaults
from landrelease_llm.retrieval.fusion import rrf
from landrelease_llm.retrieval.search import Hit

REPO = Path(__file__).resolve().parents[1]


def _hits(*ids: int) -> list[Hit]:
    """A ranked list; the scores are deliberately unrelated to rank — RRF reads ranks only."""
    return [Hit(chunk_id, 100.0 - 7 * n) for n, chunk_id in enumerate(ids)]


def test_rrf_scores_are_the_sum_of_reciprocal_ranks_offset_by_k() -> None:
    fused = rrf([_hits(1, 2, 3), _hits(3, 4)], k=60, depth=10)

    assert [hit.chunk_id for hit in fused] == [3, 1, 2, 4]
    assert [hit.score for hit in fused] == pytest.approx([1 / 63 + 1 / 61, 1 / 61, 1 / 62, 1 / 62])


def test_a_chunk_in_both_lists_ranks_above_one_in_a_single_list_at_the_same_rank() -> None:
    assert [hit.chunk_id for hit in rrf([_hits(1), _hits(2, 1)], k=60, depth=10)] == [1, 2]


def test_equal_scores_are_ordered_by_chunk_id() -> None:
    assert [hit.chunk_id for hit in rrf([_hits(9), _hits(4)], k=60, depth=10)] == [4, 9]


def test_the_fused_list_is_cut_at_its_depth_and_an_empty_input_fuses_to_nothing() -> None:
    assert [hit.chunk_id for hit in rrf([_hits(1, 2, 3), _hits(3, 4)], k=60, depth=2)] == [3, 1]
    assert rrf([[], []], k=60, depth=10) == []


def test_k_shifts_the_weight_between_top_and_lower_ranks() -> None:
    """With k = 1, rank 1 in one list (1/2) beats ranks 4 and 3 in two lists (1/5 + 1/4); with k = 60 it does
    not (1/61 against 1/64 + 1/63). Chunks 1 and 4 tie at k = 1; the lower ID comes first."""
    rankings = [_hits(1, 10, 11, 2), _hits(4, 12, 2, 13)]

    assert [hit.chunk_id for hit in rrf(rankings, k=1, depth=1)] == [1]
    assert [hit.chunk_id for hit in rrf(rankings, k=60, depth=1)] == [2]


def test_the_committed_defaults_hold_the_values_the_owner_decided() -> None:
    """Q1, Q2 and Q4, owner, 2026-10-05; the seed is the session's choice, fixed here."""
    assert load_defaults() == {
        "methods": ["bm25", "dense", "rrf"],
        "depth": 50,
        "rrf_k": 60,
        "fused_depth": 50,
        "sensitivity": ["public", "internal"],
        "embedding_model_id": 1,
        "metrics": ["recall@5", "recall@10", "ndcg@10", "mrr@10"],
        "relevant_grade": 1,
        "pool_depth": 10,
        "shuffle_seed": 20261005,
    }


def test_provenance_records_reciprocal_rank_fusion_and_where_it_is_used() -> None:
    text = (REPO / "PROVENANCE.md").read_text(encoding="utf-8")

    assert "Reciprocal rank fusion" in text
    assert "Cormack, Clarke and Büttcher" in text and "2009" in text
    assert "src/landrelease_llm/retrieval/fusion.py" in text
