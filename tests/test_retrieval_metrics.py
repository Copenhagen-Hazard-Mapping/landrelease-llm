# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Retrieval metrics with `ranx` on a synthetic graded set (P4, Q4, owner, 2026-10-05). No database.

Question 1 has chunk 11 graded 2, chunk 13 graded 1 and chunk 12 graded 0; its ranking puts 12 first, 11
second and 13 seventh. Question 2 has chunk 21 graded 1, ranked first. The expected values are computed by
hand below.
"""

import math
import os
import tempfile
from pathlib import Path

import pytest

from landrelease_llm.retrieval.metrics import prepare_environment, score_rankings, unjudged_share

METRICS = ["recall@5", "recall@10", "ndcg@10", "mrr@10"]
QRELS = {1: {11: 2, 12: 0, 13: 1}, 2: {21: 1}}
RANKINGS = {1: [12, 11, 31, 32, 33, 34, 13], 2: [21, 22]}
# DCG with linear gains, rel / log2(rank + 1): question 1 has 2 at rank 2 and 1 at rank 7; ideal 2, then 1.
NDCG_1 = (2 / math.log2(3) + 1 / math.log2(8)) / (2 / math.log2(2) + 1 / math.log2(3))


def test_the_metrics_equal_hand_computed_values_per_question_and_in_the_mean() -> None:
    scores = score_rankings(QRELS, RANKINGS, METRICS, relevant_grade=1)

    assert scores["per_query"][1] == pytest.approx(
        {"recall@5": 0.5, "recall@10": 1.0, "ndcg@10": NDCG_1, "mrr@10": 0.5}
    )
    assert scores["per_query"][2] == pytest.approx({"recall@5": 1.0, "recall@10": 1.0, "ndcg@10": 1.0, "mrr@10": 1.0})
    assert scores["mean"] == pytest.approx(
        {"recall@5": 0.75, "recall@10": 1.0, "ndcg@10": (NDCG_1 + 1) / 2, "mrr@10": 0.75}
    )


def test_a_chunk_graded_0_is_judged_but_not_relevant() -> None:
    """Chunk 12, graded 0, is first for question 1; the first relevant chunk is second, so MRR is 1/2."""
    assert score_rankings(QRELS, RANKINGS, ["mrr@10"], relevant_grade=1)["per_query"][1] == {"mrr@10": 0.5}


def test_the_order_of_the_ranking_decides_not_a_score() -> None:
    reordered = {1: [13, 11, 12], 2: [21]}

    assert score_rankings(QRELS, reordered, ["mrr@10"], relevant_grade=1)["per_query"][1] == {"mrr@10": 1.0}


def test_a_higher_relevant_grade_counts_only_chunks_graded_at_least_that() -> None:
    """At grade 2 only chunk 11 is relevant for question 1: recall@5 is 1, MRR 1/2."""
    scores = score_rankings(QRELS, RANKINGS, ["recall@5", "mrr@10"], relevant_grade=2)["per_query"][1]

    assert scores == pytest.approx({"recall@5": 1.0, "mrr@10": 0.5})


def test_a_question_without_any_hit_scores_0() -> None:
    scores = score_rankings(QRELS, {1: RANKINGS[1], 2: []}, METRICS, relevant_grade=1)

    assert scores["per_query"][2] == {"recall@5": 0.0, "recall@10": 0.0, "ndcg@10": 0.0, "mrr@10": 0.0}
    assert scores["mean"]["mrr@10"] == pytest.approx(0.25)


def test_the_unjudged_share_counts_retrieved_chunks_without_a_grade_in_the_top_k() -> None:
    """Top 10: question 1 retrieves 7, 4 unjudged; question 2 retrieves 2, 1 unjudged — 5 of 9. Top 2: 1 of 4."""
    assert unjudged_share(QRELS, RANKINGS, 10) == pytest.approx(5 / 9)
    assert unjudged_share(QRELS, RANKINGS, 2) == pytest.approx(1 / 4)
    assert unjudged_share(QRELS, {1: [], 2: []}, 10) == 0.0


def test_before_ranx_is_imported_its_caches_go_to_the_temporary_directory_and_no_font_scan_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner, 2026-10-05: matplotlib need not call `fc-list`; a value already set is kept. No import, no scan."""
    for key in ("IR_DATASETS_HOME", "MPLCONFIGDIR", "MPL_IGNORE_SYSTEM_FONTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MPLCONFIGDIR", "/somewhere/the/owner/chose")

    prepare_environment()

    scratch = Path(tempfile.gettempdir())
    assert os.environ["IR_DATASETS_HOME"] == str(scratch / "ir_datasets")
    assert os.environ["MPLCONFIGDIR"] == "/somewhere/the/owner/chose"
    assert os.environ["MPL_IGNORE_SYSTEM_FONTS"] == "1"
