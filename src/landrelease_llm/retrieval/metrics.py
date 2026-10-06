# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Retrieval metrics with `ranx` (P4, Q4, owner, 2026-10-05): Recall@5, Recall@10, nDCG@10, MRR@10.

A chunk is relevant at `relevant_grade` or above; below it, a grade counts as judged but not relevant. nDCG
uses the grades as linear gains (`ranx`'s `ndcg`). `ranx` orders a run by score, so each ranking is given
scores 1 / rank: the order measured is exactly the order retrieved. A question without any hit scores 0.

`ranx` (the `eval` extra) is imported only when scoring. On import it creates `~/.ir_datasets`, and matplotlib
its cache and a font list built with `fc-list`. Before the import, unless already set: both caches go to the
temporary directory, and `MPL_IGNORE_SYSTEM_FONTS=1` spares the font scan — the evaluation draws nothing
(owner, 2026-10-05). `XDG_CACHE_HOME` is left alone: it would move the model cache too.
"""

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

NO_HIT = "-"  # stands for an empty ranking, which `ranx` cannot hold; it is never relevant


def prepare_environment() -> None:
    """Point `ranx`'s and matplotlib's caches at the temporary directory and skip the font scan, unless set."""
    scratch = Path(tempfile.gettempdir())
    os.environ.setdefault("IR_DATASETS_HOME", str(scratch / "ir_datasets"))
    os.environ.setdefault("MPLCONFIGDIR", str(scratch / "matplotlib"))
    os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")


def _ranx() -> ModuleType:
    prepare_environment()
    import ranx  # the `eval` extra; imported here only

    return ranx


def score_rankings(
    qrels: Mapping[int, Mapping[int, int]],
    rankings: Mapping[int, Sequence[int]],
    metrics: Sequence[str],
    relevant_grade: int,
) -> dict[str, Any]:
    """The metrics per question (every question of `qrels`) and their mean."""
    ranx = _ranx()
    judged = {
        str(q): {str(c): (grade if grade >= relevant_grade else 0) for c, grade in grades.items()}
        for q, grades in qrels.items()
    }
    ranked = {
        str(q): {str(c): 1 / rank for rank, c in enumerate(rankings.get(q, []), start=1)} or {NO_HIT: 1.0}
        for q in qrels
    }
    run = ranx.Run(ranked)
    ranx.evaluate(ranx.Qrels(judged), run, list(metrics))
    per_query = {q: {m: float(run.scores[m][str(q)]) for m in metrics} for q in qrels}
    mean = {m: sum(scores[m] for scores in per_query.values()) / len(per_query) for m in metrics}
    return {"mean": mean, "per_query": per_query}


def unjudged_share(qrels: Mapping[int, Mapping[int, int]], rankings: Mapping[int, Sequence[int]], k: int) -> float:
    """The share of retrieved chunks in the top `k` without a grade, over all questions; 0 if none retrieved."""
    retrieved = [(q, c) for q, ids in rankings.items() for c in ids[:k]]
    if not retrieved:
        return 0.0
    return sum(c not in qrels.get(q, {}) for q, c in retrieved) / len(retrieved)
