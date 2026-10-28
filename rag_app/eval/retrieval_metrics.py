"""Ranking metrics for the retrieval benchmark (RQ1): Recall@k, nDCG@k, MRR.

Implemented directly (a dozen lines each) rather than through ranx or
pytrec_eval so the definitions are visible next to the numbers they produce.
Each function scores one query; average per-query scores and bootstrap them
with eval.stats.bootstrap_ci.

`relevance` maps item id -> graded relevance (0 = not relevant). Binary labels
are just grades of 1.
"""
from __future__ import annotations

from math import log2
from typing import Dict, Sequence


def recall_at_k(ranked: Sequence[str], relevance: Dict[str, float], k: int) -> float:
    """Share of relevant items found in the top k (1.0 when nothing is relevant)."""
    relevant = {i for i, g in relevance.items() if g > 0}
    if not relevant:
        return 1.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def ndcg_at_k(ranked: Sequence[str], relevance: Dict[str, float], k: int) -> float:
    """Normalised DCG with gain (2^g - 1) and log2 discount."""
    def dcg(grades):
        return sum((2 ** g - 1) / log2(i + 2) for i, g in enumerate(grades))
    actual = dcg([relevance.get(i, 0.0) for i in ranked[:k]])
    ideal = dcg(sorted((g for g in relevance.values() if g > 0), reverse=True)[:k])
    return actual / ideal if ideal else 0.0


def mrr(ranked: Sequence[str], relevance: Dict[str, float], k: int = 10) -> float:
    """Reciprocal rank of the first relevant item within the top k."""
    for i, item in enumerate(ranked[:k]):
        if relevance.get(item, 0.0) > 0:
            return 1.0 / (i + 1)
    return 0.0
