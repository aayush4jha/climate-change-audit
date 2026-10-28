"""Statistics used for every headline number (Part E.2 of the plan).

  bootstrap_ci   percentile bootstrap CI for any metric over per-item scores
  paired_bootstrap   p-value that system A beats system B on the same items
  mcnemar        exact McNemar test on paired binary outcomes

Plain numpy and the standard library only, so a reviewer can rerun them without
installing scipy or statsmodels.
"""
from __future__ import annotations

from math import comb
from typing import Callable, Sequence, Tuple

import numpy as np


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values))


def bootstrap_ci(
    items: Sequence,
    metric: Callable[[np.ndarray], float] = _mean,
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> Tuple[float, float, float]:
    """Return (point_estimate, low, high) for `metric` over `items`.

    `items` is resampled with replacement, so a metric that needs gold and
    prediction together (macro-F1) should receive rows of (gold, pred) pairs.
    """
    arr = np.asarray(items)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = metric(arr)
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        stats[i] = metric(arr[rng.integers(0, len(arr), len(arr))])
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 13,
) -> float:
    """One-sided p-value for mean(A) > mean(B) on the same items."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired_bootstrap needs scores for the same items")
    rng = np.random.default_rng(seed)
    diffs = a - b
    observed = diffs.mean()
    centred = diffs - observed
    count = 0
    for _ in range(n_resamples):
        sample = centred[rng.integers(0, len(diffs), len(diffs))]
        if sample.mean() >= observed:
            count += 1
    return (count + 1) / (n_resamples + 1)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> Tuple[int, int, float]:
    """Exact two-sided McNemar test. Returns (b, c, p_value).

    b = items A got right and B got wrong; c = the reverse. Only discordant
    pairs carry information, so ties are ignored.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("mcnemar needs outcomes for the same items")
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)
