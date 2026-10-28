"""Calibration: expected calibration error and reliability diagrams.

ECE uses equal-width bins over [0, 1]: the weighted mean gap between each
bin's mean predicted probability and its observed positive rate.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


def reliability_bins(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> List[Tuple[float, float, int]]:
    """(mean predicted, observed rate, count) for each non-empty bin."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            out.append((float(p[mask].mean()), float(y[mask].mean()), int(mask.sum())))
    return out


def ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return float("nan")
    return sum(c / n * abs(conf - acc) for conf, acc, c in reliability_bins(probs, labels, n_bins))


def reliability_diagram(probs: Sequence[float], labels: Sequence[int], path: Path,
                        title: str = "Reliability", n_bins: int = 10) -> Path:
    """Write a reliability diagram PNG (predicted vs observed, bin sizes as bars)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = reliability_bins(probs, labels, n_bins)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(4.5, 5.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1, label="perfect calibration")
    ax.plot([b[0] for b in bins], [b[1] for b in bins], marker="o", color="#2a6f97", label="model")
    ax.set_ylabel("observed share vague")
    ax.set_title(f"{title}  (ECE {ece(probs, labels, n_bins):.3f})", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    axh.hist(probs, bins=n_bins, range=(0, 1), color="#2a6f97", alpha=0.6)
    axh.set_xlabel("predicted vagueness score")
    axh.set_ylabel("claims")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
