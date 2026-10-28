"""Phase 4 benchmark: claim detection on climatebert/environmental_claims.

Scores the detector (src/claims/detect.py) as a binary classifier and tunes its
threshold on the validation split only; the test split is scored once with the
tuned threshold. Precision, recall and F1 carry bootstrap 95% CIs.

    python -m eval.claims_envclaims                       # tune on validation, score test
    python -m eval.claims_envclaims --threshold 0.5       # fixed threshold, skip tuning

Column and split names are arguments because dataset revisions rename them;
check the dataset card before the first run and record the revision.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Tuple

import numpy as np

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci


def prf(pairs: np.ndarray) -> Tuple[float, float, float]:
    """(precision, recall, F1) from rows of (gold, pred) in {0, 1}."""
    gold, pred = pairs[:, 0], pairs[:, 1]
    tp = float(((gold == 1) & (pred == 1)).sum())
    p = tp / pred.sum() if pred.sum() else 0.0
    r = tp / gold.sum() if gold.sum() else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def best_threshold(gold: List[int], scores: List[float]) -> float:
    """Threshold maximising F1 over the observed scores."""
    g = np.asarray(gold)
    best, best_f = 0.5, -1.0
    for t in sorted(set(round(s, 4) for s in scores)):
        f = prf(np.stack([g, (np.asarray(scores) >= t).astype(int)], axis=1))[2]
        if f > best_f:
            best, best_f = t, f
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="climatebert/environmental_claims")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--dev-split", default="validation")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    from datasets import load_dataset
    from src.claims import detect

    seed = set_seeds()
    ds = load_dataset(args.dataset, revision=args.revision)
    score = detect._default_scorer()

    threshold = args.threshold
    if threshold is None:
        dev = ds[args.dev_split]
        threshold = best_threshold(list(dev[args.label_col]), score(list(dev[args.text_col])))
        print(f"tuned threshold on {args.dev_split}: {threshold}")

    test = ds[args.test_split]
    gold = list(test[args.label_col])
    scores = score(list(test[args.text_col]))
    pairs = np.stack([np.asarray(gold), (np.asarray(scores) >= threshold).astype(int)], axis=1)

    metrics = {}
    for i, name in enumerate(("precision", "recall", "f1")):
        point, low, high = bootstrap_ci(pairs, metric=lambda a, i=i: prf(a)[i])
        metrics[name] = {"value": point, "ci95": [low, high]}
    metrics["threshold"] = threshold

    path = write_results("claims_envclaims", metrics=metrics,
                         config={"dataset": args.dataset, "revision": args.revision,
                                 "detector": detect.DETECTOR_MODEL, "tuned_on": None if args.threshold else args.dev_split},
                         n=len(gold), split=args.test_split, seed=seed)
    print(f"P {metrics['precision']['value']:.3f}  R {metrics['recall']['value']:.3f}  "
          f"F1 {metrics['f1']['value']:.3f}  → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
