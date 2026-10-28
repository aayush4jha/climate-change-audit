"""Phase 4 benchmark: claim_type on climatebert/netzero_reduction_data.

The dataset labels each text none / net-zero / reduction. Our extractor's
claim_type is mapped onto those labels:

    any claim with claim_type net_zero                -> net-zero
    else any claim with pct_reduction or intensity    -> reduction
    else (no claim, or only renewable_share /
          offset_based / generic)                     -> none

Reported:
  macro_f1_3class          over none / net-zero / reduction
  macro_f1_nz_vs_red       the plan's metric: net-zero vs reduction, on items
                           whose gold label is one of the two
  confusion matrix, per-class F1, extractor failures

The dataset has a single split, so a fixed stratified sample (seeded) is drawn
and its row ids are written into the results file; the same ids are reused
for every model compared. Calls run in parallel threads to keep wall-clock
time reasonable on hosted backends.

Confound: the data includes governments' targets ("Australia reaffirms ...
net zero by 2050"), while the extractor is instructed to extract claims made
by a company about itself. Errors on such items are reported, not hidden.

    python -m eval.claims_netzero --n-per-class 50 --workers 4
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

LABELS = ["none", "net-zero", "reduction"]


def to_label(claim_types: List[str]) -> str:
    """Map extracted claim types onto the dataset's three labels (see module doc)."""
    if "net_zero" in claim_types:
        return "net-zero"
    if any(t in ("pct_reduction", "intensity") for t in claim_types):
        return "reduction"
    return "none"


def macro_f1(pairs: np.ndarray, labels: List[str]) -> float:
    """Unweighted mean F1 over `labels`; rows are (gold, pred) strings."""
    scores = []
    for lab in labels:
        tp = float(((pairs[:, 0] == lab) & (pairs[:, 1] == lab)).sum())
        fp = float(((pairs[:, 0] != lab) & (pairs[:, 1] == lab)).sum())
        fn = float(((pairs[:, 0] == lab) & (pairs[:, 1] != lab)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(scores))


def stratified_sample(rows: List[dict], n_per_class: int, seed: int) -> List[int]:
    """Row indices: up to n_per_class per label, fixed by seed."""
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_label.setdefault(r["target"], []).append(i)
    picked: List[int] = []
    for lab in sorted(by_label):
        idx = by_label[lab][:]
        rng.shuffle(idx)
        picked.extend(idx[:n_per_class])
    return sorted(picked)


def classify(text: str) -> dict:
    """Run the production extractor on one text, treated as a single chunk."""
    from src.chunker import Chunk
    from src.claims.detect import Candidate
    from src.claims.extract import ExtractionStats, extract_claims

    chunk = Chunk(chunk_id=0, page=0, text=text, doc_id="eval")
    stats = ExtractionStats()
    claims = extract_claims([Candidate(text.strip(), 1.0, "eval", 0, 0)], {("eval", 0): chunk}, stats=stats)
    types = [c.claim_type for c in claims]
    return {"pred": to_label(types), "claim_types": types,
            "failed": stats.invalid_json > 0, "span_rejected": stats.span_rejected}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="climatebert/netzero_reduction_data")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    from datasets import load_dataset
    from src import llm

    seed = set_seeds(args.seed)
    rows = list(load_dataset(args.dataset, revision=args.revision)["train"])
    ids = stratified_sample(rows, args.n_per_class, seed)
    print(f"{len(ids)} items: {dict(Counter(rows[i]['target'] for i in ids))}  model={llm.active_model()}")

    def run(i):
        out = classify(rows[i]["text"])
        return {"row": i, "gold": rows[i]["target"], **out, "text": rows[i]["text"][:300]}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        per_item = []
        for n, item in enumerate(pool.map(run, ids), 1):
            per_item.append(item)
            if n % 10 == 0:
                print(f"  {n}/{len(ids)}", flush=True)

    pairs = np.array([[r["gold"], r["pred"]] for r in per_item])
    two = pairs[np.isin(pairs[:, 0], ["net-zero", "reduction"])]
    metrics = {}
    for name, arr, labs in (("macro_f1_3class", pairs, LABELS), ("macro_f1_nz_vs_red", two, ["net-zero", "reduction"])):
        point, low, high = bootstrap_ci(arr, metric=lambda a, labs=labs: macro_f1(a, labs))
        metrics[name] = {"value": point, "ci95": [low, high], "n": len(arr)}
    metrics["per_class_f1"] = {lab: macro_f1(pairs, [lab]) for lab in LABELS}
    metrics["confusion"] = {g: {p: int(((pairs[:, 0] == g) & (pairs[:, 1] == p)).sum()) for p in LABELS} for g in LABELS}
    metrics["extractor_failures"] = sum(r["failed"] for r in per_item)

    path = write_results("claims_netzero", metrics=metrics,
                         config={"dataset": args.dataset, "revision": args.revision, "n_per_class": args.n_per_class,
                                 "sample_rows": ids, "label_mapping": "see eval/claims_netzero.py:to_label"},
                         n=len(per_item), split="train-sample", seed=seed, per_item=per_item)
    print(json.dumps({k: metrics[k] for k in ("macro_f1_3class", "macro_f1_nz_vs_red", "confusion")}, indent=1))
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
