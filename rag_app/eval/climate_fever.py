"""Verifier sanity check on CLIMATE-FEVER (tdiggelm/climate_fever, test split).

General climate claims ("Global warming is driving polar bears toward
extinction"), each with five Wikipedia evidence sentences and a gold claim
label. It checks the judge + guards on a standard fact-verification task,
separately from corporate claims, so a weak verifier can be told apart from
weak corporate evidence.

Label mapping: SUPPORTS -> Supported, REFUTES -> Contradicted,
NOT_ENOUGH_INFO -> Unverifiable; DISPUTED is excluded (no single gold verdict).

The judge is called once per claim and the guards are applied offline, so the
guards-on and guards-off rows differ only in the guards. Reported: macro-F1
(3 classes) with CI, per-class F1, precision of Contradicted.

    python -m eval.climate_fever --n-per-label 40 --workers 4
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

LABELS = {0: "Supported", 1: "Contradicted", 2: "Unverifiable"}       # 3 = DISPUTED, excluded
CLASSES = ["Supported", "Contradicted", "Unverifiable"]


def f1(gold, pred, label):
    tp = sum(g == label and p == label for g, p in zip(gold, pred))
    fp = sum(g != label and p == label for g, p in zip(gold, pred))
    fn = sum(g == label and p != label for g, p in zip(gold, pred))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec and rec else 0.0}


def macro(pairs: np.ndarray) -> float:
    return float(np.mean([f1(list(pairs[:, 0]), list(pairs[:, 1]), c)["f1"] for c in CLASSES]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-label", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    from datasets import load_dataset
    from src import llm
    from src.claims.schema import Claim
    from src.verify.guards import GuardConfig, apply_guards, collect_judge_runs
    from eval.rq4_guards import cached_nli

    seed = set_seeds(args.seed)
    rows = [r for r in load_dataset("tdiggelm/climate_fever")["test"] if r["claim_label"] in LABELS]
    rng = random.Random(seed)
    sample = []
    for lab in LABELS:
        pool = [r for r in rows if r["claim_label"] == lab]
        rng.shuffle(pool)
        sample += pool[: args.n_per_label]

    def item(r):
        claim = Claim(claim_id=f"cf:{r['claim_id']}", company_id="", fiscal_year="", doc_id="climate_fever", page=0,
                      source_chunk_id=-1, verbatim_span=r["claim"], claim_type="generic", is_quantified=False,
                      is_conditional=False, relies_on_offsets=False)
        evidence = [{"evidence_id": f"report:wiki:p0:c{i}", "source_type": "report", "text": e["evidence"],
                     "url_or_citation": f"Wikipedia: {e['article']}", "date": None} for i, e in enumerate(r["evidences"])]
        return claim, {"evidence": {"report": evidence, "registry": [], "news": []}, "none_found": []}

    items = [item(r) for r in sample]
    gold = [LABELS[r["claim_label"]] for r in sample]
    print(f"{len(items)} claims {dict(Counter(gold))}; judge {llm.active_model()}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(lambda it: collect_judge_runs(it[0], it[1], None, 1, seed), items))

    nli = cached_nli()
    metrics, per_item = {}, [{"claim_id": c.claim_id, "gold": g} for (c, _), g in zip(items, gold)]
    for name, cfg in (("guards_off", GuardConfig.all_off()), ("guards_on", GuardConfig(seed=seed))):
        preds = []
        for (claim, bundle), r in zip(items, runs):
            rec = apply_guards(claim, bundle, None, r, cfg, nli)
            preds.append(rec["verdict"] if rec["verdict"] in CLASSES else "Unverifiable")   # Vague counts as no decision
        pairs = np.array(list(zip(gold, preds)))
        v, lo, hi = bootstrap_ci(pairs, metric=macro)
        metrics[name] = {"macro_f1": {"value": v, "ci95": [lo, hi]},
                         "per_class": {c: f1(gold, preds, c) for c in CLASSES},
                         "verdicts": dict(Counter(preds))}
        for row, p in zip(per_item, preds):
            row[name] = p
        print(f"  {name:<11} macro-F1 {v:.3f} [{lo:.3f}, {hi:.3f}]  Contradicted precision "
              f"{metrics[name]['per_class']['Contradicted']['precision']}")
    path = write_results("climate_fever", metrics=metrics,
                         config={"dataset": "tdiggelm/climate_fever", "n_per_label": args.n_per_label, "llm": llm.active_model(),
                                 "mapping": "SUPPORTS->Supported, REFUTES->Contradicted, NOT_ENOUGH_INFO->Unverifiable; DISPUTED excluded"},
                         n=len(items), split="test-sample", seed=seed, per_item=per_item)
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
