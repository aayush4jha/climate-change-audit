"""RQ4: do layered hallucination controls improve faithfulness, and at what cost in coverage?

The judge is called ONCE per claim (3 runs, so self-consistency can be tested)
and every guard configuration is applied offline to those same outputs
(guards.apply_guards is deterministic given them; NLI scores are cached). So
configurations differ only in the guards, never in sampling luck.

Configurations
  none            every guard off
  all             id whitelist + verbatim quotes + NLI
  all-id / all-span / all-nli    one guard removed at a time
  all+consistency3               plus self-consistency over 3 shuffled runs
  all+restate                    plus control 12: no restatement-only verdicts
  all+arith+restate              plus control 5a: arithmetic-verified sentences pass NLI
Judge runs are saved to results/rq4_runs/ and reused, so a new guard costs no judge calls.
Plus the risk-coverage curve of `all`: answer only decisive verdicts
(Supported / Contradicted) with confidence >= t, for t from 0 to 1.

Per configuration: macro-F1, accusation precision (share of Contradicted
verdicts that are correct — the false-accusation cost the plan cares about),
coverage (share of claims given a decisive verdict), and demotions per guard.

Datasets
  emerald   geoka/EmeraldData, the same seeded sample as eval.verdicts_emerald,
            evidence = SBTi + collected news headlines; gold greenwashing /
            not_greenwashing (a decisive verdict is correct when Contradicted
            meets greenwashing or Supported meets not_greenwashing)
  brsr      an adjudicated gold sheet (eval.annotation format) with the
            pipeline's evidence bundles; gold = the four verdicts

    python -m eval.rq4_guards emerald --n-per-label 50 --workers 4
    python -m eval.rq4_guards brsr --gold data/annotation/gold_v1.csv
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List

import numpy as np

from eval.common import RESULTS, set_seeds, write_results
from eval.stats import bootstrap_ci

RESULTS_RUNS = RESULTS / "rq4_runs"

CONFIGS = {
    "none": dict(id_whitelist=False, span=False, nli=False, consistency_runs=1),
    "all": dict(id_whitelist=True, span=True, nli=True, consistency_runs=1),
    "all-id": dict(id_whitelist=False, span=True, nli=True, consistency_runs=1),
    "all-span": dict(id_whitelist=True, span=False, nli=True, consistency_runs=1),
    "all-nli": dict(id_whitelist=True, span=True, nli=False, consistency_runs=1),
    "all+consistency3": dict(id_whitelist=True, span=True, nli=True, consistency_runs=3),
    "all+restate": dict(id_whitelist=True, span=True, nli=True, consistency_runs=1, restatement=True),
    "all+arith+restate": dict(id_whitelist=True, span=True, nli=True, consistency_runs=1, restatement=True,
                              nli_arith=True),
}


def cached_nli() -> Callable:
    from src.verify.guards import nli_entailment_scorer
    base, cache = nli_entailment_scorer(), {}

    def score(pairs):
        todo = [p for p in pairs if p not in cache]
        if todo:
            for p, s in zip(todo, base(todo)):
                cache[p] = s
        return [cache[p] for p in pairs]
    return score


# ------------------------------------------------------------------ items

def emerald_items(n_per_label: int, seed: int) -> List[dict]:
    from datasets import load_dataset
    from eval.verdicts_emerald import EmeraldNews, sbti_evidence
    from src.claims.schema import Claim

    rows = list(load_dataset("geoka/EmeraldData")["train"])
    rng = random.Random(seed)
    sample = []
    for lab in ("greenwashing", "not_greenwashing"):          # identical sampling to verdicts_emerald
        pool = [r for r in rows if r["gold_label"] == lab]
        rng.shuffle(pool)
        sample += pool[:n_per_label]
    news = EmeraldNews()
    items = []
    for r in sample:
        claim = Claim(claim_id=f"emerald:{r['unique_id']}", company_id=r["company"], fiscal_year="", doc_id="emerald",
                      page=0, source_chunk_id=-1, verbatim_span=r["claim"], claim_type="generic",
                      is_quantified=False, is_conditional=False, relies_on_offsets=False)
        bundle = {"evidence": {"report": [], "registry": sbti_evidence(r["company"]),
                               "news": news.search(r["company"], r["claim"])}, "none_found": ["report"]}
        items.append({"claim": claim, "bundle": bundle, "numeric": None, "gold": r["gold_label"]})
    return items


def brsr_items(gold_path: str) -> List[dict]:
    import csv
    from eval.annotation import _norm, _verdict
    from src import service
    from src.claims.pipeline import load_claims
    from src.verify.numeric_check import check_target

    gold = {r["claim_id"]: r for r in csv.DictReader(open(gold_path, encoding="utf-8"))
            if _norm(r.get("is_claim")) == "y" and _verdict(r.get("verdict"))}
    items = []
    for meta in service.list_documents():
        d = service.STORAGE / meta.id
        if not (d / "evidence.jsonl").exists():
            continue
        bundles = {b["claim_id"]: b for b in map(json.loads, (d / "evidence.jsonl").read_text().splitlines())}
        rows = json.loads((d / "metric_rows.json").read_text()) if (d / "metric_rows.json").exists() else []
        for c in load_claims(d):
            if c.claim_id in gold and c.claim_id in bundles:
                numeric = check_target(c, rows).to_dict() if c.claim_type in ("pct_reduction", "intensity") else None
                items.append({"claim": c, "bundle": bundles[c.claim_id], "numeric": numeric,
                              "gold": _verdict(gold[c.claim_id]["verdict"])})
    return items


# ------------------------------------------------------------------ scoring

def correct(pred: str, gold: str, dataset: str) -> bool:
    if dataset == "emerald":
        return (pred in ("Contradicted", "Vague")) == (gold == "greenwashing")
    return pred == gold


def decisive_correct(pred: str, gold: str, dataset: str) -> bool:
    if dataset == "emerald":
        return (pred == "Contradicted" and gold == "greenwashing") or (pred == "Supported" and gold == "not_greenwashing")
    return pred == gold


def summarise(records: List[dict], golds: List[str], dataset: str) -> dict:
    preds = [r["final_verdict"] for r in records]
    acc = [float(correct(p, g, dataset)) for p, g in zip(preds, golds)]
    v, lo, hi = bootstrap_ci(acc)
    contra = [(p, g) for p, g in zip(preds, golds) if p == "Contradicted"]
    decisive = [p in ("Supported", "Contradicted") for p in preds]
    return {"accuracy": {"value": v, "ci95": [lo, hi]},
            "accusation_precision": (sum(decisive_correct(p, g, dataset) for p, g in contra) / len(contra)) if contra else None,
            "n_accusations": len(contra),
            "coverage": float(np.mean(decisive)),
            "decisive_accuracy": (float(np.mean([decisive_correct(p, g, dataset)
                                                 for p, g, d in zip(preds, golds, decisive) if d])) if any(decisive) else None),
            "verdicts": dict(Counter(preds)),
            "demotions": dict(Counter(gl["guard"] for r in records for gl in r["guard_log"] if gl["action"] == "demoted"))}


def risk_coverage(records: List[dict], golds: List[str], dataset: str, steps: int = 21) -> List[dict]:
    curve = []
    for t in np.linspace(0, 1, steps):
        answered = [(r, g) for r, g in zip(records, golds)
                    if r["final_verdict"] in ("Supported", "Contradicted") and r["confidence"] >= t]
        cov = len(answered) / len(records)
        risk = 1 - float(np.mean([decisive_correct(r["final_verdict"], g, dataset) for r, g in answered])) if answered else None
        curve.append({"threshold": round(float(t), 3), "coverage": cov, "risk": risk, "n_answered": len(answered)})
    return curve


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["emerald", "brsr"])
    ap.add_argument("--gold", default=None)
    ap.add_argument("--n-per-label", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    from src import llm
    from src.verify.guards import GuardConfig, apply_guards, collect_judge_runs
    from src.verify.judge import JudgeOutput

    seed = set_seeds(args.seed)
    items = emerald_items(args.n_per_label, seed) if args.dataset == "emerald" else brsr_items(args.gold)
    if not items:
        print("no items")
        return 1
    # judge runs are saved, so a new guard can be evaluated later without calling the judge again
    cache_path = RESULTS_RUNS / f"{args.dataset}_{llm.active_model().replace('/', '_')}_seed{seed}.jsonl"
    cached = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            cached[r["claim_id"]] = [JudgeOutput(**o) if o else None for o in r["runs"]]
    todo = [it for it in items if it["claim"].claim_id not in cached]
    print(f"{len(items)} items ({len(items) - len(todo)} cached); collecting 3 judge runs each with {llm.active_model()}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fresh = list(pool.map(lambda it: collect_judge_runs(it["claim"], it["bundle"], it["numeric"], 3, seed), todo))
    if todo:
        RESULTS_RUNS.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "a", encoding="utf-8") as fh:
            for it, rs in zip(todo, fresh):
                fh.write(json.dumps({"claim_id": it["claim"].claim_id,
                                     "runs": [o.model_dump() if o else None for o in rs]}) + "\n")
                cached[it["claim"].claim_id] = rs
    runs = [cached[it["claim"].claim_id] for it in items]

    nli = cached_nli()
    golds = [it["gold"] for it in items]
    metrics, per_config = {}, {}
    for name, kw in CONFIGS.items():
        cfg = GuardConfig(**kw, seed=seed)
        recs = [apply_guards(it["claim"], it["bundle"], it["numeric"], r, cfg, nli) for it, r in zip(items, runs)]
        per_config[name] = recs
        metrics[name] = summarise(recs, golds, args.dataset)
        print(f"  {name:<18} acc {metrics[name]['accuracy']['value']:.3f}  coverage {metrics[name]['coverage']:.2f}  "
              f"accusations {metrics[name]['n_accusations']} (precision {metrics[name]['accusation_precision']})")
    metrics["risk_coverage_all"] = risk_coverage(per_config["all"], golds, args.dataset)
    metrics["risk_coverage_none"] = risk_coverage(per_config["none"], golds, args.dataset)

    path = write_results(f"rq4_guards_{args.dataset}", metrics=metrics,
                         config={"configs": CONFIGS, "judge_runs": 3, "llm": llm.active_model(),
                                 "n_per_label": args.n_per_label if args.dataset == "emerald" else None,
                                 "gold": args.gold},
                         n=len(items), seed=seed,
                         per_item=[{"claim_id": it["claim"].claim_id, "gold": g,
                                    **{n: per_config[n][i]["final_verdict"] for n in CONFIGS}}
                                   for i, (it, g) in enumerate(zip(items, golds))])
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
