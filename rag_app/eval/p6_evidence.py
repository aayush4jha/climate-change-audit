"""Does adding the report's parsed Principle 6 figures to the evidence fix retrieval misses?

Error analysis of the BRSR verdicts found Supported claims whose confirming table row never reached
the bundle. This ablation changes exactly one thing: each gold claim's stored bundle gets the
p6-figures item (src/evidence/tables.py), and the judge is run once on the new bundle. Claims that
receive no item keep their bundle and are not re-judged.

The judge samples, so a re-run differs from the stored run even on an unchanged bundle. The noise
floor is therefore measured too: the same claims are re-judged on the OLD bundle (run 0 of the RQ4
cache when present, else a fresh run), and both arms use the same guards and vague flags.

    python -m eval.p6_evidence data/annotation/silver/gold_silver_v1.csv [--guards id+span+nli+arith+restate]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from eval.common import RESULTS, set_seeds, write_results
from eval.rq4_guards import brsr_items, cached_nli

CACHE = RESULTS / "rq4_runs"


def _load(path) -> dict:
    from src.verify.judge import JudgeOutput
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[r["claim_id"]] = [JudgeOutput(**o) if o else None for o in r["runs"]]
    return out


def _collect(items, path, seed, workers, n_runs=1) -> dict:
    from src.verify.guards import collect_judge_runs
    have = _load(path)
    todo = [it for it in items if it["claim"].claim_id not in have]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fresh = list(pool.map(lambda it: collect_judge_runs(it["claim"], it["bundle"], it["numeric"], n_runs, seed), todo))
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for it, rs in zip(todo, fresh):
            fh.write(json.dumps({"claim_id": it["claim"].claim_id, "runs": [o.model_dump() if o else None for o in rs]}) + "\n")
            have[it["claim"].claim_id] = rs
    return have


def _macro_f1(g, p) -> float:
    from eval.annotation import VERDICTS
    out = []
    for l in VERDICTS:
        tp = sum(a == l == b for a, b in zip(g, p)); fp = sum(b == l != a for a, b in zip(g, p))
        fn = sum(a == l != b for a, b in zip(g, p))
        if tp + fp + fn:
            out.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("--guards", default="id+span+nli+arith+restate")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    from scipy.stats import binomtest
    from src import llm, service
    from src.claims.pipeline import load_claims
    from src.evidence.tables import table_evidence
    from src.verify.guards import GuardConfig, apply_guards

    seed = set_seeds(args.seed)
    on = set(args.guards.split("+"))
    cfg = GuardConfig(id_whitelist="id" in on, span="span" in on, nli="nli" in on,
                      nli_arith="arith" in on, restatement="restate" in on, seed=seed)
    items = brsr_items(args.gold)
    claims_now = {c.claim_id: c for m in service.list_documents() for c in load_claims(service.STORAGE / m.id)}
    rows_of = {}
    changed = []
    for it in items:
        it["claim"] = claims_now.get(it["claim"].claim_id, it["claim"])      # current vague flags
        d = service.STORAGE / it["claim"].doc_id
        if it["claim"].doc_id not in rows_of:
            p = d / "metric_rows.json"
            rows_of[it["claim"].doc_id] = json.loads(p.read_text()) if p.exists() else []
        fig = table_evidence(it["claim"], rows_of[it["claim"].doc_id])
        if fig:
            new = json.loads(json.dumps(it["bundle"]))
            new["evidence"]["report"].append(fig.to_dict())
            changed.append({**it, "bundle_new": new})
    model = llm.active_model().replace("/", "_")
    print(f"{len(items)} gold claims; {len(changed)} get the P6 figures item; judge {llm.active_model()}")

    old_runs = _load(CACHE / f"brsr_{model}_seed{seed}.jsonl")
    base = _collect([it for it in changed if it["claim"].claim_id not in old_runs],
                    CACHE / f"brsr_p6base_{model}_seed{seed}.jsonl", seed, args.workers)
    base = {**base, **{k: v[:1] for k, v in old_runs.items()}}
    new = _collect([{**it, "bundle": it["bundle_new"]} for it in changed],
                   CACHE / f"brsr_p6_{model}_seed{seed}.jsonl", seed, args.workers)

    nli = cached_nli()
    g, p_old, p_new = [], [], []
    for it in changed:
        cid = it["claim"].claim_id
        p_old.append(apply_guards(it["claim"], it["bundle"], it["numeric"], base[cid][:1], cfg, nli)["final_verdict"])
        p_new.append(apply_guards(it["claim"], it["bundle_new"], it["numeric"], new[cid][:1], cfg, nli)["final_verdict"])
        g.append(it["gold"])
    win = sum(b == x != a for a, b, x in zip(p_old, p_new, g))
    loss = sum(a == x != b for a, b, x in zip(p_old, p_new, g))
    sup = lambda p: {"correct": sum(a == b == "Supported" for a, b in zip(g, p)), "predicted": p.count("Supported")}
    metrics = {
        "n_changed": len(changed),
        "old_bundle": {"macro_f1": _macro_f1(g, p_old), "accuracy": float(np.mean([a == b for a, b in zip(g, p_old)])),
                       "supported": sup(p_old), "verdicts": dict(Counter(p_old))},
        "with_p6_figures": {"macro_f1": _macro_f1(g, p_new), "accuracy": float(np.mean([a == b for a, b in zip(g, p_new)])),
                            "supported": sup(p_new), "verdicts": dict(Counter(p_new))},
        "fixed": win, "broken": loss,
        "mcnemar_p": float(binomtest(win, win + loss).pvalue) if win + loss else None,
        "gold_supported": g.count("Supported"),
    }
    path = write_results("p6_evidence", metrics=metrics,
                         config={"gold": args.gold, "guards": cfg.name(), "llm": llm.active_model()},
                         n=len(changed), seed=seed,
                         per_item=[{"claim_id": it["claim"].claim_id, "gold": x, "old": a, "new": b}
                                   for it, x, a, b in zip(changed, g, p_old, p_new)])
    o, n = metrics["old_bundle"], metrics["with_p6_figures"]
    print(f"old bundle   macro-F1 {o['macro_f1']:.3f} acc {o['accuracy']:.3f} Supported {o['supported']}\n"
          f"+P6 figures  macro-F1 {n['macro_f1']:.3f} acc {n['accuracy']:.3f} Supported {n['supported']}\n"
          f"fixed {win}, broken {loss}, McNemar p {metrics['mcnemar_p']}\n-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
