"""RQ2 / RQ4 on EmeraldData: greenwashing verdicts under different evidence settings.

Data: geoka/EmeraldData — 620 corporate claims labelled greenwashing /
not_greenwashing (from the EmeraldMind paper). The dataset ships claims only;
EmeraldMind's evidence store (EmeraldDB / EmeraldGraph of ESG reports) is not
released, so our settings use our own evidence and are NOT directly comparable
with EmeraldMind's published numbers — the paper must say so.

Settings (each on the same fixed, seeded, label-stratified sample):
  climatebert_only no LLM, no retrieval (plan baseline 1): greenwashing iff the
                   ClimateBERT specificity model gives P(specific) < 0.5
  zero_shot        LLM alone, no evidence (plan baseline 2; confounded by what the
                   model learned about these well-known companies in training)
  registry         SBTi Target Dashboard entry (hand-checked company map,
                   data/benchmarks/emerald_company_map.json)
  news             GDELT headlines about the company, hybrid-retrieved for the claim
  registry+news    both
  registry+news:noguards   the same with every hallucination guard off (RQ4)

Mapping verdict -> label: greenwashing iff the final verdict is Contradicted or
Vague (unsubstantiated / misleading framing is greenwashing in EmeraldData's
taxonomy); Supported and Unverifiable -> not_greenwashing. A second, stricter
mapping (Contradicted only) is reported too.

    python -m eval.verdicts_emerald collect               # GDELT news for the companies (once)
    python -m eval.verdicts_emerald run --n-per-label 50 --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Dict, List

import numpy as np

from eval.common import DATA, set_seeds, write_results
from eval.stats import bootstrap_ci, mcnemar

MAP_PATH = DATA / "benchmarks" / "emerald_company_map.json"
NEWS_GLOB = "emerald_gdelt_*.jsonl"
SETTINGS = ["climatebert_only", "zero_shot", "registry", "news", "registry+news", "registry+news:noguards"]


def company_map() -> Dict[str, dict]:
    return json.loads(MAP_PATH.read_text(encoding="utf-8"))["map"]


def canonical(company: str) -> str:
    """News query name: the SBTi name when mapped, else the EmeraldData name, without suffixes."""
    m = company_map().get(company, {})
    name = {"ROADGET BUSINESS PTE. LTD.  (owner of the SHEIN brand)": "SHEIN"}.get(m.get("sbti") or "", m.get("sbti"))
    return (name or company).replace(", Inc.", "").replace(" AG", "").replace(" Corporation", "").strip()


# ------------------------------------------------------------------ evidence

def sbti_evidence(company: str) -> List[dict]:
    import pandas as pd
    from src.evidence import registry

    path = registry.sbti_path()
    if path is None:
        return []
    snap = path.stem.rsplit("_", 1)[-1]
    target = company_map().get(company, {}).get("sbti")
    eid = f"registry:sbti:{hashlib.sha1(company.encode()).hexdigest()[:8]}"
    if not target:
        return [{"evidence_id": eid, "source_type": "registry", "url_or_citation": f"SBTi Target Dashboard, snapshot {snap}",
                 "date": snap, "text": f"{company} does not appear in the SBTi Target Dashboard (snapshot {snap})."}]
    df = _sbti_df(str(path))
    row = df[df.company_name == target]
    if row.empty:
        return []
    r = {k: registry._clean(v) for k, v in row.iloc[0].to_dict().items()}
    parts = [f"SBTi Target Dashboard (snapshot {snap}) lists {r['company_name']}"]
    for k in ("near_term_status", "near_term_target_classification", "near_term_target_year", "long_term_status",
              "net_zero_status", "net_zero_year", "status_reason"):
        if r.get(k) is not None:
            parts.append(f"{k.replace('_', ' ')}: {r[k]}")
    if r.get("full_target_language"):
        parts.append(f"target language: {str(r['full_target_language'])[:1000]}")
    return [{"evidence_id": eid, "source_type": "registry", "url_or_citation": f"SBTi Target Dashboard, snapshot {snap}",
             "date": snap, "text": "; ".join(parts) + "."}]


_sbti_cache: Dict[str, object] = {}


def _sbti_df(path: str):
    if path not in _sbti_cache:
        import pandas as pd
        _sbti_cache[path] = pd.read_excel(path)
    return _sbti_cache[path]


class EmeraldNews:
    """Per-company hybrid index over collected headlines (no time window: claims are undated)."""

    def __init__(self):
        files = sorted((DATA / "news").glob(NEWS_GLOB))
        self.articles: Dict[str, List[dict]] = {}
        if files:
            seen = set()
            for line in files[-1].read_text(encoding="utf-8").splitlines():
                a = json.loads(line)
                if a.get("url") and (a["company"], a["url"]) not in seen:
                    seen.add((a["company"], a["url"]))
                    self.articles.setdefault(a["company"], []).append(a)
        self._idx: Dict[str, object] = {}

    def search(self, company: str, query: str, k: int = 6) -> List[dict]:
        from src.chunker import Chunk
        from src.retriever import HybridRetriever
        name = canonical(company)
        arts = self.articles.get(name, [])
        if not arts:
            return []
        if name not in self._idx:
            chunks = [Chunk(chunk_id=i, page=0, text=a["title"], doc_id="news") for i, a in enumerate(arts)]
            self._idx[name] = HybridRetriever.build(chunks, section_prefix=False)
        hits = self._idx[name].search(query, k=k, candidate_k=max(20, k), mode="hybrid")
        out = []
        for h in hits:
            a = arts[h.chunk.chunk_id]
            out.append({"evidence_id": f"news:{hashlib.sha1(a['url'].encode()).hexdigest()[:12]}",
                        "source_type": "news", "text": a["title"], "url_or_citation": a["url"],
                        "date": a.get("published", "")[:8]})
        return out


# ------------------------------------------------------------------ run

def to_label(verdict: str, strict: bool = False) -> str:
    bad = ("Contradicted",) if strict else ("Contradicted", "Vague")
    return "greenwashing" if verdict in bad else "not_greenwashing"


def macro_f1(pairs: np.ndarray) -> float:
    out = []
    for lab in ("greenwashing", "not_greenwashing"):
        tp = float(((pairs[:, 0] == lab) & (pairs[:, 1] == lab)).sum())
        fp = float(((pairs[:, 0] != lab) & (pairs[:, 1] == lab)).sum())
        fn = float(((pairs[:, 0] == lab) & (pairs[:, 1] != lab)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(out))


def cmd_collect(args) -> int:
    from scripts.collect_news import TERMS, query_gdelt
    from datasets import load_dataset

    names = sorted({canonical(c) for c in load_dataset("geoka/EmeraldData")["train"]["company"]})
    out = DATA / "news" / f"emerald_gdelt_{date.today().isoformat()}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()                                    # resumable: GDELT rate-limits by IP
    for f in (DATA / "news").glob(NEWS_GLOB):
        done |= {json.loads(l)["company"] for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    empty_path = DATA / "news" / "emerald_empty.json"     # companies GDELT returned nothing for
    empty = json.loads(empty_path.read_text()) if empty_path.exists() else []
    done |= set(empty)
    print(f"{len(done & set(names))}/{len(names)} companies already collected")
    with open(out, "a", encoding="utf-8") as fh:
        for name in names:
            if name in done:
                continue
            arts = query_gdelt(f'"{name}" {TERMS}', "20190101000000", "20250630235959")
            time.sleep(args.pause)
            if not arts:
                empty.append(name)
                empty_path.write_text(json.dumps(sorted(set(empty))))
            for a in arts:
                fh.write(json.dumps({"company": name, "title": a.get("title", ""), "url": a.get("url", ""),
                                     "published": a.get("seendate", ""), "domain": a.get("domain", "")}) + "\n")
            print(f"  {name}: {len(arts)} articles", flush=True)
    print(f"-> {out}")
    return 0


def cmd_run(args) -> int:
    from datasets import load_dataset
    from src.claims.schema import Claim
    from src.verify.guards import GuardConfig, judge_with_guards
    from src.verify.judge import ZERO_SHOT_SYSTEM, run_judge

    seed = set_seeds(args.seed)
    rows = list(load_dataset("geoka/EmeraldData")["train"])
    rng = random.Random(seed)
    sample = []
    for lab in ("greenwashing", "not_greenwashing"):
        pool = [r for r in rows if r["gold_label"] == lab]
        rng.shuffle(pool)
        sample += pool[: args.n_per_label]
    news = EmeraldNews()
    settings = args.settings
    spec: Dict[int, float] = {}
    if "climatebert_only" in settings:
        from src.claims.vagueness import default_scorers
        probs = default_scorers()["specificity_p"]([r["claim"] for r in sample])
        spec = {r["unique_id"]: p for r, p in zip(sample, probs)}

    def claim_of(r) -> Claim:
        return Claim(claim_id=f"emerald:{r['unique_id']}", company_id=r["company"], fiscal_year="", doc_id="emerald",
                     page=0, source_chunk_id=-1, verbatim_span=r["claim"], claim_type="generic",
                     is_quantified=False, is_conditional=False, relies_on_offsets=False)

    def evaluate(r) -> dict:
        claim = claim_of(r)
        out = {"unique_id": r["unique_id"], "company": r["company"], "gold": r["gold_label"]}
        reg, nws = sbti_evidence(r["company"]), news.search(r["company"], r["claim"])
        for s in settings:
            if s == "climatebert_only":
                p = spec[r["unique_id"]]
                out[s] = {"verdict": "Vague" if p < 0.5 else "Unverifiable", "specificity_p": p}
                continue
            if s == "zero_shot":
                j = run_judge(claim, {"evidence": {}, "none_found": []}, None, system=ZERO_SHOT_SYSTEM)
                out[s] = {"verdict": j.verdict if j else "Unverifiable", "confidence": j.confidence if j else 0.0,
                          "failed": j is None}
                continue
            base = s.split(":")[0]
            bundle = {"evidence": {"report": [], "registry": reg if "registry" in base else [],
                                   "news": nws if "news" in base else []}, "none_found": ["report"]}
            cfg = GuardConfig.all_off() if s.endswith(":noguards") else GuardConfig()
            rec = judge_with_guards(claim, bundle, None, cfg)
            out[s] = {"verdict": rec["final_verdict"], "judge_verdict": rec["judge_verdict"],
                      "confidence": rec["confidence"], "demoted": [g["guard"] for g in rec["guard_log"]
                                                                  if g["action"] == "demoted"],
                      "n_evidence": len(bundle["evidence"]["registry"]) + len(bundle["evidence"]["news"])}
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        per_item = []
        for n, item in enumerate(pool.map(evaluate, sample), 1):
            per_item.append(item)
            if n % 10 == 0:
                print(f"  {n}/{len(sample)}", flush=True)

    metrics = {}
    for s in settings:
        for strict in (False, True):
            pairs = np.array([[it["gold"], to_label(it[s]["verdict"], strict)] for it in per_item])
            v, lo, hi = bootstrap_ci(pairs, metric=macro_f1)
            key = s + (":strict" if strict else "")
            metrics[key] = {"macro_f1": {"value": v, "ci95": [lo, hi]},
                            "accuracy": float((pairs[:, 0] == pairs[:, 1]).mean()),
                            "verdicts": dict(Counter(it[s]["verdict"] for it in per_item))}
        metrics[s]["unverifiable_rate"] = sum(it[s]["verdict"] == "Unverifiable" for it in per_item) / len(per_item)
    if "zero_shot" in settings:
        for s in settings:
            if s != "zero_shot":
                a = [to_label(it[s]["verdict"]) == it["gold"] for it in per_item]
                b = [to_label(it["zero_shot"]["verdict"]) == it["gold"] for it in per_item]
                metrics[s]["mcnemar_vs_zero_shot"] = dict(zip(("b", "c", "p"), mcnemar(a, b)))

    path = write_results("verdicts_emerald", metrics=metrics,
                         config={"dataset": "geoka/EmeraldData", "n_per_label": args.n_per_label,
                                 "settings": settings, "sample_ids": [r["unique_id"] for r in sample],
                                 "label_mapping": "greenwashing iff verdict in {Contradicted, Vague}; strict: Contradicted only",
                                 "note": "EmeraldMind evidence store not released; our evidence = SBTi + GDELT headlines"},
                         n=len(per_item), split="sample", seed=seed, per_item=per_item)
    print(f"\n{'setting':<26}{'macro-F1':>9}{'acc':>7}{'unverif.':>9}")
    for s in settings:
        m = metrics[s]
        print(f"{s:<26}{m['macro_f1']['value']:>9.3f}{m['accuracy']:>7.3f}{m.get('unverifiable_rate', 0):>9.2f}")
    print(f"→ {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--pause", type=float, default=20.0, help="seconds between GDELT requests")
    r = sub.add_parser("run")
    r.add_argument("--n-per-label", type=int, default=50)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--seed", type=int, default=13)
    r.add_argument("--settings", nargs="*", default=SETTINGS)
    args = ap.parse_args()
    return cmd_collect(args) if args.cmd == "collect" else cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
