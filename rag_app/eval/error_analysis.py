"""Phase 10 error analysis: why does the pipeline's verdict differ from gold?

  export     every scored claim where the pipeline's final verdict differs from
             the gold verdict (an eval.annotation sheet), with everything needed
             to find the cause: claim + context, the evidence the judge saw, its
             rationale, the numeric check, the guard log, and whether the report
             has Scope 1/2 metric rows. Fill the `cause` column with one CAUSES key
             (a second cause may go in `cause2`).

                 python -m eval.error_analysis export data/annotation/gold_v1.csv \
                     --out data/annotation/errors_v1.csv [--guards id+span+nli] [--n 30]

  summarize  counts per cause (and per gold -> predicted transition) into a
             results file, for the paper's error-analysis table

                 python -m eval.error_analysis summarize data/annotation/errors_v1.csv

The causes are the plan's categories (Phase 10, task 4) plus `correct_pipeline`
for cases where, on inspection, the gold label is the one that is wrong.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict

from eval.annotation import _evidence_text, _norm, _read, _verdict
from eval.common import set_seeds, write_results

CAUSES = {
    "table_parsing": "a number or table the claim depends on was mis-parsed or missing from metric rows",
    "retrieval_miss": "the deciding evidence exists in the report/registry but was not in the bundle",
    "company_match": "evidence from the wrong entity (subsidiary, namesake) or missed due to a name mismatch",
    "numeric_extraction": "claim fields (value, baseline, target year, scope) extracted wrongly",
    "judge_over_trust": "the judge accepted company wording as proof of the claim",
    "judge_reasoning": "the judge misread the evidence it had (other than over-trust)",
    "nli_false_reject": "a correct verdict was demoted by the NLI / quote guard",
    "vague_flag": "the stage-3 vague flag overrode an otherwise correct verdict, or missed a vague claim",
    "annotation_ambiguity": "the guideline allows both labels",
    "correct_pipeline": "on inspection the pipeline is right and the gold label is wrong",
    "other": "explain in notes",
}
FIELDS = ["claim_id", "company_id", "fiscal_year", "page", "verbatim_span", "gold", "predicted", "judge_verdict",
          "vague_flag", "guard_log", "numeric_check", "has_scope12_rows", "rationale", "evidence",
          "cause", "cause2", "notes"]


def _doc_files(doc_id: str) -> Dict[str, Path]:
    from src import service
    d = service.STORAGE / doc_id
    return {"dir": d, "evidence": d / "evidence.jsonl", "metrics": d / "metric_rows.json"}


def cmd_export(args) -> int:
    from src import service

    seed = set_seeds(args.seed)
    gold = {r["claim_id"]: r for r in _read(Path(args.gold))
            if _norm(r.get("is_claim")) == "y" and _verdict(r.get("verdict"))}
    rows = []
    for meta in service.list_documents():
        f = _doc_files(meta.id)
        vp = f["dir"] / f"verdicts_{args.guards}.jsonl"
        if not vp.exists():
            continue
        verdicts = [json.loads(l) for l in vp.read_text().splitlines() if l.strip()]
        if not any(v["claim_id"] in gold for v in verdicts):
            continue
        bundles = {}
        if f["evidence"].exists():
            for l in f["evidence"].read_text().splitlines():
                if l.strip():
                    b = json.loads(l)
                    bundles[b["claim_id"]] = b
        metric_rows = json.loads(f["metrics"].read_text()) if f["metrics"].exists() else []
        has_s12 = {m for m in ("scope1_emissions", "scope2_emissions")
                   if any(r["metric"] == m and r.get("is_primary") for r in metric_rows)} == {"scope1_emissions", "scope2_emissions"}
        for v in verdicts:
            g = gold.get(v["claim_id"])
            if not g or _verdict(g["verdict"]) == v["final_verdict"]:
                continue
            rows.append({
                "claim_id": v["claim_id"], "company_id": g.get("company_id", meta.company_id),
                "fiscal_year": g.get("fiscal_year", meta.fiscal_year), "page": g.get("page", ""),
                "verbatim_span": g.get("verbatim_span", ""), "gold": _verdict(g["verdict"]),
                "predicted": v["final_verdict"], "judge_verdict": v.get("judge_verdict"),
                "vague_flag": v.get("vague_flag"), "guard_log": json.dumps(v.get("guard_log") or []),
                "numeric_check": json.dumps(v.get("numeric_check")) if v.get("numeric_check") else "",
                "has_scope12_rows": has_s12, "rationale": "\n".join(v.get("rationale") or []),
                "evidence": _evidence_text(bundles.get(v["claim_id"])), "cause": "", "cause2": "", "notes": "",
            })
    if not rows:
        print("no disagreements found — check --guards and that verdicts exist for the gold claims")
        return 1
    random.Random(seed).shuffle(rows)
    rows = rows[: args.n] if args.n else rows
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} disagreements -> {args.out}\ncauses: " + ", ".join(CAUSES))
    return 0


def cmd_summarize(args) -> int:
    rows = [r for r in _read(Path(args.sheet)) if (r.get("cause") or "").strip()]
    unknown = sorted({c for r in rows for c in (r["cause"], r.get("cause2", "")) if c and c not in CAUSES})
    if unknown:
        print(f"unknown causes {unknown}; use one of: {', '.join(CAUSES)}")
        return 1
    primary = Counter(r["cause"] for r in rows)
    any_cause = Counter(c for r in rows for c in {r["cause"], r.get("cause2") or r["cause"]})
    transitions = Counter(f"{r['gold']} -> {r['predicted']}" for r in rows)
    metrics = {"n": len(rows), "primary_cause": dict(primary.most_common()),
               "any_cause": dict(any_cause.most_common()), "transitions": dict(transitions.most_common()),
               "by_transition": {t: dict(Counter(r["cause"] for r in rows if f"{r['gold']} -> {r['predicted']}" == t))
                                 for t in transitions}}
    path = write_results("error_analysis", metrics=metrics, config={"sheet": args.sheet, "causes": CAUSES},
                         n=len(rows), seed=0)
    for c, k in primary.most_common():
        print(f"  {c:<22} {k:>3}  ({k / len(rows):.0%})")
    print(f"→ {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("gold")
    e.add_argument("--out", default="data/annotation/errors_v1.csv")
    e.add_argument("--guards", default="id+span+nli")
    e.add_argument("--n", type=int, default=0, help="sample size (0 = all disagreements)")
    e.add_argument("--seed", type=int, default=13)
    s = sub.add_parser("summarize")
    s.add_argument("sheet")
    args = ap.parse_args()
    return cmd_export(args) if args.cmd == "export" else cmd_summarize(args)


if __name__ == "__main__":
    sys.exit(main())
