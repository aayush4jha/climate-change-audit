"""Phase 4 hand-check: field-level accuracy of extracted claims.

Step 1 — export a fixed random sample of extracted claims to a CSV:

    python -m eval.claims_handcheck export --n 100 --out data/annotation/claims_handcheck_v1.csv

Each row shows the source context and every extracted field, with an empty
gold_<field> column next to it. The annotator:
  - sets is_claim to y / n (is this really a climate claim by the company?);
  - for y rows, fills each gold_<field> ONLY where the extraction is wrong
    (leave blank = extraction correct; write "null" when the field should be empty);
  - may use notes freely.

Step 2 — score the filled sheet:

    python -m eval.claims_handcheck score data/annotation/claims_handcheck_v1.csv

Reports claim precision (share of is_claim = y), and per field over is_claim = y
rows: exact-match accuracy; for `value` also accuracy within ±1%. Each with a
bootstrap 95% CI. Fields filled by rule (Claim.rule_filled) are reported
separately so model and rule accuracy are not mixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

FIELDS = ["claim_type", "scope", "baseline_year", "target_year", "metric", "value", "unit",
          "is_quantified", "is_conditional", "relies_on_offsets"]


def _fmt(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, list):
        return "+".join(v) if v else "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    return {"none": "null", "": "null", "yes": "true", "y": "true", "no": "false", "n": "false"}.get(s, s)


def cmd_export(args) -> int:
    from src import service
    from src.claims.extract import source_prose
    from src.claims.pipeline import load_chunks, load_claims

    rows = []
    for meta in service.list_documents():
        doc_dir = service.STORAGE / meta.id
        claims = load_claims(doc_dir)
        if not claims:
            continue
        chunks = {c.chunk_id: c for c in load_chunks(doc_dir)}
        for c in claims:
            chunk = chunks.get(c.source_chunk_id)
            rows.append((c, source_prose(chunk.text)[:1200] if chunk else ""))
    if not rows:
        print("no claims.jsonl found — run python -m scripts.extract_claims first")
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    sample = rows[: args.n]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["claim_id", "company_id", "fiscal_year", "doc_id", "page", "verbatim_span", "context",
              "rule_filled", "is_claim"]
    for f in FIELDS:
        header += [f, f"gold_{f}"]
    header.append("notes")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for c, context in sample:
            row = {"claim_id": c.claim_id, "company_id": c.company_id, "fiscal_year": c.fiscal_year,
                   "doc_id": c.doc_id, "page": c.page, "verbatim_span": c.verbatim_span,
                   "context": context, "rule_filled": "+".join(c.rule_filled), "is_claim": ""}
            for f in FIELDS:
                row[f] = _fmt(getattr(c, f))
                row[f"gold_{f}"] = ""
            w.writerow(row)
    print(f"wrote {len(sample)} of {len(rows)} claims -> {out}")
    return 0


def _value_close(pred: str, gold: str) -> Optional[bool]:
    try:
        p, g = float(pred), float(gold)
    except ValueError:
        return None
    return abs(p - g) <= 0.01 * abs(g) if g else p == 0


def cmd_score(args) -> int:
    seed = set_seeds()
    with open(args.sheet, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("is_claim", "").strip()]
    if not rows:
        print("no annotated rows (is_claim is empty everywhere)")
        return 1

    is_claim = [_norm(r["is_claim"]) == "true" for r in rows]
    metrics: Dict[str, dict] = {}
    p, lo, hi = bootstrap_ci([float(x) for x in is_claim])
    metrics["claim_precision"] = {"value": p, "ci95": [lo, hi], "n": len(rows)}

    claims = [r for r, ok in zip(rows, is_claim) if ok]
    per_field: Dict[str, dict] = {}
    for f in FIELDS:
        model_hits: List[float] = []
        rule_hits: List[float] = []
        close: List[float] = []
        for r in claims:
            pred = _norm(r[f])
            gold = _norm(r[f"gold_{f}"]) if r[f"gold_{f}"].strip() else pred   # blank = correct
            hit = float(pred == gold)
            (rule_hits if f in (r.get("rule_filled") or "").split("+") else model_hits).append(hit)
            if f == "value" and gold != "null":
                c = _value_close(pred, gold)
                if c is not None:
                    close.append(float(c))
        entry = {}
        for name, vals in (("exact", model_hits), ("exact_rule_filled", rule_hits)):
            if vals:
                v, l, h = bootstrap_ci(vals)
                entry[name] = {"value": v, "ci95": [l, h], "n": len(vals)}
        if close:
            v, l, h = bootstrap_ci(close)
            entry["within_1pct"] = {"value": v, "ci95": [l, h], "n": len(close)}
        per_field[f] = entry
    metrics["per_field"] = per_field

    path = write_results("claims_handcheck", metrics=metrics, config={"sheet": args.sheet},
                         n=len(rows), seed=seed)
    print(json.dumps(metrics, indent=1)[:3000])
    print(f"→ {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--seed", type=int, default=13)
    e.add_argument("--out", default="data/annotation/claims_handcheck_v1.csv")
    s = sub.add_parser("score")
    s.add_argument("sheet")
    args = ap.parse_args()
    return cmd_export(args) if args.cmd == "export" else cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
