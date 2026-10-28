"""Phase 2 benchmark: extracted climate figures vs. BRSR XBRL gold values.

Gold comes from eval/xbrl_gold.py; predictions are the metric_rows.json files
written at indexing time (or a --pred JSONL). Rows are matched on
(company_id, fiscal_year, metric).

When a figure appears twice — as the current year of one report and the
previous-year comparative of the next — the current-year column is preferred,
since restated comparatives would otherwise be scored against the original.

Metrics (each with a bootstrap 95% CI, overall and per metric):
  coverage       share of gold values for which any row was extracted
  exact          extracted canonical value equals gold to 2 decimals
  within_1pct    |extracted - gold| <= 1% of |gold|
  unit_correct   canonical unit equals the gold unit
  scope_correct  extracted scope list matches the metric's scopes

Accuracy is reported over all gold values (a miss counts as wrong) and,
separately, over covered values only.

Usage:
    python -m eval.extraction_xbrl --gold data/processed/xbrl_gold.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

_EXPECTED_SCOPES = {
    "scope1_emissions": ["1"], "scope2_emissions": ["2"], "scope3_emissions": ["3"],
    "scope1_2_emissions": ["1", "2"], "scope1_2_intensity": ["1", "2"],
}


def _read_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_predictions(pred: Optional[Path]) -> List[dict]:
    """Rows from --pred, or every indexed document's metric_rows.json."""
    if pred:
        return _read_jsonl(pred)
    from src import service
    rows: List[dict] = []
    for meta in service.list_documents():
        if meta.status == "ready":
            rows.extend(service.get_metric_rows(meta.id))
    return rows


def index_predictions(rows: List[dict]) -> Dict[Tuple[str, str, str], dict]:
    """One prediction per key, preferring the reporting year's own column."""
    best: Dict[Tuple[str, str, str], dict] = {}
    for r in rows:
        key = (r.get("company_id", ""), r.get("fiscal_year", ""), r.get("metric", ""))
        current = r.get("report_fiscal_year") == r.get("fiscal_year")
        held = best.get(key)
        if held is None or (current and held.get("report_fiscal_year") != held.get("fiscal_year")):
            best[key] = r
    return best


def score(gold: dict, pred: Optional[dict]) -> dict:
    out = {"covered": pred is not None, "exact": False, "within_1pct": False,
           "unit_correct": False, "scope_correct": False}
    if pred is None or pred.get("canonical_value") is None:
        return out
    g, p = float(gold["value"]), float(pred["canonical_value"])
    out["exact"] = round(g, 2) == round(p, 2)
    out["within_1pct"] = abs(p - g) <= 0.01 * abs(g) if g else p == 0
    out["unit_correct"] = (pred.get("canonical_unit") or "") == gold.get("unit", "")
    expected = _EXPECTED_SCOPES.get(gold["metric"])
    out["scope_correct"] = expected is None or pred.get("scope") == expected
    out["pred_value"] = p
    out["pred_page"] = pred.get("page")
    out["pred_doc"] = pred.get("doc_id")
    return out


def _summary(rows: List[dict]) -> dict:
    covered = [r for r in rows if r["covered"]]
    out = {}
    for key in ("covered", "exact", "within_1pct", "unit_correct", "scope_correct"):
        point, low, high = bootstrap_ci([float(r[key]) for r in rows])
        out[key] = {"value": point, "ci95": [low, high]}
        if key != "covered" and covered:
            p2, l2, h2 = bootstrap_ci([float(r[key]) for r in covered])
            out[f"{key}_given_covered"] = {"value": p2, "ci95": [l2, h2]}
    out["n"] = len(rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", default=None, help="JSONL of metric rows; default: all indexed documents")
    ap.add_argument("--split", default="all")
    ap.add_argument("--experiment", default="extraction_xbrl")
    args = ap.parse_args()

    seed = set_seeds()
    gold = _read_jsonl(Path(args.gold))
    preds = index_predictions(load_predictions(Path(args.pred) if args.pred else None))

    per_item = []
    for g in gold:
        result = score(g, preds.get((g["company_id"], g["fiscal_year"], g["metric"])))
        per_item.append({**g, **result})

    by_metric = defaultdict(list)
    for r in per_item:
        by_metric[r["metric"]].append(r)
    metrics = {"overall": _summary(per_item), "per_metric": {m: _summary(rs) for m, rs in sorted(by_metric.items())}}

    path = write_results(args.experiment, metrics=metrics,
                         config={"gold": args.gold, "pred": args.pred or "storage/*/metric_rows.json"},
                         n=len(gold), split=args.split, seed=seed, per_item=per_item)
    o = metrics["overall"]
    print(f"gold values: {len(gold)}  coverage {o['covered']['value']:.1%}  "
          f"exact {o['exact']['value']:.1%}  ±1% {o['within_1pct']['value']:.1%}  → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
