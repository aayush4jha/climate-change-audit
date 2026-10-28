"""Stage 6 over the corpus: company risk scores, audit reports, weight sensitivity.

    python -m scripts.run_audit                      # uses verdicts_<default guards>.jsonl
    python -m scripts.run_audit --verdicts none      # use the guards-off run instead

Per company (all its indexed reports, all fiscal years): claims, verdicts and
evidence bundles are joined; cross-year flags come from the company's target
claims across report years (moved targets, changed baselines) and from
restated figures for the same fiscal year in different reports. Writes
results/audit/<isin>.json|.md and a results file `audit_risk` with every
company's score components and the Kendall-tau weight sensitivity.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from eval.common import RESULTS, write_results  # noqa: E402
from src import companies, service  # noqa: E402
from src.audit.aggregate import DEFAULT_WEIGHTS, company_risk, sensitivity  # noqa: E402
from src.audit.report import write_company_report  # noqa: E402
from src.claims.pipeline import load_claims  # noqa: E402
from src.verify.guards import GuardConfig  # noqa: E402
from src.verify.numeric_check import baseline_value_flags, cross_year_flags  # noqa: E402


def _jsonl(path: Path) -> list:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", default="default",
                    help="verdict run: default, none, or a run name such as id+span+nli+arith+restate")
    args = ap.parse_args()
    cfg_name = {"default": GuardConfig().name(), "none": GuardConfig.all_off().name()}.get(args.verdicts, args.verdicts)

    by_company = defaultdict(lambda: {"claims": [], "verdicts": {}, "bundles": {}, "rows_by_fy": {}})
    for meta in service.list_documents():
        if meta.status != "ready" or not meta.company_id:
            continue
        d = service.STORAGE / meta.id
        entry = by_company[meta.company_id]
        entry["claims"] += load_claims(d)
        entry["verdicts"].update({v["claim_id"]: v for v in _jsonl(d / f"verdicts_{cfg_name}.jsonl")})
        entry["bundles"].update({b["claim_id"]: b for b in _jsonl(d / "evidence.jsonl")})
        rows = json.loads((d / "metric_rows.json").read_text()) if (d / "metric_rows.json").exists() else []
        entry["rows_by_fy"][meta.fiscal_year] = rows

    out_dir = RESULTS / "audit"
    risks, components = {}, {}
    for isin, e in sorted(by_company.items()):
        if not e["claims"]:
            continue
        company = companies.lookup(isin=isin)
        flags = cross_year_flags(e["claims"])
        for metric in ("scope1_emissions", "scope2_emissions"):
            flags += baseline_value_flags(e["rows_by_fy"], metric=metric)
        risk = company_risk(isin, e["claims"], e["verdicts"], cross_year_flags=len(flags))
        risks[isin], components[isin] = risk, risk.components
        if company:
            write_company_report(company, risk, e["claims"], e["verdicts"], e["bundles"], out_dir, flags)

    sens = sensitivity(components) if len(components) >= 2 else {}
    ranking = sorted(risks.values(), key=lambda r: -r.risk)
    path = write_results("audit_risk", metrics={"sensitivity": sens,
                                                 "companies": [r.to_dict() for r in ranking]},
                         config={"weights": DEFAULT_WEIGHTS, "verdict_run": cfg_name}, n=len(ranking))
    for r in ranking:
        c = companies.lookup(isin=r.company_id)
        print(f"{r.risk:.3f}  {(c.nse_symbol if c else r.company_id):<12} claims={r.n_claims:<3} "
              f"vague={r.mean_vagueness:.2f} contradicted={r.share_contradicted:.0%} "
              f"unverifiable={r.share_unverifiable:.0%} cross_year={r.cross_year_flags}")
    if sens:
        print(f"ranking stability under weight changes: Kendall tau mean {sens['tau_mean']:.3f}, "
              f"5th pct {sens['tau_p05']:.3f}")
    print(f"reports -> {out_dir}   results -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
