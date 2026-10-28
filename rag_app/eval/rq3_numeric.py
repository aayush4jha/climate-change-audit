"""RQ3: does deterministic numeric checking beat LLM arithmetic on target-progress questions?

Each task is a reduction target plus an emissions series. Ground truth is
computed by src/verify/numeric_check.py; the LLM receives the SAME numbers and
the SAME formulas in its prompt and must return the computed quantities and the
status as JSON. Nothing is hidden from it — the experiment isolates arithmetic,
not knowledge.

Task sources (seeded, written into the results file):
  real       Scope 1+2 series (two fiscal years) from the indexed BRSR corpus,
             baseline = the earlier year, with targets of 10-45% by 2030/2035
  synthetic  3-6 yearly values with trend and noise, so trend projection and
             compound rates over several years are exercised

Metrics, LLM vs ground truth:
  status_accuracy           on_track / off_track agreement (bootstrap CI)
  rel_error per quantity    |llm - truth| / |truth| for change_to_date,
                            required_annual, observed_annual, projected_change
  share_within_1pct         share of answers within 1% relative error
  invalid                   no usable answer, broken down by reason: truncated (the reasoning
                            model ran out of output tokens), invalid_json, backend_error
The output budget is LLM_JSON_MAX_TOKENS (default here 16384); report it with
the result, since a reasoning model's failure to finish is itself a finding.
The Python checker is 100% correct by construction; the paper reports how far
the LLM falls short and on which quantity.

    python -m eval.rq3_numeric --n-real 40 --n-synthetic 40 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

QUANTITIES = ["change_to_date", "required_annual", "observed_annual", "projected_change"]

SYSTEM = """You compute progress toward a corporate emissions-reduction target. Use exactly these definitions
(years are fiscal start years; values are emissions in the same unit):

  change_to_date   = latest_value / baseline_value - 1
  required_annual  = (1 - target_reduction) ** (1 / (target_year - baseline_year)) - 1
  observed_annual  = (latest_value / baseline_value) ** (1 / (latest_year - baseline_year)) - 1
  projected_change = trend(target_year) / baseline_value - 1, where trend is the least-squares straight
                     line fitted through ALL reported (year, value) points
  status           = "on_track" if change_to_date <= -target_reduction
                     or projected_change <= -target_reduction
                     or observed_annual <= required_annual; otherwise "off_track"

Return decimals (e.g. -0.083 for -8.3%), not percentages. Compute carefully."""


class Answer(BaseModel):
    change_to_date: float
    required_annual: float
    observed_annual: float
    projected_change: float
    status: str


def make_tasks(n_real: int, n_synthetic: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    tasks: List[dict] = []
    real_series = []
    try:
        from src import service
        for meta in service.list_documents():
            p = service.STORAGE / meta.id / "metric_rows.json"
            if not p.exists():
                continue
            rows = [r for r in json.loads(p.read_text()) if r.get("is_primary") and r.get("canonical_value")]
            by_fy: Dict[str, float] = {}
            for metric in ("scope1_emissions", "scope2_emissions"):
                for r in rows:
                    if r["metric"] == metric:
                        by_fy.setdefault(r["fiscal_year"], 0.0)
                        by_fy[r["fiscal_year"]] += float(r["canonical_value"])
            complete = {fy: v for fy, v in by_fy.items()
                        if all(any(r["metric"] == m and r["fiscal_year"] == fy for r in rows)
                               for m in ("scope1_emissions", "scope2_emissions"))}
            if len(complete) >= 2:
                real_series.append({int(fy[:4]): v for fy, v in complete.items()})
    except Exception:
        pass
    for _ in range(n_real if real_series else 0):
        series = rng.choice(real_series)
        tasks.append({"source": "real", "values": series, "baseline_year": min(series),
                      "target_year": rng.choice([2030, 2035]), "target_reduction": rng.choice([0.10, 0.20, 0.30, 0.45])})
    for _ in range(n_synthetic):
        start, years = rng.choice([2017, 2018, 2019, 2020]), rng.randint(3, 6)
        base = rng.uniform(1e5, 5e7)
        trend = rng.uniform(-0.09, 0.06)
        values = {start + i: round(base * (1 + trend) ** i * rng.uniform(0.95, 1.05), 2) for i in range(years)}
        tasks.append({"source": "synthetic", "values": values, "baseline_year": start,
                      "target_year": rng.choice([2030, 2035, 2040]),
                      "target_reduction": rng.choice([0.15, 0.25, 0.30, 0.42, 0.50])})
    return tasks


def truth(task: dict) -> dict:
    from src.claims.schema import Claim
    from src.verify.numeric_check import check_target, fy_label

    claim = Claim(claim_id="t", company_id="x", fiscal_year="", doc_id="d", page=0, source_chunk_id=0,
                  verbatim_span="reduce Scope 1 and 2 emissions", claim_type="pct_reduction", scope=["1", "2"],
                  baseline_year=task["baseline_year"], target_year=task["target_year"],
                  value=task["target_reduction"] * 100, unit="%", is_quantified=True, is_conditional=False,
                  relies_on_offsets=False)
    rows = []
    for y, v in task["values"].items():
        rows.append({"metric": "scope1_2_emissions", "fiscal_year": fy_label(int(y)), "canonical_value": v,
                     "canonical_unit": "tCO2e", "page": 0, "doc_id": "d", "is_primary": True})
    r = check_target(claim, rows)
    return {"status": r.status, **{q: getattr(r, q) for q in QUANTITIES}}


def prompt(task: dict) -> str:
    pts = ", ".join(f"({y}, {v})" for y, v in sorted(task["values"].items()))
    latest = max(task["values"])
    return (f"baseline_year = {task['baseline_year']}, baseline_value = {task['values'][task['baseline_year']]}\n"
            f"latest_year = {latest}, latest_value = {task['values'][latest]}\n"
            f"target_year = {task['target_year']}, target_reduction = {task['target_reduction']}\n"
            f"reported points (year, value): {pts}")


def ask_llm(task: dict, generator=None) -> Optional[dict]:
    """The LLM's answer, or None; the failure reason is stored in task["llm_error"]."""
    from src.claims.extract import strict_schema
    from src import llm
    generate = generator or (lambda s, u, sc: llm.generate_json(s, u, sc, name="progress"))
    try:
        return Answer.model_validate(json.loads(generate(SYSTEM, prompt(task), strict_schema(Answer)))).model_dump()
    except Exception as exc:
        msg = str(exc)
        task["llm_error"] = ("truncated" if "truncated" in msg else "invalid_json" if isinstance(exc, (ValueError,))
                             else "backend_error") + f": {type(exc).__name__}: {msg[:160]}"
        return None


def score(items: List[dict]) -> dict:
    ok = [it for it in items if it["llm"] is not None]
    metrics = {"n": len(items), "invalid": len(items) - len(ok),
               "invalid_reasons": dict(Counter((it.get("llm_error") or "unknown").split(":")[0]
                                               for it in items if it["llm"] is None))}
    point, lo, hi = bootstrap_ci([float(it["llm"] is not None and it["llm"]["status"] == it["truth"]["status"]) for it in items])
    metrics["status_accuracy"] = {"value": point, "ci95": [lo, hi]}
    for q in QUANTITIES:
        errs = [abs(it["llm"][q] - it["truth"][q]) / max(abs(it["truth"][q]), 1e-9) for it in ok if it["truth"][q] is not None]
        if errs:
            metrics[q] = {"median_rel_error": float(np.median(errs)), "share_within_1pct": float(np.mean([e <= 0.01 for e in errs])),
                          "share_over_10pct": float(np.mean([e > 0.10 for e in errs])), "n": len(errs)}
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=40)
    ap.add_argument("--n-synthetic", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--experiment", default="rq3_numeric",
                    help="results folder; use rq3_numeric_small for the small-model ablation (set NVIDIA_CHAT_MODEL)")
    args = ap.parse_args()
    from src import llm

    os.environ.setdefault("LLM_JSON_MAX_TOKENS", "16384")
    seed = set_seeds(args.seed)
    tasks = make_tasks(args.n_real, args.n_synthetic, seed)
    for t in tasks:
        t["truth"] = truth(t)
    tasks = [t for t in tasks if t["truth"]["status"] in ("on_track", "off_track")]
    print(f"{len(tasks)} tasks ({sum(t['source'] == 'real' for t in tasks)} real, "
          f"{sum(t['source'] == 'synthetic' for t in tasks)} synthetic); model {llm.active_model()}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        answers = list(pool.map(ask_llm, tasks))
    items = [{**t, "values": {str(k): v for k, v in t["values"].items()}, "llm": a} for t, a in zip(tasks, answers)]
    metrics = {"all": score(items), "real": score([i for i in items if i["source"] == "real"]),
               "synthetic": score([i for i in items if i["source"] == "synthetic"]),
               "python_checker": {"status_accuracy": 1.0, "note": "ground truth by construction"}}
    path = write_results(args.experiment, metrics=metrics,
                         config={"n_real": args.n_real, "n_synthetic": args.n_synthetic, "llm": llm.active_model(),
                                 "max_output_tokens": int(os.environ["LLM_JSON_MAX_TOKENS"])},
                         n=len(items), seed=seed, per_item=items)
    m = metrics["all"]
    print(f"LLM status accuracy {m['status_accuracy']['value']:.3f} {[round(x, 3) for x in m['status_accuracy']['ci95']]}; "
          f"invalid {m['invalid']} {m['invalid_reasons']}")
    for q in QUANTITIES:
        if q in m:
            print(f"  {q:<17} median rel. error {m[q]['median_rel_error']:.4f}; within 1%: {m[q]['share_within_1pct']:.0%}; "
                  f">10% off: {m[q]['share_over_10pct']:.0%}")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
