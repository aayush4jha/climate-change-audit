"""Phase 5 evaluation and training for the vagueness score.

  specificity   component benchmark: the ClimateBERT specificity classifier on
                climatebert/climate_specificity (test split), F1 with CIs

                    python -m eval.vagueness_eval specificity

  export        labelling sheet of extracted claims (one column, vague = y / n)

                    python -m eval.vagueness_eval export --out data/annotation/vagueness_v1.csv

  fit           train the logistic regression on the DEV companies of a labelled
                sheet, choose the Vague threshold on dev (max F1), then score the
                TEST companies once: P / R / F1 for Vague, ECE, reliability
                diagram. Saves data/models/vagueness_lr.json, which
                score_claims() then uses instead of the uncalibrated fallback.

                    python -m eval.vagueness_eval fit data/annotation/vagueness_v1.csv

Splits are by company, not by claim (plan D.4): a company's claims are all dev
or all test, so the model is never tested on a company it was tuned on. The
split is seeded and the dev/test company lists are written to the results file.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from eval.calibration import ece, reliability_diagram
from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci


def prf(pairs: np.ndarray) -> Tuple[float, float, float]:
    gold, pred = pairs[:, 0], pairs[:, 1]
    tp = float(((gold == 1) & (pred == 1)).sum())
    p = tp / pred.sum() if pred.sum() else 0.0
    r = tp / gold.sum() if gold.sum() else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _ci_metrics(gold: List[int], pred: List[int]) -> Dict[str, dict]:
    pairs = np.stack([np.asarray(gold), np.asarray(pred)], axis=1)
    out = {}
    for i, name in enumerate(("precision", "recall", "f1")):
        v, lo, hi = bootstrap_ci(pairs, metric=lambda a, i=i: prf(a)[i])
        out[name] = {"value": v, "ci95": [lo, hi]}
    return out


# --------------------------------------------------------------------- specificity

def cmd_specificity(args) -> int:
    from datasets import load_dataset
    from src.claims.vagueness import SPECIFICITY_MODEL, default_scorers

    seed = set_seeds()
    test = load_dataset("climatebert/climate_specificity", revision=args.revision)["test"]
    probs = default_scorers()["specificity_p"](list(test["text"]))
    gold = list(test["label"])                     # 1 = specific
    pred = [int(p >= 0.5) for p in probs]
    metrics = {"specific": _ci_metrics(gold, pred),
               "non_specific": _ci_metrics([1 - g for g in gold], [1 - p for p in pred]),
               "ece": ece(probs, gold)}
    metrics["macro_f1"] = (metrics["specific"]["f1"]["value"] + metrics["non_specific"]["f1"]["value"]) / 2
    path = write_results("vagueness_specificity", metrics=metrics,
                         config={"dataset": "climatebert/climate_specificity", "model": SPECIFICITY_MODEL,
                                 "threshold": 0.5}, n=len(gold), split="test", seed=seed)
    print(f"specific F1 {metrics['specific']['f1']['value']:.3f}  macro-F1 {metrics['macro_f1']:.3f}  "
          f"ECE {metrics['ece']:.3f}  → {path}")
    return 0


# --------------------------------------------------------------------- export

def cmd_export(args) -> int:
    from src import service
    from src.claims.pipeline import load_claims
    from src.claims.vagueness import score_claims

    claims = []
    for meta in service.list_documents():
        claims.extend(load_claims(service.STORAGE / meta.id))
    if not claims:
        print("no claims — run python -m scripts.extract_claims first")
        return 1
    score_claims(claims)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_id", "company_id", "fiscal_year", "page", "claim_type", "verbatim_span",
                    "vague", "notes", "features_json"])
        for c in claims:
            w.writerow([c.claim_id, c.company_id, c.fiscal_year, c.page, c.claim_type, c.verbatim_span,
                        "", "", json.dumps(c.vagueness_features)])
    print(f"wrote {len(claims)} claims -> {out}  (fill the `vague` column with y / n)")
    return 0


# --------------------------------------------------------------------- fit

def split_companies(companies: List[str], dev_share: float, seed: int) -> Tuple[List[str], List[str]]:
    """Seeded company-level split; at least one company on each side."""
    comps = sorted(set(companies))
    if len(comps) < 2:
        raise ValueError("need claims from at least 2 companies for a company-level split")
    random.Random(seed).shuffle(comps)
    n_dev = min(max(1, round(dev_share * len(comps))), len(comps) - 1)
    return sorted(comps[:n_dev]), sorted(comps[n_dev:])


def load_sheet(path: Path) -> List[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = (r.get("vague") or "").strip().lower()
            if v in ("y", "yes", "1", "true", "n", "no", "0", "false"):
                from src.claims.vagueness import text_features
                f = json.loads(r["features_json"])
                rows.append({**r, "label": int(v in ("y", "yes", "1", "true")),
                             "features": {**text_features(r.get("verbatim_span", "")), **f}})
    return rows


def best_threshold(probs: List[float], gold: List[int]) -> float:
    best, best_f = 0.5, -1.0
    for t in sorted(set(round(p, 4) for p in probs)):
        f = prf(np.stack([np.asarray(gold), (np.asarray(probs) >= t).astype(int)], axis=1))[2]
        if f > best_f:
            best, best_f = t, f
    return best


def cmd_fit(args) -> int:
    from sklearn.linear_model import LogisticRegression
    from src.claims.vagueness import FEATURES, VaguenessModel

    seed = set_seeds(args.seed)
    rows = load_sheet(Path(args.sheet))
    dev_c, test_c = split_companies([r["company_id"] for r in rows], args.dev_share, seed)
    dev = [r for r in rows if r["company_id"] in dev_c]
    test = [r for r in rows if r["company_id"] in test_c]
    if len({r["label"] for r in dev}) < 2:
        print("dev split has only one class — label more claims")
        return 1

    X = lambda rs: np.array([[r["features"][f] for f in FEATURES] for r in rs])
    y = lambda rs: np.array([r["label"] for r in rs])
    lr = LogisticRegression(C=args.C, max_iter=1000, random_state=seed).fit(X(dev), y(dev))
    dev_probs = lr.predict_proba(X(dev))[:, 1].tolist()
    threshold = best_threshold(dev_probs, y(dev).tolist())

    model = VaguenessModel(
        coef={f: float(c) for f, c in zip(FEATURES, lr.coef_[0])}, intercept=float(lr.intercept_[0]),
        threshold=threshold, model_id=f"lr-{Path(args.sheet).stem}-f{len(FEATURES)}-seed{seed}",
        provenance={"sheet": args.sheet, "dev_companies": dev_c, "n_dev": len(dev), "C": args.C},
    )

    test_probs = lr.predict_proba(X(test))[:, 1].tolist() if test else []
    metrics = {"threshold": threshold, "dev": {"n": len(dev), "ece": ece(dev_probs, y(dev).tolist())}}
    if test:
        gold = y(test).tolist()
        metrics["test"] = {"n": len(test), **_ci_metrics(gold, [int(p >= threshold) for p in test_probs]),
                           "ece": ece(test_probs, gold)}
        # same test companies: the uncalibrated fallback, ClimateBERT specificity alone, always-vague
        fallback = VaguenessModel()
        metrics["baselines"] = {
            "heuristic_fallback": _ci_metrics(gold, [int(fallback.score(r["features"]) >= 0.5) for r in test]),
            "specificity_only": _ci_metrics(gold, [int(r["features"]["specificity_p"] < 0.5) for r in test]),
            "always_vague": _ci_metrics(gold, [1] * len(test)),
        }
    metrics["coefficients"] = model.coef

    path = write_results("vagueness_fit", metrics=metrics,
                         config={"sheet": args.sheet, "dev_share": args.dev_share, "C": args.C,
                                 "dev_companies": dev_c, "test_companies": test_c, "features": FEATURES},
                         n=len(rows), split="dev+test", seed=seed)
    if test:
        reliability_diagram(test_probs, y(test).tolist(), path.with_suffix(".png"), title="Vagueness (test)")
    if not args.dry_run:
        model.save()
    print(json.dumps({k: metrics[k] for k in metrics if k != "coefficients"}, indent=1)[:1500])
    print(f"→ {path}" + ("" if args.dry_run else "   model saved to data/models/vagueness_lr.json"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("specificity")
    s.add_argument("--revision", default=None)
    e = sub.add_parser("export")
    e.add_argument("--out", default="data/annotation/vagueness_v1.csv")
    f = sub.add_parser("fit")
    f.add_argument("sheet")
    f.add_argument("--dev-share", type=float, default=0.3)
    f.add_argument("--C", type=float, default=1.0)
    f.add_argument("--seed", type=int, default=13)
    f.add_argument("--dry-run", action="store_true", help="evaluate without saving the model")
    args = ap.parse_args()
    return {"specificity": cmd_specificity, "export": cmd_export, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
