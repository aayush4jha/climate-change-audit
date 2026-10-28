"""Annotation workflow for the BRSR claim dataset (guideline: data/annotation/guidelines.md).

  export   a batch of claims for annotation, in the sheet format of guideline §9:
           stratified across companies and fiscal years, evidence attached, and
           WITHOUT the pipeline's verdict (annotators must not be anchored by it)

               python -m eval.annotation export --n 50 --out data/annotation/pilot_v1.csv

  agree    inter-annotator agreement between two filled copies of the same batch:
           Cohen's kappa for is_claim, vague and verdict, exact agreement per field,
           and a disagreement sheet for adjudication

               python -m eval.annotation agree pilot_v1_AJ.csv pilot_v1_NB.csv

  score    pipeline vs adjudicated gold: verdict macro-F1 and per-class F1,
           precision of Contradicted (the false-accusation rate), vague F1 and
           claim precision, each with a bootstrap 95% CI

               python -m eval.annotation score data/annotation/gold_v1.csv [--guards id+span+nli]

Agreement is computed on the label each step actually asks: verdict only where
both annotators said is_claim = y, so a disagreement at step 1 is not counted
twice.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

FIELDS = ["claim_type", "scope", "baseline_year", "target_year", "metric", "value", "unit",
          "is_quantified", "is_conditional", "relies_on_offsets"]
ANNOTATOR_COLS = ["is_claim", "vague", "verdict", "evidence_ids", "quote", "confidence", "unsure", "notes", "annotator"]
VERDICTS = ["Supported", "Contradicted", "Unverifiable", "Vague"]


# ------------------------------------------------------------------ helpers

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


def _norm(v: str) -> str:
    v = (v or "").strip().lower()
    return {"yes": "y", "true": "y", "no": "n", "false": "n", "": ""}.get(v, v)


def _verdict(v: str) -> str:
    v = (v or "").strip().lower()
    return next((x for x in VERDICTS if x.lower() == v), "")


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    """Cohen's kappa for two raters over the same items (None if undefined)."""
    if not a or len(a) != len(b):
        return None
    n = len(a)
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    if pe == 1.0:
        return 1.0 if po == 1.0 else None
    return (po - pe) / (1 - pe)


def _read(path: Path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ export

def _evidence_text(bundle: Optional[dict], limit: int = 8) -> str:
    if not bundle:
        return "(no evidence bundle)"
    lines = []
    for source in ("report", "registry", "news"):
        for e in (bundle.get("evidence") or {}).get(source, [])[: limit]:
            text = " ".join(e["text"].split())
            if source == "report" and "Original Table:" in e["text"]:
                text = " ".join(e["text"].split("Original Table:", 1)[1].split())
            elif source == "report" and "Source Text:" in e["text"]:
                text = " ".join(e["text"].split("Source Text:", 1)[1].split())
            lines.append(f"[{e['evidence_id']}] ({e.get('date') or 'n.d.'}) {text[:700]}")
    none = bundle.get("none_found") or []
    if none:
        lines.append(f"(no evidence found in: {', '.join(none)})")
    return "\n\n".join(lines)


def cmd_export(args) -> int:
    from src import companies, service
    from src.claims.extract import source_prose
    from src.claims.pipeline import load_chunks, load_claims

    seed = set_seeds(args.seed)
    by_company: Dict[str, list] = defaultdict(list)
    for meta in service.list_documents():
        doc_dir = service.STORAGE / meta.id
        claims = load_claims(doc_dir)
        if not claims:
            continue
        chunks = {c.chunk_id: c for c in load_chunks(doc_dir)}
        bundles = {}
        if (doc_dir / "evidence.jsonl").exists():
            bundles = {b["claim_id"]: b for b in map(json.loads, (doc_dir / "evidence.jsonl").read_text().splitlines())}
        for c in claims:
            if args.require_evidence and c.claim_id not in bundles:
                continue
            chunk = chunks.get(c.source_chunk_id)
            by_company[c.company_id or meta.id].append((c, source_prose(chunk.text)[:1500] if chunk else "",
                                                        bundles.get(c.claim_id), meta))
    if not by_company:
        print("no claims found — run the pipeline first")
        return 1

    # round-robin over companies so a few long reports cannot dominate the batch
    rng = random.Random(seed)
    pools = {k: rng.sample(v, len(v)) for k, v in by_company.items()}
    order = sorted(pools)
    rng.shuffle(order)
    picked = []
    while len(picked) < args.n and any(pools.values()):
        for k in order:
            if pools[k] and len(picked) < args.n:
                picked.append(pools[k].pop())
    rng.shuffle(picked)

    header = ["item", "claim_id", "company", "fiscal_year", "page", "verbatim_span", "context"]
    for f in FIELDS:
        header += [f, f"gold_{f}"]
    header += ["evidence"] + ANNOTATOR_COLS
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for i, (c, context, bundle, meta) in enumerate(picked, 1):
            company = companies.lookup(isin=c.company_id) if c.company_id else None
            row = {"item": i, "claim_id": c.claim_id, "company": company.name if company else (meta.company_name or ""),
                   "fiscal_year": c.fiscal_year, "page": c.page, "verbatim_span": c.verbatim_span, "context": context,
                   "evidence": _evidence_text(bundle)}
            for f in FIELDS:
                row[f], row[f"gold_{f}"] = _fmt(getattr(c, f)), ""
            for col in ANNOTATOR_COLS:
                row[col] = ""
            w.writerow(row)
    comps = Counter(r[0].company_id for r in picked)
    print(f"wrote {len(picked)} items from {len(comps)} companies -> {out}\n"
          f"Give each annotator a copy named <stem>_<initials>.csv; the pipeline verdict is deliberately not included.")
    return 0


# ------------------------------------------------------------------ agree

def cmd_agree(args) -> int:
    seed = set_seeds()
    a_rows = {r["claim_id"]: r for r in _read(Path(args.sheet_a))}
    b_rows = {r["claim_id"]: r for r in _read(Path(args.sheet_b))}
    common = [cid for cid in a_rows if cid in b_rows
              and _norm(a_rows[cid].get("is_claim")) and _norm(b_rows[cid].get("is_claim"))]
    if not common:
        print("no items labelled by both annotators")
        return 1

    def pairs(pred) -> tuple:
        xs = [cid for cid in common if pred(a_rows[cid]) and pred(b_rows[cid])]
        return xs

    out: Dict[str, dict] = {}
    ic_a = [_norm(a_rows[c]["is_claim"]) for c in common]
    ic_b = [_norm(b_rows[c]["is_claim"]) for c in common]
    out["is_claim"] = {"kappa": cohen_kappa(ic_a, ic_b), "agreement": float(np.mean([x == y for x, y in zip(ic_a, ic_b)])),
                       "n": len(common)}
    both_claim = pairs(lambda r: _norm(r["is_claim"]) == "y")
    for label, get in (("vague", lambda r: _norm(r.get("vague"))), ("verdict", lambda r: _verdict(r.get("verdict")))):
        items = [c for c in both_claim if get(a_rows[c]) and get(b_rows[c])]
        xa, xb = [get(a_rows[c]) for c in items], [get(b_rows[c]) for c in items]
        out[label] = {"kappa": cohen_kappa(xa, xb), "agreement": float(np.mean([x == y for x, y in zip(xa, xb)])) if items else None,
                      "n": len(items), "labels_a": dict(Counter(xa)), "labels_b": dict(Counter(xb))}
    field_agree = {}
    for f in FIELDS:
        vals = []
        for c in both_claim:
            ga = a_rows[c].get(f"gold_{f}", "").strip() or a_rows[c].get(f, "")
            gb = b_rows[c].get(f"gold_{f}", "").strip() or b_rows[c].get(f, "")
            vals.append(_norm(ga) == _norm(gb))
        field_agree[f] = float(np.mean(vals)) if vals else None
    out["fields_exact_agreement"] = field_agree
    out["target_kappa"] = 0.6
    out["meets_target"] = all((out[k]["kappa"] or 0) >= 0.6 for k in ("is_claim", "vague", "verdict"))

    disagree_path = Path(args.sheet_a).with_name(Path(args.sheet_a).stem.rsplit("_", 1)[0] + "_disagreements.csv")
    with open(disagree_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_id", "verbatim_span", "label", "annotator_a", "annotator_b", "notes_a", "notes_b", "resolution"])
        for c in common:
            ra, rb = a_rows[c], b_rows[c]
            for label, norm in (("is_claim", _norm), ("vague", _norm), ("verdict", _verdict)):
                va, vb = norm(ra.get(label)), norm(rb.get(label))
                if va and vb and va != vb:
                    w.writerow([c, ra["verbatim_span"][:300], label, va, vb, ra.get("notes", ""), rb.get("notes", ""), ""])

    path = write_results("annotation_agreement", metrics=out,
                         config={"sheet_a": args.sheet_a, "sheet_b": args.sheet_b}, n=len(common), seed=seed)
    for k in ("is_claim", "vague", "verdict"):
        kap = out[k]["kappa"]
        print(f"{k:<9} kappa {'n/a' if kap is None else f'{kap:.2f}'}  agreement {out[k]['agreement'] or 0:.0%}  (n={out[k]['n']})")
    print(f"target kappa >= 0.6 on all three: {'MET' if out['meets_target'] else 'not yet'}")
    print(f"disagreements for adjudication -> {disagree_path}\nresults -> {path}")
    return 0


# ------------------------------------------------------------------ score

def _f1(gold: List[str], pred: List[str], label: str) -> Dict[str, float]:
    tp = sum(g == label and p == label for g, p in zip(gold, pred))
    fp = sum(g != label and p == label for g, p in zip(gold, pred))
    fn = sum(g == label and p != label for g, p in zip(gold, pred))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn, "predicted": tp + fp}


def macro_f1(pairs: np.ndarray, labels: Sequence[str]) -> float:
    present = [l for l in labels if (pairs[:, 0] == l).any() or (pairs[:, 1] == l).any()]
    return float(np.mean([_f1(list(pairs[:, 0]), list(pairs[:, 1]), l)["f1"] for l in present])) if present else 0.0


def cmd_score(args) -> int:
    from src import service

    seed = set_seeds()
    gold = {r["claim_id"]: r for r in _read(Path(args.gold)) if _norm(r.get("is_claim"))}
    preds: Dict[str, dict] = {}
    for meta in service.list_documents():
        p = service.STORAGE / meta.id / f"verdicts_{args.guards}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                v = json.loads(line)
                preds[v["claim_id"]] = v
    claim_rows = [r for r in gold.values() if _norm(r["is_claim"]) == "y"]
    scored = [r for r in claim_rows if r["claim_id"] in preds and _verdict(r.get("verdict"))]
    if not scored:
        print("no gold claims with pipeline verdicts — check --guards and that the pipeline ran")
        return 1

    g = [_verdict(r["verdict"]) for r in scored]
    p = [preds[r["claim_id"]]["final_verdict"] for r in scored]
    pairs = np.array(list(zip(g, p)))
    v, lo, hi = bootstrap_ci(pairs, metric=lambda a: macro_f1(a, VERDICTS))
    per_class = {l: _f1(g, p, l) for l in VERDICTS}
    contra = per_class["Contradicted"]
    vg = [_norm(r.get("vague")) == "y" for r in scored]
    vp = [bool(preds[r["claim_id"]].get("vague_flag")) for r in scored]
    metrics = {
        "verdict_macro_f1": {"value": v, "ci95": [lo, hi]},
        "verdict_accuracy": float(np.mean([x == y for x, y in zip(g, p)])),
        "per_class": per_class,
        "contradicted_precision": contra["precision"],      # share of accusations that were right
        "vague_f1": _f1(["y" if x else "n" for x in vg], ["y" if x else "n" for x in vp], "y"),
        "claim_precision": sum(_norm(r["is_claim"]) == "y" for r in gold.values()) / len(gold),
        "confusion": {gl: {pl: int(sum(a == gl and b == pl for a, b in zip(g, p))) for pl in VERDICTS} for gl in VERDICTS},
    }
    from src.claims.vagueness import VaguenessModel
    path = write_results("verdicts_brsr", metrics=metrics,
                         config={"gold": args.gold, "guards": args.guards,
                                 "vagueness_model": VaguenessModel.load().model_id},
                         n=len(scored), split=args.split, seed=seed,
                         per_item=[{"claim_id": r["claim_id"], "gold": a, "pred": b} for r, a, b in zip(scored, g, p)])
    print(f"verdict macro-F1 {v:.3f} [{lo:.3f}, {hi:.3f}]  accuracy {metrics['verdict_accuracy']:.3f}  "
          f"Contradicted precision {contra['precision']}  (n={len(scored)})\n-> {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=50)
    e.add_argument("--seed", type=int, default=13)
    e.add_argument("--out", default="data/annotation/pilot_v1.csv")
    e.add_argument("--require-evidence", action="store_true", help="only claims that already have an evidence bundle")
    a = sub.add_parser("agree")
    a.add_argument("sheet_a")
    a.add_argument("sheet_b")
    s = sub.add_parser("score")
    s.add_argument("gold")
    s.add_argument("--guards", default="id+span+nli")
    s.add_argument("--split", default="all")
    args = ap.parse_args()
    return {"export": cmd_export, "agree": cmd_agree, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
