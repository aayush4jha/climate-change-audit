"""Re-apply a guard configuration to stored judge outputs, without calling the judge again.

Each verdict record keeps the judge's output (verdict, rationale, cited ids, quotes, confidence), so a
new deterministic guard, or a new stage-3 vague flag, can be applied to a finished verify run:

    python -m scripts.reapply_guards --from id+span+nli --restate --arith
        -> storage/<doc>/verdicts_id+span+nli+arith+restate.jsonl

The vague flag comes from the claims as they are now (re-run scripts.score_vagueness first if the
vagueness model changed). Quotes in the stored record are those that survived the source run's span
check; id and span are idempotent, so this equals a fresh run whenever the source run had them on.
Self-consistency needs the extra judge runs, which a single-run record does not have.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import service  # noqa: E402
from src.claims.pipeline import load_claims  # noqa: E402
from src.verify.guards import GuardConfig, apply_guards  # noqa: E402
from src.verify.judge import JudgeOutput  # noqa: E402
from src.verify.numeric_check import check_target  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="source", default="id+span+nli", help="verdict run to read judge outputs from")
    ap.add_argument("--restate", action="store_true", help="control 12: no restatement-only verdicts")
    ap.add_argument("--arith", action="store_true", help="control 5a: arithmetic-verified sentences pass NLI")
    ap.add_argument("--no-nli", action="store_true")
    args = ap.parse_args()
    cfg = GuardConfig(nli=not args.no_nli, restatement=args.restate, nli_arith=args.arith)
    if cfg.name() == args.source:
        print("target configuration equals the source run; nothing to do")
        return 1

    from eval.rq4_guards import cached_nli
    nli = cached_nli()
    totals = Counter()
    for meta in service.list_documents():
        d = service.STORAGE / meta.id
        src = d / f"verdicts_{args.source}.jsonl"
        if not src.exists() or not (d / "evidence.jsonl").exists():
            continue
        claims = {c.claim_id: c for c in load_claims(d)}
        bundles = {b["claim_id"]: b for b in map(json.loads, (d / "evidence.jsonl").read_text().splitlines())}
        rows = json.loads((d / "metric_rows.json").read_text()) if (d / "metric_rows.json").exists() else []
        out = []
        for line in src.read_text().splitlines():
            old = json.loads(line)
            c = claims.get(old["claim_id"])
            if c is None or c.claim_id not in bundles:
                continue
            runs = [None] if old.get("judge_failed") else [JudgeOutput(
                verdict=old["judge_verdict"], rationale=old["rationale"][:6], evidence_ids=old["evidence_ids"],
                quotes=old["quotes"], confidence=old["confidence"])]
            numeric = check_target(c, rows).to_dict() if c.claim_type in ("pct_reduction", "intensity") else None
            rec = apply_guards(c, bundles[c.claim_id], numeric, runs, cfg, nli)
            rec["numeric_check"] = old.get("numeric_check")
            rec["reapplied_from"] = args.source
            out.append(rec)
            totals[rec["final_verdict"]] += 1
        dst = d / f"verdicts_{cfg.name()}.jsonl"
        tmp = dst.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in out))
        os.replace(tmp, dst)
    print(f"{cfg.name()} (from {args.source}): {dict(totals)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
