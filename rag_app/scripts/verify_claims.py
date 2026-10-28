"""Verify every extracted claim (pipeline stages 5 + hallucination controls).

    python -m scripts.verify_claims                        # all guards on (default config)
    python -m scripts.verify_claims --guards none          # ablation: every guard off
    python -m scripts.verify_claims --consistency 3 --abstain 0.6

Needs claims.jsonl and evidence.jsonl (scripts/extract_claims, scripts/build_evidence).
For each claim: numeric check -> LLM judge -> guards. Writes
storage/<doc_id>/verdicts_<guard config>.jsonl, so runs with different guard
settings sit side by side for the RQ4 comparison, and prints the verdict
distribution per document.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import service  # noqa: E402
from src.claims.pipeline import load_claims  # noqa: E402
from src.verify.guards import GuardConfig, judge_with_guards  # noqa: E402
from src.verify.numeric_check import check_target  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", nargs="*", default=None)
    ap.add_argument("--guards", choices=["all", "none"], default="all")
    ap.add_argument("--consistency", type=int, default=1)
    ap.add_argument("--abstain", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = GuardConfig() if args.guards == "all" else GuardConfig.all_off()
    if args.guards == "all":
        cfg.consistency_runs, cfg.abstain_threshold = args.consistency, args.abstain

    for meta in service.list_documents():
        if args.doc and meta.id not in args.doc:
            continue
        doc_dir = service.STORAGE / meta.id
        claims = load_claims(doc_dir)
        ev_path = doc_dir / "evidence.jsonl"
        if not claims or not ev_path.exists():
            continue
        bundles = {b["claim_id"]: b for b in map(json.loads, ev_path.read_text(encoding="utf-8").splitlines())}
        rows = json.loads((doc_dir / "metric_rows.json").read_text(encoding="utf-8")) \
            if (doc_dir / "metric_rows.json").exists() else []

        def verify(claim):
            numeric = check_target(claim, rows).to_dict() if claim.claim_type in ("pct_reduction", "intensity") else None
            rec = judge_with_guards(claim, bundles[claim.claim_id], numeric, cfg)
            rec["numeric_check"] = numeric
            return rec

        todo = [c for c in claims if c.claim_id in bundles]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(verify, todo))
        out = doc_dir / f"verdicts_{cfg.name()}.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"{meta.id} [{cfg.name()}]: final {dict(Counter(r['final_verdict'] for r in records))}; "
              f"judge {dict(Counter(r['judge_verdict'] for r in records))}; "
              f"demoted by guards {sum(any(g['action'] == 'demoted' for g in r['guard_log']) for r in records)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
