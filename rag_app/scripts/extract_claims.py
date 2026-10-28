"""Run claim extraction over indexed reports (pipeline stage 2).

    python -m scripts.extract_claims                       # every ready BRSR / sustainability report
    python -m scripts.extract_claims --doc <doc_id> ...    # specific documents
    python -m scripts.extract_claims --all-types           # include annual reports and other PDFs
    python -m scripts.extract_claims --max-candidates 40   # cap LLM cost while iterating

Writes storage/<doc_id>/claims.jsonl and claims_stats.json, and prints one line
per document. Documents that already have claims.jsonl are skipped unless
--force is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import service  # noqa: E402
from src.claims import pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", nargs="*", default=None)
    ap.add_argument("--all-types", action="store_true")
    ap.add_argument("--max-candidates", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="documents processed concurrently (LLM calls are I/O-bound)")
    args = ap.parse_args()

    metas = [m for m in service.list_documents() if m.status == "ready"]
    if args.doc:
        metas = [m for m in metas if m.id in set(args.doc)]
    elif not args.all_types:
        metas = [m for m in metas if m.report_type in ("brsr", "sustainability")]
    if not metas:
        print("no matching ready documents (use --all-types or --doc)")
        return 1

    def run(meta) -> None:
        doc_dir = service.STORAGE / meta.id
        if (doc_dir / "claims.jsonl").exists() and not args.force:
            print(f"skip   {meta.id} (claims.jsonl exists; --force to redo)", flush=True)
            return
        try:
            pipeline.run_document(
                doc_dir, company_id=meta.company_id, fiscal_year=meta.fiscal_year,
                min_score=args.threshold, max_candidates=args.max_candidates,
                on_progress=None if args.workers > 1 else
                lambda n, total: print(f"\r  chunk {n}/{total}", end="", flush=True),
            )
        except Exception as exc:
            print(f"FAILED {meta.id}: {type(exc).__name__}: {exc}", flush=True)
            return
        s = json.loads((doc_dir / "claims_stats.json").read_text(encoding="utf-8"))
        print(f"\rdone   {meta.id}: {s['claims']} claims "
              f"({s['claims_before_dedup']} before dedup, {s['extraction']['candidates']} candidates, "
              f"span validity {s['extraction']['span_validity']}, {s['seconds']}s)", flush=True)

    if args.workers > 1:
        from src.claims import detect, vagueness
        detect._default_scorer()                     # load shared models once, before threads start
        vagueness.default_scorers()["specificity_p"](["warm up"])
        vagueness.default_scorers()["commitment_p"](["warm up"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, metas))
    return 0


if __name__ == "__main__":
    sys.exit(main())
