"""Build an evidence bundle for every extracted claim (pipeline stage 4).

    python -m scripts.build_evidence                 # every document with claims.jsonl
    python -m scripts.build_evidence --doc <doc_id>

Writes storage/<doc_id>/evidence.jsonl (one bundle per claim, see
src/evidence/bundle.py) and prints per-document coverage: how many claims got
evidence from each source. Set RERANK_BACKEND=local to re-score evidence with
the cross-encoder.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import companies, service  # noqa: E402
from src.claims.pipeline import load_claims  # noqa: E402
from src.evidence.bundle import build_bundle  # noqa: E402
from src.evidence.news_index import NewsIndex  # noqa: E402
from src.evidence.report_index import ReportIndex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", nargs="*", default=None)
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    report_index, news_index = ReportIndex.from_service(), NewsIndex()
    print(f"news file: {news_index.path or 'none'}")
    for meta in service.list_documents():
        if args.doc and meta.id not in args.doc:
            continue
        doc_dir = service.STORAGE / meta.id
        claims = load_claims(doc_dir)
        if not claims:
            continue
        company = companies.lookup(isin=meta.company_id) if meta.company_id else None
        rows = json.loads((doc_dir / "metric_rows.json").read_text()) if (doc_dir / "metric_rows.json").exists() else []
        coverage = Counter()
        with open(doc_dir / "evidence.jsonl", "w", encoding="utf-8") as fh:
            for claim in claims:
                bundle = build_bundle(claim, report_index, news_index,
                                      company_name=(company.aliases[0] if company and company.aliases else
                                                    company.name if company else ""), k_per_source=args.k,
                                      metric_rows=rows)
                fh.write(json.dumps(bundle, ensure_ascii=False) + "\n")
                for source, items in bundle["evidence"].items():
                    coverage[source] += bool(items)
        print(f"{meta.id}: {len(claims)} claims; with evidence — "
              + ", ".join(f"{s} {coverage[s]}/{len(claims)}" for s in ("report", "registry", "news")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
