"""Index a corpus of reports through the same path as a UI upload.

    python -m scripts.index_corpus --manifest data/raw/brsr/manifest.csv

manifest.csv columns (only `path` is required; the rest override what is
detected from BRSR Section A):

    path,company_id,fiscal_year,report_type
    TATASTEEL/BRSR_2023-24.pdf,INE081A01020,2023-24,brsr

Paths are relative to the manifest. Documents are indexed one at a time, so
embedding runs never compete with each other. A summary CSV of what was
detected for every document (company, FY, BRSR chunks, metric rows) is written
next to the manifest for hand-checking — that is how mismatched company joins
get caught.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import companies, service  # noqa: E402

_SUMMARY_FIELDS = ["path", "doc_id", "status", "company_id", "company_name", "cin", "fiscal_year",
                   "report_type", "pages", "chunks", "brsr_chunks", "metric_rows", "error"]


def index_one(pdf: Path, metadata: dict, timeout_s: float, force: bool = False) -> service.DocMeta:
    meta = service.ingest_pdf(pdf.name, pdf.read_bytes(), metadata=metadata, force=force)
    started = time.monotonic()
    while meta.status not in ("ready", "error"):
        if time.monotonic() - started > timeout_s:
            meta.status, meta.error = "error", f"timed out after {timeout_s:.0f}s"
            break
        time.sleep(2.0)
        meta = service.get_document(meta.id) or meta
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true", help="re-index documents that are already current")
    args = ap.parse_args()

    manifest = Path(args.manifest).resolve()
    with open(manifest, newline="", encoding="utf-8") as f:
        entries = list(csv.DictReader(f))

    summary = []
    for i, entry in enumerate(entries, 1):
        pdf = Path(entry["path"])
        pdf = pdf if pdf.is_absolute() else manifest.parent / pdf
        if not pdf.exists():
            print(f"[{i}/{len(entries)}] MISSING {pdf}")
            summary.append({"path": entry["path"], "status": "missing"})
            continue
        metadata = {k: v for k, v in entry.items() if k != "path" and v}
        # Reports are filed under data/raw/brsr/<NSE symbol>/ (verified by CIN at
        # collection time), so the folder is an authoritative company identifier —
        # sturdier than matching the free-text entity name in Section A.
        if not metadata.get("company_id") and "/" in entry["path"]:
            company = companies.lookup(nse_symbol=entry["path"].split("/")[0])
            if company:
                metadata["company_id"] = company.isin
        meta = index_one(pdf, metadata, args.timeout, force=args.force)
        print(f"[{i}/{len(entries)}] {meta.status:<6} {pdf.name}  company={meta.company_id or '?'} "
              f"fy={meta.fiscal_year or '?'} brsr_chunks={meta.brsr_chunks} metric_rows={meta.metric_rows}"
              + (f"  error={meta.error}" if meta.error else ""))
        summary.append({"path": entry["path"], "doc_id": meta.id,
                        **{k: getattr(meta, k) for k in _SUMMARY_FIELDS if hasattr(meta, k) and k != "path"}})

    out = manifest.with_name(manifest.stem + "_indexed.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)
    print(f"summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
