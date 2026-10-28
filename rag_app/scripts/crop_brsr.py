"""Cut the BRSR section out of reports that embed it in a larger document.

    python -m scripts.crop_brsr

Some companies publish the BRSR only inside an annual or sustainability report
(HDFC Bank: pages 524-573 of 585). Indexing the whole document wastes
embedding time and breaks Section A detection, which looks at the first pages.
Each range below was located by hand-checked rules — start = the "Section A:
General Disclosures" page, end = the last page mentioning Principle 9 (the
final BRSR principle) + 4 pages for its leadership indicators — and is fixed
here so the cut is reproducible. The source file is kept; the crop is written
as BRSR_<FY>.pdf and data/raw/brsr/manifest.csv is pointed at it.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
BRSR = ROOT / "data" / "raw" / "brsr"

# (source file, first page, last page) — 1-indexed, inclusive
CROPS = [
    ("HDFCBANK/BRSR_2023-24_annual_report.pdf", 524, 573),
    ("HINDUNILVR/BRSR_2023-24_annual_report.pdf", 76, 110),
    ("INFY/BRSR_2023-24_annual_report.pdf", 131, 179),
    ("SBIN/BRSR_2023-24_sustainability_report.pdf", 77, 110),
]


def main() -> int:
    sbi_full = BRSR / "SBIN" / "BRSR_2023-24_sustainability_report.pdf"
    sbi_orig = BRSR / "SBIN" / "BRSR_2023-24.pdf"
    if not sbi_full.exists() and sbi_orig.exists():
        sbi_orig.rename(sbi_full)                      # keep the 124-page original under a clear name

    renamed = {}
    for src, first, last in CROPS:
        src_path = BRSR / src
        if not src_path.exists():
            print(f"missing {src}")
            continue
        doc = pymupdf.open(src_path)
        last = min(last, doc.page_count)
        out = pymupdf.open()
        out.insert_pdf(doc, from_page=first - 1, to_page=last - 1)
        dest = src_path.parent / f"BRSR_{src_path.stem.split('_')[1]}.pdf"
        out.save(dest)
        renamed[src] = str(dest.relative_to(BRSR))
        print(f"{src}: pages {first}-{last} -> {dest.relative_to(BRSR)} ({last - first + 1} pages)")

    manifest = BRSR / "manifest.csv"
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    for r in rows:
        r["path"] = renamed.get(r["path"], r["path"])
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "company_id", "fiscal_year", "report_type"])
        w.writeheader()
        w.writerows(rows)
    print(f"manifest updated: {sum(r['path'] in renamed.values() for r in rows)} rows point at crops")
    return 0


if __name__ == "__main__":
    sys.exit(main())
