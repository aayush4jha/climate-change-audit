"""Parse-only dry run over the BRSR corpus: catch format problems before indexing.

    python -m scripts.check_corpus [--manifest data/raw/brsr/manifest.csv]

For every report: PDF extraction + chunking (no embeddings, no LLM), Section A
metadata, company resolution, BRSR section tagging and climate metric rows.
Prints one line per report and writes data/raw/brsr/check_corpus.csv. The
columns that matter: company_ok (ISIN resolved), fy (detected or from the
manifest), scope1/scope2 (a primary row exists for the reporting year).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import brsr, companies  # noqa: E402
from src.chunker import chunk_pdf  # noqa: E402
from src.climate import extract_document_metric_rows  # noqa: E402
from src.ingest import extract_pdf  # noqa: E402

FIELDS = ["path", "company_ok", "isin", "name", "cin", "fy", "fy_source", "pages", "chunks", "brsr_chunks",
          "metric_rows", "scope1", "scope2", "fy_inferred_rows", "error"]


def check(pdf: Path, manifest_fy: str, symbol: str = "") -> dict:
    pages = extract_pdf(pdf, with_images=False, doc_id="check")
    chunks = chunk_pdf(pdf, pages)
    meta = brsr.extract_report_metadata([p.text for p in pages])
    fy = meta["fiscal_year"] or manifest_fy
    company = (companies.lookup(nse_symbol=symbol) if symbol else None) or \
        companies.lookup(cin=meta["cin"] or None, name=meta["company_name"] or None)
    stamped = brsr.assign_brsr_sections(chunks)
    rows = extract_document_metric_rows(chunks, pages, fy or None, company.isin if company else "")
    have = {(r["metric"], r["fiscal_year"]) for r in rows if r["is_primary"]}
    return {"company_ok": bool(company), "isin": company.isin if company else "", "name": meta["company_name"],
            "cin": meta["cin"], "fy": fy, "fy_source": "report" if meta["fiscal_year"] else "manifest",
            "pages": len(pages), "chunks": len(chunks), "brsr_chunks": stamped, "metric_rows": len(rows),
            "scope1": ("scope1_emissions", fy) in have, "scope2": ("scope2_emissions", fy) in have,
            "fy_inferred_rows": sum(r.get("fy_inferred", False) for r in rows), "error": ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "raw" / "brsr" / "manifest.csv"))
    args = ap.parse_args()
    manifest = Path(args.manifest)
    entries = list(csv.DictReader(open(manifest, encoding="utf-8")))
    out_rows = []
    for i, e in enumerate(entries, 1):
        pdf = manifest.parent / e["path"]
        try:
            r = check(pdf, e.get("fiscal_year", ""), e["path"].split("/")[0] if "/" in e["path"] else "")
        except Exception as exc:
            r = {f: "" for f in FIELDS} | {"error": f"{type(exc).__name__}: {exc}"[:200]}
        r["path"] = e["path"]
        out_rows.append(r)
        flag = "" if (r.get("company_ok") and r.get("scope1") and r.get("scope2")) else "  <--"
        print(f"[{i:>2}/{len(entries)}] {e['path']:<38} company={'ok' if r.get('company_ok') else 'NO'} "
              f"fy={r.get('fy')}({r.get('fy_source')}) brsr={r.get('brsr_chunks')} rows={r.get('metric_rows')} "
              f"s1={r.get('scope1')} s2={r.get('scope2')} {r.get('error')}{flag}", flush=True)
    out = manifest.with_name("check_corpus.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    ok = sum(bool(r.get("company_ok")) for r in out_rows)
    s12 = sum(bool(r.get("scope1")) and bool(r.get("scope2")) for r in out_rows)
    print(f"\ncompany resolved {ok}/{len(out_rows)}; Scope 1+2 for reporting year {s12}/{len(out_rows)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
