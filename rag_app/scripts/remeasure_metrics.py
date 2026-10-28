"""Re-run climate metric extraction for every indexed BRSR, without touching storage/.

    python -m scripts.remeasure_metrics                       # all BRSRs, tag "after"
    python -m scripts.remeasure_metrics --tag before --src-root /path/to/old/checkout
    python -m scripts.remeasure_metrics --docs BRSR_2022-23-bed02ae49857
    python -m scripts.remeasure_metrics --apply               # write storage/<doc_id>/metric_rows.json

metric_rows.json is built at indexing time from the raw (pre-enrichment) table
chunks, so measuring a change to table parsing or metric matching needs the PDF
re-parsed: PyMuPDF extraction + OpenDataLoader chunking + BRSR section tagging +
climate.extract_document_metric_rows — the same steps service._do_index runs,
minus image captioning, enrichment, summaries and embeddings.

Everything is read from storage/<doc_id>/ (source.pdf, meta.json, the stored
metric_rows.json as the "stored" baseline) and written to
<out>/<tag>/<doc_id>.json. OpenDataLoader output does not depend on this
project's code, so it is cached in <out>/_odl_cache/ and reused across runs.

Coverage = reports with a primary scope1_emissions AND scope2_emissions row for
the reporting FY (meta.fiscal_year). Printed for the stored rows, for this run,
and for every other tag already present in <out>.

--apply is the only mode that writes to storage/: it replaces metric_rows.json
(and meta.json's metric_rows count) with this run's rows. Chunks, vectors and
claims are left as they are; metric rows are not referenced by chunk id
downstream (page is the citation), so no re-embedding is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

os.environ.setdefault("LOCAL_EMBED_DEVICE", "cpu")
os.environ.setdefault("RERANK_DEVICE", "cpu")
warnings.filterwarnings("ignore", category=FutureWarning)


def _atomic_write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _has_scope12(rows: list, fy: str) -> tuple[bool, bool]:
    have = {(r["metric"], r["fiscal_year"]) for r in rows if r.get("is_primary")}
    return ("scope1_emissions", fy) in have, ("scope2_emissions", fy) in have


def _odl_doc(pdf: Path, cache: Path) -> dict:
    """OpenDataLoader JSON for a PDF, cached on disk ({} on failure, also cached)."""
    from src.chunker import _load_opendataloader_json

    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        doc = _load_opendataloader_json(pdf)
    except Exception as exc:  # same fallback service._do_index takes via chunk_pdf
        print(f"   OpenDataLoader failed ({exc}); PyMuPDF chunks", flush=True)
        doc = {}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def extract_rows(doc_dir: Path, meta: dict, cache_dir: Path) -> list:
    """Metric rows for one indexed document, recomputed from its source.pdf."""
    from src import brsr
    from src.chunker import (DEFAULT_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS, _chunks_from_opendataloader,
                             chunk_pages)
    from src.climate import extract_document_metric_rows
    from src.ingest import extract_pdf

    doc_id = doc_dir.name
    pdf = doc_dir / "source.pdf"
    pages = extract_pdf(pdf, with_images=False, doc_id=doc_id)
    odl = _odl_doc(pdf, cache_dir / f"{doc_id}.json")
    chunks = None
    if odl:
        try:
            chunks = _chunks_from_opendataloader(doc=odl, pages=pages, max_chars=DEFAULT_CHUNK_CHARS,
                                                 overlap=DEFAULT_OVERLAP_CHARS, image_captions=None,
                                                 image_filenames=None)
        except Exception:
            chunks = None
    if chunks is None:
        chunks = chunk_pages(pages, max_chars=DEFAULT_CHUNK_CHARS, overlap=DEFAULT_OVERLAP_CHARS)
    if meta.get("report_type") == "brsr":
        brsr.assign_brsr_sections(chunks)
    return extract_document_metric_rows(chunks, pages, report_fy=meta.get("fiscal_year") or None,
                                        company_id=meta.get("company_id") or "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", default=str(ROOT / "storage"))
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics_remeasure"))
    ap.add_argument("--tag", default="after", help="sub-directory of --out for this run's rows")
    ap.add_argument("--src-root", default=str(ROOT), help="directory holding the `src` package to measure")
    ap.add_argument("--docs", nargs="*", help="only these doc_ids")
    ap.add_argument("--apply", action="store_true", help="write the new rows into storage/ (off by default)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.src_root).resolve()))
    import src  # noqa: F401  (resolve the package from --src-root before anything else imports it)
    print(f"src package: {Path(src.__file__).parent}", flush=True)

    storage, out = Path(args.storage), Path(args.out)
    run_dir, cache_dir = out / args.tag, out / "_odl_cache"
    run_dir.mkdir(parents=True, exist_ok=True)

    docs = []
    for d in sorted(p for p in storage.iterdir() if (p / "meta.json").exists() and (p / "source.pdf").exists()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta.get("report_type") == "brsr" and (not args.docs or d.name in args.docs):
            docs.append((d, meta))

    summary = []
    for i, (d, meta) in enumerate(docs, 1):
        fy = meta.get("fiscal_year") or ""
        stored = json.loads((d / "metric_rows.json").read_text(encoding="utf-8")) if (d / "metric_rows.json").exists() else []
        t0 = time.time()
        try:
            rows, err = extract_rows(d, meta, cache_dir), ""
        except Exception as exc:
            rows, err = [], f"{type(exc).__name__}: {exc}"[:200]
        (run_dir / f"{d.name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        s_old, s_new = _has_scope12(stored, fy), _has_scope12(rows, fy)
        summary.append({"doc_id": d.name, "company": (meta.get("company_name") or "")[:40], "fy": fy,
                        "stored_rows": len(stored), "rows": len(rows), "stored_s12": all(s_old),
                        "s1": s_new[0], "s2": s_new[1], "error": err})
        print(f"[{i:>2}/{len(docs)}] {d.name:<28} {summary[-1]['company'][:24]:<24} fy={fy} rows {len(stored):>3}->{len(rows):>3} "
              f"s1+s2 {'Y' if all(s_old) else 'n'}->{'Y' if all(s_new) else 'n'} ({time.time() - t0:.0f}s) {err}", flush=True)
        if args.apply and not err:
            _atomic_write_json(d / "metric_rows.json", rows)
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))   # re-read: may have moved on
            meta["metric_rows"] = len(rows)
            _atomic_write_json(d / "meta.json", meta)

    (run_dir / "_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    def coverage(tag_dir: Path) -> tuple[int, int]:
        n = ok = 0
        for d, meta in docs:
            f = tag_dir / f"{d.name}.json"
            if f.exists():
                n += 1
                ok += all(_has_scope12(json.loads(f.read_text(encoding="utf-8")), meta.get("fiscal_year") or ""))
        return ok, n

    print("\nPrimary Scope 1 + Scope 2 rows for the reporting FY:")
    print(f"  stored (storage/*/metric_rows.json): {sum(s['stored_s12'] for s in summary)}/{len(summary)}")
    for tag_dir in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith("_")):
        ok, n = coverage(tag_dir)
        print(f"  {tag_dir.name:<35} {ok}/{n}{'   <- this run' if tag_dir == run_dir else ''}")
    lost = [s["doc_id"] for s in summary if s["stored_s12"] and not (s["s1"] and s["s2"])]
    if lost:
        print(f"  covered in storage but not in this run: {', '.join(lost)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
