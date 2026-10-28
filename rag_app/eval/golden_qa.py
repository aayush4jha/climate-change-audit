"""Golden-set QA evaluation through the pipeline the server actually runs.

Replaces the old tests/eval.py, which measured ConversationalRAG over a flat
index while server.py serves DocumentIntelligenceRAG over hierarchical indexes —
its numbers described a pipeline nobody used. This script indexes the PDF with
service.ingest_pdf() (the upload path) and answers with DocumentIntelligenceRAG.

Refusal is read from IntelligenceTurn.refused, which the pipeline sets
structurally, instead of matching refusal phrases in the answer text.

Metrics per case, then aggregated with bootstrap 95% CIs:
  recall_at_k   at least one expected page among the retrieved hits
  precision     share of retrieved hits on an expected page
  refusal_ok    refused exactly when the case says it should
  faithful      every must_contain string (or any must_contain_any) in the answer
  pass          all of the above

Usage (from rag_app/):
    python -m eval.golden_qa --pdf ../testing_files/AEL_Earnings_Presentation_Q2-FY26.pdf \\
                             --golden tests/golden_AEL.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from eval.common import set_seeds, write_results
from eval.stats import bootstrap_ci

from src import service
from src.intelligence import DocumentIntelligenceRAG


@dataclass
class Case:
    q: str
    expected_pages: List[int] = field(default_factory=list)
    must_contain: List[str] = field(default_factory=list)
    must_contain_any: List[str] = field(default_factory=list)
    refuse: bool = False


def load_golden(path: Path) -> List[Case]:
    """Read a JSONL golden set; blank lines and # comments are skipped."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        d = json.loads(line)
        cases.append(Case(
            q=d["q"],
            expected_pages=d.get("expected_pages", []),
            must_contain=d.get("must_contain", []),
            must_contain_any=d.get("must_contain_any", []),
            refuse=bool(d.get("refuse", False)),
        ))
    return cases


def index_document(pdf: Path, timeout_s: float = 3600.0) -> str:
    """Index through the upload path and block until ready. Returns doc_id."""
    meta = service.ingest_pdf(pdf.name, pdf.read_bytes())
    started = time.monotonic()
    while meta.status not in ("ready", "error"):
        if time.monotonic() - started > timeout_s:
            raise TimeoutError(f"indexing {pdf.name} exceeded {timeout_s:.0f}s")
        time.sleep(2.0)
        meta = service.get_document(meta.id) or meta
    if meta.status == "error":
        raise RuntimeError(f"indexing failed: {meta.error}")
    return meta.id


def score_case(case: Case, answer: str, refused: bool, pages: List[int]) -> dict:
    """Score one answer against its golden case."""
    recall = (not case.expected_pages) or any(p in pages for p in case.expected_pages)
    precision = None
    if pages and case.expected_pages:
        precision = sum(p in case.expected_pages for p in pages) / len(pages)
    refusal_ok = case.refuse == refused

    ans = answer.lower()
    if case.refuse:
        faithful = refused
    elif case.must_contain:
        faithful = all(s.lower() in ans for s in case.must_contain)
    elif case.must_contain_any:
        faithful = any(s.lower() in ans for s in case.must_contain_any)
    else:
        faithful = True

    return {
        "recall_at_k": recall,
        "precision": precision,
        "refusal_ok": refusal_ok,
        "faithful": faithful,
        "pass": recall and refusal_ok and faithful,
    }


def _rate(rows: List[dict], key: str) -> dict:
    """Mean of a boolean/float field with its bootstrap CI, skipping None."""
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    point, low, high = bootstrap_ci(values)
    return {"value": point, "ci95": [low, high], "n": len(values)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--experiment", default="golden_qa")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    pdf = Path(args.pdf).resolve()
    golden = Path(args.golden).resolve()
    if not pdf.exists():
        sys.exit(f"PDF not found: {pdf}")
    if not golden.exists():
        sys.exit(f"Golden not found: {golden}")

    seed = set_seeds(args.seed)
    cases = load_golden(golden)
    print(f"PDF: {pdf.name}   golden: {golden.name}   cases: {len(cases)}")

    doc_id = index_document(pdf)
    retriever = service.get_multi_document_retriever([doc_id])
    rag = DocumentIntelligenceRAG(retriever=retriever, top_k=args.top_k)

    rows: List[dict] = []
    started = time.monotonic()
    for i, case in enumerate(cases, 1):
        rag.reset()
        try:
            turn = rag.ask(case.q, doc_ids=[doc_id])
            pages = [h.chunk.page for h in turn.hits]
            row = score_case(case, turn.answer, turn.refused, pages)
            row.update(answer=turn.answer, refused=turn.refused, pages=pages, intent=turn.intent)
        except Exception as exc:
            row = {"recall_at_k": False, "precision": None, "refusal_ok": False,
                   "faithful": False, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
        row["q"] = case.q
        rows.append(row)
        print(f"[{i:>2}] {'PASS' if row['pass'] else 'FAIL'}  {case.q[:70]}")
        if "error" in row:
            print(f"      {row['error'][:160]}")

    metrics = {key: _rate(rows, key) for key in ("pass", "recall_at_k", "precision", "refusal_ok", "faithful")}
    metrics["errors"] = sum(1 for r in rows if "error" in r)
    metrics["seconds"] = round(time.monotonic() - started, 1)

    path = write_results(
        args.experiment,
        metrics=metrics,
        config={"pdf": pdf.name, "golden": golden.name, "top_k": args.top_k,
                "pipeline": "DocumentIntelligenceRAG", "doc_id": doc_id},
        n=len(cases),
        seed=seed,
        per_item=rows,
    )
    p = metrics["pass"]
    print(f"\nPASS {p['value']:.0%}  (95% CI {p['ci95'][0]:.0%}–{p['ci95'][1]:.0%})  → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
