"""Stages 2-3 for one indexed report: detect -> extract -> deduplicate -> vagueness -> claims.jsonl.

Reads the chunks written at indexing time (storage/<doc_id>/chunks.json), so it
never re-parses the PDF, and writes next to them:

  claims.jsonl        one Claim per line (schema.py)
  claims_stats.json   detector, extractor and dedup counts plus the models used,
                      the numbers behind "span validity" and discard rates

Only text chunks are scanned. Tables hold the reported figures that verify
claims (metric_rows.json), not the claims themselves.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, List, Optional

from ..chunker import Chunk
from . import detect
from .extract import ExtractionStats, extract_claims
from .schema import Claim, deduplicate
from .vagueness import VaguenessModel, score_claims


def load_chunks(doc_dir: Path) -> List[Chunk]:
    with open(doc_dir / "chunks.json", "r", encoding="utf-8") as f:
        return [Chunk(**c) for c in json.load(f)]


def run_document(
    doc_dir: Path,
    *,
    company_id: str = "",
    fiscal_year: str = "",
    scorer: Optional[Callable[[List[str]], List[float]]] = None,
    generator: Optional[Callable[[str, str, dict], str]] = None,
    min_score: Optional[float] = None,
    max_candidates: Optional[int] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    vagueness_scorers: Optional[dict] = None,
) -> List[Claim]:
    """Extract, deduplicate and persist the claims of one indexed report."""
    from .. import llm

    started = time.monotonic()
    chunks = [c for c in load_chunks(doc_dir) if c.kind == "text"]
    candidates = detect.detect(chunks, scorer=scorer, min_score=min_score)
    if max_candidates is not None:
        candidates = candidates[:max_candidates]          # highest detector scores first
    by_key = {(c.doc_id, c.chunk_id): c for c in chunks}

    stats = ExtractionStats()
    claims = extract_claims(candidates, by_key, company_id=company_id, fiscal_year=fiscal_year,
                            generator=generator, stats=stats, on_progress=on_progress)
    unique = deduplicate(claims)
    model = VaguenessModel.load()
    score_claims(unique, model=model, scorers=vagueness_scorers)

    with open(doc_dir / "claims.jsonl", "w", encoding="utf-8") as f:
        for c in unique:
            f.write(c.model_dump_json() + "\n")
    summary = {
        "text_chunks": len(chunks),
        "sentences_scored": sum(len(detect.split_sentences(c.text)) for c in chunks),
        "detector": detect.DETECTOR_MODEL,
        "threshold": detect.threshold() if min_score is None else min_score,
        "max_candidates": max_candidates,
        "extractor": {"backend": llm.active_backend(), "model": llm.active_model()},
        "extraction": stats.to_dict(),
        "claims_before_dedup": len(claims),
        "claims": len(unique),
        "vagueness_model": model.model_id,
        "vague": sum(1 for c in unique if c.vague),
        "seconds": round(time.monotonic() - started, 1),
    }
    (doc_dir / "claims_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return unique


def load_claims(doc_dir: Path) -> List[Claim]:
    p = doc_dir / "claims.jsonl"
    if not p.exists():
        return []
    return [Claim.model_validate_json(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
