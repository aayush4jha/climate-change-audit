"""Claim detection: a cheap ClimateBERT filter before any LLM call.

climatebert/environmental-claims scores every sentence of every text chunk;
only sentences above `threshold` go on to extraction. Most of a report is not a
claim, so this keeps the LLM away from the bulk of the text.

Default threshold 0.0335: F1-optimal on the environmental_claims validation
split (results/claims_envclaims/20261026T182227Z.json; test F1 0.756 vs 0.703
at 0.5). The model is very confident, so the F1 optimum sits low, and as a
pre-filter recall matters more than precision — the LLM and span check remove
false positives. Re-tune on the BRSR dev split once it is annotated and set
CLAIM_DETECT_THRESHOLD.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

from .extract import source_prose

DETECTOR_MODEL = os.getenv("CLAIM_DETECTOR_MODEL", "climatebert/environmental-claims")

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
_classifier = None


@dataclass
class Candidate:
    sentence: str
    score: float
    doc_id: str
    chunk_id: int
    page: int


def threshold() -> float:
    return float(os.getenv("CLAIM_DETECT_THRESHOLD", "0.0335"))


def split_sentences(text: str) -> List[str]:
    """Sentences long enough to carry a claim (>= 6 words)."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.split()) >= 6]


def _default_scorer() -> Callable[[List[str]], List[float]]:
    """P(claim) for each sentence from the ClimateBERT classifier, loaded once."""
    global _classifier
    if _classifier is None:
        from transformers import pipeline
        # CPU by default: on Apple GPUs every new sentence length compiles a new
        # graph (see rerank.py). CLASSIFIER_DEVICE=mps|cuda overrides.
        _classifier = pipeline("text-classification", model=DETECTOR_MODEL,
                               device=os.getenv("CLASSIFIER_DEVICE", "cpu"),
                               revision=os.getenv("CLAIM_DETECTOR_REVISION") or None,
                               top_k=None, truncation=True)

    def score(sentences: List[str]) -> List[float]:
        out = []
        for labels in _classifier(sentences, batch_size=32):
            # Label names differ across checkpoints ("yes"/"LABEL_1"); take the positive one.
            pos = next((l["score"] for l in labels if l["label"].lower() in ("yes", "label_1", "claim")), None)
            out.append(pos if pos is not None else 0.0)
        return out
    return score


def detect(chunks: Iterable, scorer: Optional[Callable[[List[str]], List[float]]] = None,
           min_score: Optional[float] = None) -> List[Candidate]:
    """Candidate claim sentences from text chunks, highest score first."""
    scorer = scorer or _default_scorer()
    cut = threshold() if min_score is None else min_score
    rows = [(s, c) for c in chunks if c.kind == "text" for s in split_sentences(source_prose(c.text))]
    if not rows:
        return []
    scores = scorer([s for s, _ in rows])
    found = [Candidate(s, float(p), c.doc_id, c.chunk_id, c.page) for (s, c), p in zip(rows, scores) if p >= cut]
    return sorted(found, key=lambda x: x.score, reverse=True)

