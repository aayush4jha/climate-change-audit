"""The evidence record shared by every source (plan Phase 6, task 6).

    {"evidence_id": "registry:sbti:INE081A01020", "source_type": "registry",
     "company_id": "INE081A01020", "text": "...", "url_or_citation": "...",
     "date": "2026-10-27", "score": null}

evidence_id is stable across runs so the judge's citations can be checked
against the bundle (hallucination control 3, the evidence-ID whitelist):
  report:<doc_id>:p<page>:c<chunk>      in-report chunk
  registry:<registry>:<isin>[:<year>]   registry fact
  news:<sha1-12 of url>                 news article
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Evidence:
    evidence_id: str
    source_type: str                  # report | registry | news
    company_id: str
    text: str
    url_or_citation: str
    date: Optional[str] = None        # report FY end / snapshot date / publication date
    score: Optional[float] = None     # retrieval or rerank score; None for exact registry lookups
    direction: Optional[str] = None   # supporting | refuting | both — which queries found it (None for registry)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
