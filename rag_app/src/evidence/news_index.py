"""News evidence (pipeline stage 4b): a hybrid index over collected articles.

Reads data/news/gdelt_<date>.jsonl (scripts/collect_news.py) and builds one
HybridRetriever per company over the headlines — the same BM25 + dense + RRF
machinery as the report index, so news retrieval is not a weaker system.

Time window: a claim in the FY2023-24 report is compared with news published
from the start of the PREVIOUS fiscal year to six months after the reporting
year ends (BRSRs are published with the annual report, around August), i.e.
2022-04-01 .. 2024-09-30. News outside the window is never returned.

News is untrusted third-party text (hallucination control 11): each item is
marked meta["untrusted"] = True and the judge prompt wraps it in delimiters.
GDELT provides headlines, not bodies; meta["text_kind"] = "headline" says so.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..chunker import Chunk
from ..retriever import Hit, HybridRetriever
from .records import Evidence

NEWS = Path(__file__).resolve().parents[2] / "data" / "news"


def window_for(fiscal_year: str, months_after: int = 6) -> Tuple[date, date]:
    """FY '2023-24' -> (2022-04-01, 2024-09-30)."""
    start = int(fiscal_year[:4])
    end_year, end_month = (start + 1, 3 + months_after) if 3 + months_after <= 12 else (start + 2, 3 + months_after - 12)
    last_day = {2: 28, 4: 30, 6: 30, 9: 30, 11: 30}.get(end_month, 31)
    return date(start - 1, 4, 1), date(end_year, end_month, last_day)


def _published(raw: str) -> Optional[date]:
    """GDELT seendate '20231014T061500Z' -> date."""
    try:
        return date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
    except (ValueError, TypeError):
        return None


def latest_news_file() -> Optional[Path]:
    files = sorted(NEWS.glob("gdelt_*.jsonl"))
    return files[-1] if files else None


@lru_cache(maxsize=2)
def _articles(path: Optional[str]) -> Dict[str, List[dict]]:
    """company_id -> unique articles (by URL)."""
    out: Dict[str, Dict[str, dict]] = {}
    if not path:
        return {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        a = json.loads(line)
        if a.get("empty") or not a.get("url"):
            continue
        out.setdefault(a["company_id"], {}).setdefault(a["url"], a)
    return {k: list(v.values()) for k, v in out.items()}


class NewsIndex:
    """Per-company hybrid search over news headlines, filtered by time window."""

    def __init__(self, path: Optional[Path] = None):
        self.path = path or latest_news_file()
        self._indexes: Dict[str, Tuple[HybridRetriever, List[dict]]] = {}

    def articles(self, company_id: str) -> List[dict]:
        return _articles(str(self.path) if self.path else None).get(company_id, [])

    def _index(self, company_id: str) -> Optional[Tuple[HybridRetriever, List[dict]]]:
        if company_id not in self._indexes:
            arts = self.articles(company_id)
            if not arts:
                return None
            chunks = [Chunk(chunk_id=i, page=0, text=a["title"], doc_id=f"news:{a['news_id']}",
                            company_id=company_id, source_type="news") for i, a in enumerate(arts)]
            self._indexes[company_id] = (HybridRetriever.build(chunks, section_prefix=False), arts)
        return self._indexes[company_id]

    def search(self, query: str, company_id: str, fiscal_year: str, k: int = 10) -> List[Tuple[Hit, dict]]:
        """(hit, article) pairs inside the claim's time window, best first."""
        built = self._index(company_id)
        if built is None:
            return []
        retriever, arts = built
        lo, hi = window_for(fiscal_year)
        out = []
        for hit in retriever.search(query, k=len(arts), candidate_k=len(arts), mode="hybrid"):
            a = arts[hit.chunk.chunk_id]
            d = _published(a.get("published", ""))
            if d is not None and lo <= d <= hi:
                out.append((hit, a))
            if len(out) >= k:
                break
        return out


def to_evidence(article: dict, score: Optional[float], direction: str) -> Evidence:
    d = _published(article.get("published", ""))
    return Evidence(
        evidence_id=f"news:{article['news_id']}", source_type="news", company_id=article["company_id"],
        text=article["title"], url_or_citation=article["url"], date=d.isoformat() if d else None,
        score=score, direction=direction,
        meta={"domain": article.get("domain"), "untrusted": True, "text_kind": "headline"},
    )
