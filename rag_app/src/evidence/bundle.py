"""Evidence bundles: everything the verifier may cite for one claim (plan Phase 6).

For each claim:
  report    supporting + refuting queries against the company's own report(s),
            filtered to the claim's company and fiscal year, with the claim's
            own source chunk and every chunk restating the claim excluded
            (leakage rule, control 8); plus, for energy and emissions claims,
            the report's parsed Principle 6 figures (tables.py)
  registry  exact SBTi / Climate TRACE lookups by ISIN (control 9 by construction)
  news      supporting + refuting queries against the company's news, inside
            the claim's time window; marked untrusted (control 11)

Non-registry evidence is re-scored by the local cross-encoder against the
claim's verbatim span when RERANK_BACKEND=local is active, otherwise kept in
hybrid order (recorded in bundle["reranked"]). Each source keeps at most
k_per_source items, and refuting-query results are guaranteed half of those
slots, so counter-evidence is never crowded out by the company's own wording
(control 7).

A source that yields nothing is recorded explicitly in bundle["none_found"],
so "no evidence" is distinguishable from "not searched".
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .. import rerank
from ..claims.schema import normalize_span
from ..retriever import Hit
from .news_index import NewsIndex, to_evidence
from .queries import build_queries
from .records import Evidence
from .registry import registry_evidence
from .report_index import ReportIndex
from .tables import table_evidence


def _rerank_scores(query: str, hits: List[Hit]) -> List[Hit]:
    if rerank.is_enabled() and len(hits) > 1:
        scored = rerank.rerank(query, hits, top_k=len(hits))
        if any(getattr(h, "rerank_score", 0.0) for h in scored):
            return scored
    return sorted(hits, key=lambda h: h.score, reverse=True)


def _merge(directions: set) -> str:
    return "both" if len(directions) > 1 else next(iter(directions))


def _balanced(items: List[tuple], k: int) -> List[tuple]:
    """Top-k (hit, direction, ...) keeping >= k//2 items found by a refuting query when available."""
    refuting = [x for x in items if x[1] in ("refuting", "both")][: k // 2]
    rest = [x for x in items if x not in refuting]
    return sorted(refuting + rest[: k - len(refuting)], key=lambda x: items.index(x))


def _score(hit: Hit) -> float:
    return float(getattr(hit, "rerank_score", 0.0) or hit.score)


def build_bundle(claim, report_index: ReportIndex, news_index: Optional[NewsIndex] = None,
                 company_name: str = "", k_per_source: int = 6, mode: str = "hybrid",
                 metric_rows: Optional[List[dict]] = None) -> Dict:
    queries = build_queries(claim, company_name)
    own = (claim.doc_id, claim.source_chunk_id)
    reranked = rerank.is_enabled()
    span = normalize_span(claim.verbatim_span)
    restatements: set = set()

    # ---- in-report
    # Leakage rule (control 8), extended: besides the claim's own chunk, any
    # chunk that literally repeats the claim is excluded. Reports repeat
    # sentences (and parsers emit the same table twice), and a claim restated
    # elsewhere is not independent evidence for itself.
    pooled: Dict[str, tuple] = {}
    for direction in ("supporting", "refuting"):
        for q in queries[direction]["report"]:
            for hit in report_index.search(q, k=k_per_source, mode=mode, company_id=claim.company_id or None,
                                           fiscal_year=claim.fiscal_year or None, exclude=[own]):
                key = hit.chunk.citation
                if span and span in normalize_span(hit.chunk.text):
                    restatements.add(key)
                    continue
                pooled.setdefault(key, (hit, set()))[1].add(direction)
    hits = _rerank_scores(claim.verbatim_span, [h for h, _ in pooled.values()])
    direction_of = {h.chunk.citation: _merge(d) for h, d in pooled.values()}
    report_items = _balanced([(h, direction_of[h.chunk.citation]) for h in hits], k_per_source)
    report_ev = [Evidence(
        evidence_id=f"report:{h.chunk.doc_id}:p{h.chunk.page}:c{h.chunk.chunk_id}", source_type="report",
        company_id=claim.company_id, text=h.chunk.text[:2500],
        url_or_citation=f"{h.chunk.doc_id} page {h.chunk.page}", date=claim.fiscal_year, score=_score(h),
        direction=d, meta={"section": h.chunk.section, "kind": h.chunk.kind}) for h, d in report_items]
    figures = table_evidence(claim, metric_rows or [])
    if figures:
        report_ev.append(figures)

    # ---- registry
    registry_ev = registry_evidence(claim.company_id) if claim.company_id else []

    # ---- news
    news_ev: List[Evidence] = []
    if news_index is not None and claim.company_id and claim.fiscal_year:
        pooled_news: Dict[str, tuple] = {}
        for direction in ("supporting", "refuting"):
            for q in queries[direction]["news"]:
                for hit, art in news_index.search(q, claim.company_id, claim.fiscal_year, k=k_per_source):
                    pooled_news.setdefault(art["url"], (hit, set(), art))[1].add(direction)
        nhits = _rerank_scores(claim.verbatim_span, [h for h, _, _ in pooled_news.values()])
        by_id = {id(h): (_merge(d), a) for h, d, a in pooled_news.values()}
        items = _balanced([(h, by_id[id(h)][0], by_id[id(h)][1]) for h in nhits], k_per_source)
        news_ev = [to_evidence(a, _score(h), d) for h, d, a in items]

    return {
        "claim_id": claim.claim_id,
        "company_id": claim.company_id,
        "fiscal_year": claim.fiscal_year,
        "queries": queries,
        "evidence": {"report": [e.to_dict() for e in report_ev],
                     "registry": [e.to_dict() for e in registry_ev],
                     "news": [e.to_dict() for e in news_ev]},
        "none_found": [s for s, ev in (("report", report_ev), ("registry", registry_ev), ("news", news_ev)) if not ev],
        "reranked": reranked,
        "excluded_own_chunk": f"{own[0]}:c{own[1]}",
        "excluded_restatements": sorted(restatements),
    }
