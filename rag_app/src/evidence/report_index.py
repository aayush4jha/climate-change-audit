"""In-report evidence retrieval (pipeline stage 4a) with metadata filters.

Wraps the per-document chunk indexes built by service.py and adds what the
climate pipeline needs that MultiDocumentRetriever does not have:

  - filters on company_id and fiscal_year, so a claim by one company in one
    year never retrieves another company's or another year's report;
  - `exclude`, the leakage rule: a claim's own source chunk can never be
    returned as evidence for it;
  - one `mode` switch over the four RQ1 configurations:

        bm25            sparse only
        dense           FAISS cosine only
        hybrid          RRF over both (the production default)
        hybrid+rerank   hybrid candidates re-scored by the cross-encoder

Reranking is requested per call rather than read from RERANK_BACKEND
alone, and it is never silently skipped: asking for hybrid+rerank when the
reranker is disabled or broken raises, because otherwise the experiment would
report fusion numbers under the reranker's name.

Merging across documents re-fuses globally. Per-document RRF scores cannot be
compared — every document's top chunk scores 1/(rrf_k+1), so an irrelevant
report's best chunk would tie with the relevant one. Instead the pooled
candidates are ranked twice: by cosine (comparable, one embedding space) and by
raw BM25, then fused with RRF. BM25 IDF differs per document index, the same
approximation sharded search engines make; with a company + year filter the
pool is usually a single report and the question does not arise.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

from .. import rerank
from ..hierarchical import HierarchicalRetriever
from ..retriever import Hit

MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")


class ReportIndex:
    """Chunk-level search over indexed reports, filtered by company and year."""

    def __init__(self, retrievers: Iterable[HierarchicalRetriever], metadata: Dict[str, dict]):
        """`metadata` maps doc_id -> {"company_id", "fiscal_year", "report_type"}."""
        self.retrievers = {r.doc_id: r for r in retrievers}
        self.metadata = metadata

    @classmethod
    def from_service(cls) -> "ReportIndex":
        """Every ready document in storage/."""
        from .. import service
        retrievers, metadata = [], {}
        for meta in service.list_documents():
            if meta.status != "ready":
                continue
            r = service.get_hierarchical_retriever(meta.id)
            if r is None:
                continue
            retrievers.append(r)
            metadata[meta.id] = {"company_id": meta.company_id, "fiscal_year": meta.fiscal_year,
                                 "report_type": meta.report_type}
        return cls(retrievers, metadata)

    def doc_ids(
        self,
        company_id: Optional[str] = None,
        fiscal_year: Optional[Union[str, Iterable[str]]] = None,
    ) -> List[str]:
        """Documents passing the filters. None means unfiltered."""
        years: Optional[Set[str]] = None
        if fiscal_year is not None:
            years = {fiscal_year} if isinstance(fiscal_year, str) else set(fiscal_year)
        out = []
        for doc_id in sorted(self.retrievers):
            meta = self.metadata.get(doc_id, {})
            if company_id is not None and meta.get("company_id") != company_id:
                continue
            if years is not None and meta.get("fiscal_year") not in years:
                continue
            out.append(doc_id)
        return out

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        mode: str = "hybrid",
        company_id: Optional[str] = None,
        fiscal_year: Optional[Union[str, Iterable[str]]] = None,
        exclude: Optional[Iterable[Tuple[str, int]]] = None,
        candidate_k: int = 30,
        rrf_k: int = 60,
        rerank_depth: int = 30,
    ) -> List[Hit]:
        """Top-k evidence chunks. `exclude` holds (doc_id, chunk_id) pairs."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "hybrid+rerank" and not rerank.is_enabled():
            raise RuntimeError(
                f"hybrid+rerank requested but reranker is {rerank.status()}"
                f"{': ' + rerank.unavailable_reason() if rerank.unavailable_reason() else ''}"
                " — set RERANK_BACKEND=local"
            )
        excluded = set(exclude or ())
        base_mode = "hybrid" if mode == "hybrid+rerank" else mode
        depth = max(candidate_k, rerank_depth if mode == "hybrid+rerank" else k)

        candidates: List[Hit] = []
        for doc_id in self.doc_ids(company_id, fiscal_year):
            index = self.retrievers[doc_id].chunk_index
            for hit in index.search(query, k=depth, candidate_k=depth, rrf_k=rrf_k, mode=base_mode):
                if (hit.chunk.doc_id or doc_id, hit.chunk.chunk_id) in excluded:
                    continue
                candidates.append(hit)
        candidates = _global_fusion(candidates, base_mode, rrf_k)

        if mode != "hybrid+rerank":
            return candidates[:k]
        pool = candidates[:rerank_depth]
        reranked = rerank.rerank(query, pool, top_k=k)
        # rerank() never raises: on failure it returns the fusion order unscored.
        if pool and not any(getattr(h, "rerank_score", 0.0) for h in reranked):
            raise RuntimeError(f"reranker did not score this query ({rerank.status()}); see logs")
        return reranked


def _global_fusion(hits: List[Hit], mode: str, rrf_k: int) -> List[Hit]:
    """Order a multi-document pool on globally comparable rankings (see module doc)."""
    if mode == "dense":
        return sorted(hits, key=lambda h: h.dense_score, reverse=True)
    if mode == "bm25":
        return sorted(hits, key=lambda h: h.sparse_score, reverse=True)
    fused: Dict[int, float] = {}
    for key in (lambda h: h.dense_score, lambda h: h.sparse_score):
        ranked = [h for h in sorted(hits, key=key, reverse=True) if key(h) > 0]
        for rank, h in enumerate(ranked):
            fused[id(h)] = fused.get(id(h), 0.0) + 1.0 / (rrf_k + rank + 1)
    for h in hits:
        h.score = fused.get(id(h), 0.0)
    return sorted(hits, key=lambda h: h.score, reverse=True)
