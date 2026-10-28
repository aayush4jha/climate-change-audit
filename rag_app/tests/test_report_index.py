"""Tests for Phase 3 retrieval: ReportIndex filters, leakage rule, modes, metrics.

Uses a deterministic bag-of-words stub embedder, so no model is downloaded.
Run from rag_app/:  python -m pytest tests/test_report_index.py -q
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import retrieval_metrics as rm  # noqa: E402
from src import rerank, retriever  # noqa: E402
from src.chunker import Chunk  # noqa: E402
from src.evidence.report_index import ReportIndex  # noqa: E402
from src.hierarchical import HierarchicalRetriever  # noqa: E402

DIM = 64


def _bow(texts):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in retriever._tokenize(t):
            out[i, zlib.crc32(tok.encode()) % DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


@pytest.fixture
def index(monkeypatch):
    monkeypatch.setattr(retriever, "embed_documents", _bow)
    monkeypatch.setattr(retriever, "embed_query", lambda q: _bow([q]))

    filler = ["The annual general meeting was held in August.", "Auditors issued an unmodified opinion.",
              "The company paid a final dividend.", "Registered office address is unchanged."]

    def doc(doc_id, texts):
        # rank_bm25 gives a term in half of a 2-chunk corpus zero IDF; filler
        # makes the corpus statistics look like a real report's.
        texts = texts + filler
        chunks = [Chunk(chunk_id=i, page=i + 1, text=t, doc_id=doc_id) for i, t in enumerate(texts)]
        return HierarchicalRetriever(doc_id=doc_id, chunk_index=retriever.HybridRetriever.build(chunks, section_prefix=False))

    retrievers = [
        doc("cem-23", ["Scope 1 emissions were 120345 tCO2e in FY 2023-24.",
                       "We target net zero Scope 1 emissions by 2040.",
                       "Board diversity improved this year."]),
        doc("cem-22", ["Scope 1 emissions were 131002 tCO2e in FY 2022-23.",
                       "Water withdrawal fell by 4 percent."]),
        doc("bank-23", ["Scope 1 emissions from branch diesel generators were small.",
                        "Financed emissions are under assessment."]),
    ]
    metadata = {
        "cem-23": {"company_id": "INE_CEM", "fiscal_year": "2023-24"},
        "cem-22": {"company_id": "INE_CEM", "fiscal_year": "2022-23"},
        "bank-23": {"company_id": "INE_BANK", "fiscal_year": "2023-24"},
    }
    return ReportIndex(retrievers, metadata)


def test_filters_by_company_and_year(index):
    assert index.doc_ids(company_id="INE_CEM") == ["cem-22", "cem-23"]
    assert index.doc_ids(company_id="INE_CEM", fiscal_year="2023-24") == ["cem-23"]
    assert index.doc_ids(fiscal_year=["2022-23", "2023-24"]) == ["bank-23", "cem-22", "cem-23"]

    hits = index.search("Scope 1 emissions", company_id="INE_CEM", fiscal_year="2023-24", k=5)
    assert hits and {h.chunk.doc_id for h in hits} == {"cem-23"}


def test_leakage_rule_excludes_claim_source_chunk(index):
    claim_source = ("cem-23", 1)        # the net-zero sentence
    hits = index.search("net zero Scope 1 emissions by 2040", company_id="INE_CEM",
                        exclude=[claim_source], k=10)
    assert claim_source not in {(h.chunk.doc_id, h.chunk.chunk_id) for h in hits}


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_modes_return_relevant_first(index, mode):
    hits = index.search("water withdrawal", mode=mode, k=3)
    assert (hits[0].chunk.doc_id, hits[0].chunk.chunk_id) == ("cem-22", 1)
    if mode == "bm25":
        assert all(h.dense_score == 0.0 for h in hits)
    if mode == "dense":
        assert all(h.sparse_score == 0.0 for h in hits)


def test_rerank_mode_refuses_to_fall_back_silently(index, monkeypatch):
    monkeypatch.setenv("RERANK_BACKEND", "none")
    with pytest.raises(RuntimeError, match="hybrid\\+rerank requested"):
        index.search("Scope 1", mode="hybrid+rerank")


def test_rerank_mode_uses_cross_encoder_scores(index, monkeypatch):
    monkeypatch.setenv("RERANK_BACKEND", "local")
    monkeypatch.setattr(rerank, "_unavailable_reason", None)
    # Stub cross-encoder: prefers passages mentioning 2040.
    monkeypatch.setattr(rerank, "_local_rerank",
                        lambda q, ps: [{"index": i, "logit": 5.0 if "2040" in p else -1.0} for i, p in enumerate(ps)])
    hits = index.search("Scope 1 emissions", mode="hybrid+rerank", k=2)
    assert "2040" in hits[0].chunk.text and hits[0].rerank_score == 5.0


def test_unknown_mode(index):
    with pytest.raises(ValueError):
        index.search("x", mode="splade")


def test_ranking_metrics():
    rel = {"a": 1, "c": 2}
    ranked = ["b", "c", "a", "d"]
    assert rm.recall_at_k(ranked, rel, 1) == 0.0
    assert rm.recall_at_k(ranked, rel, 3) == 1.0
    assert rm.mrr(ranked, rel) == 0.5
    assert rm.ndcg_at_k(["c", "a"], rel, 2) == pytest.approx(1.0)
    assert 0 < rm.ndcg_at_k(ranked, rel, 4) < 1
    assert rm.ndcg_at_k(["x"], {}, 5) == 0.0
