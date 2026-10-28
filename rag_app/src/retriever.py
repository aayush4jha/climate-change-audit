"""Hybrid retriever: dense (exact cosine via inner product) + sparse (BM25),
fused with Reciprocal Rank Fusion. Persists to disk so re-running is instant.

Why hybrid and not dense alone:
  Financial questions carry both halves of the problem in one sentence. "Q2 FY26
  revenue" needs an exact lexical hit on a period string that dense embeddings
  smear together with every other quarter, while "how did the airport segment
  perform" needs semantic matching that BM25 cannot do at all. Neither index
  answers both, so both run and the rankings are merged.

Why exhaustive search rather than an ANN index:
  Every query is compared against every vector, so recall is 100% by
  construction. HNSW and IVF exist to trade recall for speed on corpora far
  larger than one report. At a few hundred to a few thousand chunks there is no
  speed problem to buy, so approximating would cost recall for nothing. Move to
  an ANN index around ~1M vectors, not before.

  Inner product is cosine similarity here only because embeddings.py
  L2-normalizes every vector first.

Why numpy, not FAISS (changed October 2026):
  The pip faiss-cpu wheel bundles its own libomp, and so does torch. When a
  process with faiss loaded runs a CPU torch workload (local embeddings, the
  local reranker, NLI), macOS aborts it outright ("OMP: Error #15") — proven by
  encoding the same batch with and without `import faiss`. A flat inner-product
  index is just a matrix product, so vectors are stored as vectors.npy and
  searched with numpy (identical rankings, checked on 50 queries against
  IndexFlatIP.search). Legacy faiss.index files are converted once by
  scripts/migrate_faiss_indexes.py, in a process that never loads torch.

Why RRF instead of blending the scores:
  Cosine similarity and BM25 scores live on different, unnormalised scales and
  cannot be added meaningfully. RRF throws the magnitudes away and fuses on RANK
  alone, so neither index needs calibrating against the other. The k=60 constant
  is the value from the original TREC work; it flattens the contribution curve so
  a single index cannot dominate purely by being confident.

  The raw dense/sparse scores are still carried on each Hit, because the refusal
  floor upstream needs absolute confidence, not relative rank.

Section-prefixed indexing:
  A table row reading "Total Scope 1 emissions | 12,345" means little until it
  is known to sit in "BRSR Section C — Principle 6: Environment". index_text()
  puts the chunk's section on the first line of what is embedded and
  BM25-tokenised; the chunk text shown to the model and the user is unchanged.
  INDEX_SECTION_PREFIX=false turns it off for the ablation, and also strips the
  "Section:" line enrichment.py writes, so "off" really means no section signal.

Persistence:
  Three files per index — vectors.npy, BM25 state, and the chunk texts they point at.
  All three must be written together or a reload will mismatch ids to text.

  NOTE: bm25.pkl is loaded with pickle, which executes arbitrary code on load.
  That is fine while storage/ is local and trusted; it would not be acceptable
  in a multi-tenant deployment where another user can write to that directory.
"""
from __future__ import annotations

import json
import pickle
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import os

import numpy as np
from rank_bm25 import BM25Okapi

from . import observability as _obs
from .chunker import Chunk
from .embeddings import embed_documents, embed_query


_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/%.]*")


def _tokenize(text: str) -> List[str]:
    """Lowercase tokens for BM25.

    The character class keeps -_/%. inside a token so "Q2/FY26", "nv-embedqa"
    and "12.5%" survive as single terms. Splitting those apart would destroy
    exactly the lexical anchors sparse retrieval exists to catch.
    """
    return [t.lower() for t in _TOKEN.findall(text)]


_SECTION_LINE = re.compile(r"^Section: .*\n*", re.MULTILINE)


def section_prefix_enabled() -> bool:
    """INDEX_SECTION_PREFIX, default on."""
    return os.getenv("INDEX_SECTION_PREFIX", "true").strip().lower() not in ("0", "false", "no", "off")


def index_text(chunk: Chunk, section_prefix: bool = True) -> str:
    """What gets embedded and BM25-indexed for a chunk (see module docstring)."""
    text = _SECTION_LINE.sub("", chunk.text) if chunk.section else chunk.text
    if section_prefix and chunk.section:
        return f"{chunk.section}\n{text}"
    return text


@dataclass
class Hit:
    """One retrieved chunk plus every score that produced it.

    All four scores are kept rather than just the fused one because they answer
    different questions: `score` orders results, `dense_score` and
    `sparse_score` feed the refusal floor (which needs absolute confidence, not
    rank), and `rerank_score` is set only when the cross-encoder ran.
    """
    chunk: Chunk
    score: float                # fused score (higher = better)
    dense_score: float          # cosine similarity in [-1, 1]
    sparse_score: float         # raw bm25 score
    rerank_score: float = 0.0   # cross-encoder logit (set by reranker if enabled)


class HybridRetriever:
    """Dense + sparse index pair over one set of chunks.

    The three pieces (vectors, BM25 state, chunk texts) are positionally
    aligned: row i of the index, document i of BM25 and chunks[i] are the same
    chunk. Nothing enforces that invariant, so they must always be built and
    persisted together.
    """
    def __init__(self, chunks: List[Chunk], vectors: np.ndarray, bm25: BM25Okapi):
        """Wrap an already-built index triple. Use build() or load() instead."""
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.bm25 = bm25

    # ---- build & persist ----

    @classmethod
    def build(cls, chunks: List[Chunk], section_prefix: bool | None = None) -> "HybridRetriever":
        """Embed the chunks and construct both indexes.

        This is the expensive call — it embeds every chunk, so cost is linear in
        corpus size and billed per token. Callers persist the result with save()
        and reload it rather than rebuilding. section_prefix defaults to
        INDEX_SECTION_PREFIX.
        """
        if not chunks:
            raise ValueError("No chunks to index.")
        if section_prefix is None:
            section_prefix = section_prefix_enabled()
        texts = [index_text(c, section_prefix) for c in chunks]
        vecs = embed_documents(texts)
        bm25 = BM25Okapi([_tokenize(t) for t in texts])
        return cls(chunks=chunks, vectors=vecs, bm25=bm25)

    def save(self, dirpath: str | Path) -> None:
        """Persist all three components into `dirpath`.

        Partial writes leave the index unusable: BM25 and vector positions are only
        meaningful against the chunks.json written in the same call.
        """
        d = Path(dirpath)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        with open(d / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)
        with open(d / "chunks.json", "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False)

    @classmethod
    def load(cls, dirpath: str | Path) -> "HybridRetriever":
        """Restore a retriever previously written by save().

        Note this unpickles bm25.pkl, which executes arbitrary code — safe only
        while storage/ is a trusted local directory.
        """
        d = Path(dirpath)
        if not (d / "vectors.npy").exists():
            raise FileNotFoundError(f"{d}/vectors.npy missing — a legacy faiss.index? "
                                    "Run python -m scripts.migrate_faiss_indexes")
        vectors = np.load(d / "vectors.npy")
        with open(d / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)
        with open(d / "chunks.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        chunks = [Chunk(**r) for r in raw]
        return cls(chunks=chunks, vectors=vectors, bm25=bm25)

    @staticmethod
    def index_exists(dirpath: str | Path) -> bool:
        """True when all three files are present, i.e. load() will succeed."""
        d = Path(dirpath)
        return all((d / n).exists() for n in ("vectors.npy", "bm25.pkl", "chunks.json"))

    # ---- search ----

    def _dense(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Top-k by cosine similarity, computed exactly over every stored vector.

        Returns (chunk_index, score) pairs (see "Why numpy, not FAISS" above).
        """
        qv = embed_query(query)
        scores = self.vectors @ qv[0]
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.array([], dtype=int)
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]

    def _sparse(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Top-k by BM25 lexical overlap.

        Returns (chunk_index, score) pairs, dropping zero scores — BM25 assigns
        0 to anything sharing no term with the query, and those carry no signal.
        """
        toks = _tokenize(query)
        if not toks:
            return []
        # get_scores() walks the entire corpus in Python and returns one score per
        # chunk, so this is O(N) per query with no inverted-index shortcut. It is
        # the first thing that will fall over as the corpus grows — well before
        # FAISS, which does its scan in vectorised C++. Move sparse retrieval to a
        # real inverted index (OpenSearch, Tantivy) before scaling past ~100k chunks.
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def search(self, query: str, k: int = 6, candidate_k: int = 20, rrf_k: int = 60,
               mode: str = "hybrid") -> List[Hit]:
        """Return top-k chunks via RRF over dense + sparse rankings.

        mode="dense" or "bm25" runs one index alone (the RQ1 baselines); RRF
        over a single ranking preserves that ranking's order.
        """
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"unknown retrieval mode: {mode}")
        started = time.perf_counter()
        dense = self._dense(query, candidate_k) if mode != "bm25" else []
        sparse = self._sparse(query, candidate_k) if mode != "dense" else []

        d_scores = {i: s for i, s in dense}
        s_scores = {i: s for i, s in sparse}

        rrf: dict[int, float] = {}
        for rank, (i, _) in enumerate(dense):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (i, _) in enumerate(sparse):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
        _obs.retrieval_duration_seconds.observe(time.perf_counter() - started)
        return [
            Hit(
                chunk=self.chunks[i],
                score=score,
                dense_score=d_scores.get(i, 0.0),
                sparse_score=s_scores.get(i, 0.0),
            )
            for i, score in ranked
        ]
