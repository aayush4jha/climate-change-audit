"""RQ1: BM25 vs dense vs hybrid (RRF) vs hybrid + cross-encoder on ClimRetrieve.

Data: ClimRetrieve report-level dataset (Schimanski et al., EMNLP 2024), cloned
to data/raw/benchmarks/ClimRetrieve. Each row is (report, question, paragraph)
with a graded relevance 0-3 — per the dataset README, `relevance` already holds
the expert label for paragraphs matching an annotated source at similarity >=
0.9 and 0 otherwise, so it is used as-is.

Protocol:
  - one retrieval task per (report, question): the corpus is that report's
    paragraphs, the query is the question; only the 16 core questions are used
    (Core_Questions_with_Explanations.xlsx), and only tasks with >= 1 relevant
    paragraph are scored;
  - the production HybridRetriever is used for every configuration (same
    tokenizer, same embeddings, same RRF), so only the ranking strategy varies;
  - reports are split dev / test by a seeded split (30% dev); candidate_k,
    rrf_k and rerank depth are tuned on DEV ONLY by nDCG@10, then every
    configuration is scored once on TEST;
  - metrics: Recall@5, Recall@10, nDCG@10 (graded), MRR@10, each with a
    bootstrap 95% CI over tasks, plus a paired bootstrap p-value of each
    configuration against hybrid+rerank.

Paragraph embeddings are cached per report under
storage/_climretrieve/<embed model>/ so tuning and re-runs do not re-embed.

    python -m eval.retrieval_climretrieve                 # tune on dev, report test
    python -m eval.retrieval_climretrieve --no-tune       # production defaults
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from eval.common import ROOT, set_seeds, write_results
from eval.retrieval_metrics import mrr, ndcg_at_k, recall_at_k
from eval.stats import bootstrap_ci, paired_bootstrap

DATA = ROOT / "data" / "raw" / "benchmarks" / "ClimRetrieve"
MODES = ["bm25", "dense", "hybrid", "hybrid+rerank"]
DEFAULTS = {"candidate_k": 20, "rrf_k": 60, "rerank_depth": 30}       # production values
GRID = {"candidate_k": [20, 50, 100], "rrf_k": [10, 30, 60], "rerank_depth": [20, 50]}


def load_tasks() -> Tuple[Dict[str, List[str]], List[dict]]:
    """Paragraphs per report, and tasks {report, question, qrels{para_idx: grade}}."""
    import pandas as pd

    df = pd.read_csv(DATA / "Report-Level Dataset" / "ClimRetrieve_ReportLevel_V1.csv")
    core = set(pd.read_excel(DATA / "Expert-Annotated Relevant Sources Dataset"
                             / "Core_Questions_with_Explanations.xlsx")["question"].str.strip())
    df = df[df["question"].str.strip().isin(core) & df["paragraph"].notna()]
    df["relevance"] = df["relevance"].fillna(0.0)

    paragraphs: Dict[str, List[str]] = {}
    for report, g in df.groupby("report", sort=True):
        paragraphs[report] = list(dict.fromkeys(g["paragraph"].tolist()))     # unique, stable order

    tasks = []
    for (report, question), g in df.groupby(["report", "question"], sort=True):
        index = {p: i for i, p in enumerate(paragraphs[report])}
        qrels: Dict[str, float] = {}
        for p, rel in zip(g["paragraph"], g["relevance"]):
            if rel > 0:
                key = str(index[p])
                qrels[key] = max(qrels.get(key, 0.0), float(rel))
        if qrels:
            tasks.append({"report": report, "question": question.strip(), "qrels": qrels})
    return paragraphs, tasks


def build_indexes(paragraphs: Dict[str, List[str]]):
    """One HybridRetriever per report, cached on disk per embedding model."""
    from src import embeddings
    from src.chunker import Chunk
    from src.retriever import HybridRetriever

    cache = ROOT / "storage" / "_climretrieve" / embeddings.active_model().replace("/", "__")
    out = {}
    for n, (report, paras) in enumerate(paragraphs.items(), 1):
        key = hashlib.sha1(("\n".join(paras)).encode()).hexdigest()[:12]
        d = cache / f"{key}"
        if HybridRetriever.index_exists(d):
            out[report] = HybridRetriever.load(d)
        else:
            chunks = [Chunk(chunk_id=i, page=0, text=p, doc_id=key) for i, p in enumerate(paras)]
            r = HybridRetriever.build(chunks, section_prefix=False)
            r.save(d)
            out[report] = r
        print(f"\r  index {n}/{len(paragraphs)}", end="", flush=True)
    print()
    return out


def rank(retriever, question: str, mode: str, params: dict, k: int = 10) -> List[str]:
    """Top-k paragraph ids for one task under one configuration."""
    from src import rerank

    if mode == "hybrid+rerank":
        pool = retriever.search(question, k=params["rerank_depth"], candidate_k=max(params["candidate_k"],
                                params["rerank_depth"]), rrf_k=params["rrf_k"], mode="hybrid")
        hits = rerank.rerank(question, pool, top_k=k)
        if pool and not any(getattr(h, "rerank_score", 0.0) for h in hits):
            raise RuntimeError(f"reranker did not run ({rerank.status()}): set RERANK_BACKEND=local")
    else:
        hits = retriever.search(question, k=k, candidate_k=params["candidate_k"], rrf_k=params["rrf_k"], mode=mode)
    return [str(h.chunk.chunk_id) for h in hits]


def memoise_reranker() -> None:
    """Cache cross-encoder scores per (query, passage) for this process.

    Tuning re-ranks the same pairs under many parameter combinations; the
    cross-encoder is deterministic, so caching changes speed, not results.
    """
    from src import rerank

    original = rerank._local_rerank
    cache: Dict[Tuple[str, str], float] = {}

    def cached(query: str, passages: List[str]) -> List[dict]:
        todo = [p for p in passages if (query, p) not in cache]
        if todo:
            for r in original(query, todo):
                cache[(query, todo[r["index"]])] = r["logit"]
        return [{"index": i, "logit": cache[(query, p)]} for i, p in enumerate(passages)]

    rerank._local_rerank = cached


def score_tasks(tasks: List[dict], indexes, mode: str, params: dict) -> List[dict]:
    rows = []
    for t in tasks:
        ranked = rank(indexes[t["report"]], t["question"], mode, params)
        rows.append({"report": t["report"], "question": t["question"], "ranked": ranked,
                     "recall@5": recall_at_k(ranked, t["qrels"], 5), "recall@10": recall_at_k(ranked, t["qrels"], 10),
                     "ndcg@10": ndcg_at_k(ranked, t["qrels"], 10), "mrr@10": mrr(ranked, t["qrels"], 10)})
    return rows


def tune(tasks: List[dict], indexes, mode: str) -> Tuple[dict, float]:
    """Best params for `mode` on dev tasks by mean nDCG@10."""
    keys = ["candidate_k", "rrf_k"] + (["rerank_depth"] if mode == "hybrid+rerank" else [])
    best, best_score = dict(DEFAULTS), -1.0
    for values in itertools.product(*(GRID[k] for k in keys)):
        params = {**DEFAULTS, **dict(zip(keys, values))}
        s = float(np.mean([r["ndcg@10"] for r in score_tasks(tasks, indexes, mode, params)]))
        if s > best_score:
            best, best_score = params, s
    return best, best_score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--modes", nargs="*", default=MODES)
    args = ap.parse_args()

    seed = set_seeds(args.seed)
    started = time.monotonic()
    paragraphs, tasks = load_tasks()
    reports = sorted(paragraphs)
    shuffled = reports[:]
    random.Random(seed).shuffle(shuffled)
    dev_reports = set(shuffled[: max(1, round(args.dev_share * len(reports)))])
    dev = [t for t in tasks if t["report"] in dev_reports]
    test = [t for t in tasks if t["report"] not in dev_reports]
    print(f"{len(reports)} reports, {len(tasks)} tasks with relevant paragraphs: dev {len(dev)}, test {len(test)}")

    indexes = build_indexes(paragraphs)
    memoise_reranker()

    # Single-ranking modes (bm25, dense) have nothing to tune: with one list,
    # candidate_k and rrf_k cannot change the order of the top 10.
    params, dev_scores = {}, {}
    for mode in args.modes:
        if args.no_tune or mode in ("bm25", "dense"):
            params[mode], dev_scores[mode] = dict(DEFAULTS), None
            continue
        params[mode], dev_scores[mode] = tune(dev, indexes, mode)
        print(f"  tuned {mode:<14} on dev: {params[mode]}  nDCG@10={dev_scores[mode]:.3f}")

    per_mode = {m: score_tasks(test, indexes, m, params[m]) for m in args.modes}
    metrics: Dict[str, dict] = {}
    for m, rows in per_mode.items():
        metrics[m] = {}
        for key in ("recall@5", "recall@10", "ndcg@10", "mrr@10"):
            v, lo, hi = bootstrap_ci([r[key] for r in rows])
            metrics[m][key] = {"value": v, "ci95": [lo, hi]}
    ref = "hybrid+rerank" if "hybrid+rerank" in per_mode else args.modes[-1]
    for m in per_mode:
        if m != ref:
            metrics[m]["p_ref_better_ndcg@10"] = paired_bootstrap(
                [r["ndcg@10"] for r in per_mode[ref]], [r["ndcg@10"] for r in per_mode[m]])

    from src import embeddings, rerank
    path = write_results(
        "retrieval_climretrieve", metrics=metrics,
        config={"dataset": "ClimRetrieve report-level V1", "dataset_commit": _commit(),
                "questions": "core 16", "params": params, "dev_ndcg@10": dev_scores,
                "dev_reports": sorted(dev_reports), "tuned": not args.no_tune,
                "embed_model": embeddings.active_model(), "rerank_model": rerank.active_model(),
                "reference_for_p_values": ref},
        n=len(test), split="test", seed=seed,
        per_item=[{"mode": m, **{k: v for k, v in r.items() if k != "ranked"}} for m, rs in per_mode.items() for r in rs],
    )
    print(f"\n{'mode':<15}{'R@5':>8}{'R@10':>8}{'nDCG@10':>9}{'MRR':>8}   (test, n={len(test)})")
    for m in args.modes:
        x = metrics[m]
        print(f"{m:<15}{x['recall@5']['value']:>8.3f}{x['recall@10']['value']:>8.3f}"
              f"{x['ndcg@10']['value']:>9.3f}{x['mrr@10']['value']:>8.3f}")
    print(f"→ {path}   ({time.monotonic() - started:.0f}s)")
    return 0


def _commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(DATA), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return ""


if __name__ == "__main__":
    sys.exit(main())
