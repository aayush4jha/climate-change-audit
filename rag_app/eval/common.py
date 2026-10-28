"""Shared plumbing for every evaluation script: paths, seeds, results files.

Every script in eval/ ends by calling write_results(), which writes
results/<experiment>/<timestamp>.json in the shape fixed by Part E.3 of the
implementation plan. The file records the git commit, the model behind each
pipeline role and the package versions, so any number in the paper can be traced
back to the exact code and models that produced it.

A dirty working tree is recorded rather than refused: refusing would make
iterating painful, and "git_dirty": true is enough to keep such a run out of the
paper.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata as _pkg_metadata
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent          # rag_app/
RESULTS = ROOT / "results"
DATA = ROOT / "data"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

DEFAULT_SEED = 13

_TRACKED_PACKAGES = (
    "PyMuPDF", "opendataloader-pdf", "faiss-cpu", "rank-bm25", "numpy",
    "openai", "google-genai", "sentence-transformers", "torch", "transformers",
)


def set_seeds(seed: int = DEFAULT_SEED) -> int:
    """Seed every RNG the pipeline can touch. Returns the seed for recording."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    return seed


def _git(*args: str) -> str:
    """Run a git command in the repo, returning '' when git is unavailable."""
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except Exception:
        return ""


def model_versions() -> Dict[str, str]:
    """The model behind each pipeline role under the current environment."""
    from src import embeddings, llm, rerank
    return {
        "llm_backend": llm.active_backend(),
        "llm": llm.active_model(),
        "embed_backend": embeddings.active_backend(),
        "embed": embeddings.active_model(),
        "embed_revision": os.getenv("LOCAL_EMBED_REVISION", ""),
        "rerank_backend": rerank.active_backend(),
        "rerank": rerank.active_model(),
        "rerank_revision": os.getenv("RERANK_MODEL_REVISION", ""),
        "rerank_status": rerank.status(),
    }


def package_versions() -> Dict[str, str]:
    """Installed versions of the packages that can change a result."""
    out = {"python": sys.version.split()[0]}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = _pkg_metadata.version(name)
        except _pkg_metadata.PackageNotFoundError:
            out[name] = ""
    return out


def write_results(
    experiment: str,
    *,
    metrics: Dict[str, Any],
    config: Dict[str, Any],
    n: int,
    split: str = "all",
    seed: Optional[int] = None,
    per_item: Optional[list] = None,
) -> Path:
    """Write one run's results file and return its path."""
    from src.chunker import CHUNKER_VERSION

    now = datetime.now(timezone.utc)
    record = {
        "experiment": experiment,
        "split": split,
        "timestamp": now.isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "seed": seed,
        "chunker_version": CHUNKER_VERSION,
        "models": model_versions(),
        "packages": package_versions(),
        "config": config,
        "metrics": metrics,
        "n": n,
    }
    if per_item is not None:
        record["per_item"] = per_item

    out_dir = RESULTS / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
