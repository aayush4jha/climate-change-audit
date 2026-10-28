"""Convert legacy faiss.index files to vectors.npy (see src/retriever.py, "Why numpy, not FAISS").

    python -m scripts.migrate_faiss_indexes

Run this in its own process: it is the only code that still imports faiss, and
faiss must never share a process with CPU torch work on macOS. Vectors are
copied exactly (reconstruct_n) and the faiss.index file is left in place.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    import faiss

    converted = 0
    for idx in sorted((ROOT / "storage").rglob("faiss.index")):
        out = idx.with_name("vectors.npy")
        if out.exists():
            continue
        index = faiss.read_index(str(idx))
        np.save(out, index.reconstruct_n(0, index.ntotal).astype(np.float32))
        converted += 1
    print(f"converted {converted} index(es)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
