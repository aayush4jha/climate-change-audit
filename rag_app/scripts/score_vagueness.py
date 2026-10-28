"""Re-score the vagueness of existing claims (pipeline stage 3) without re-extracting.

    python -m scripts.score_vagueness            # every document with claims.jsonl

Run this after `python -m eval.vagueness_eval fit` saves a trained model, so
claims scored by the uncalibrated fallback get the calibrated score.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import service  # noqa: E402
from src.claims.pipeline import load_claims  # noqa: E402
from src.claims.vagueness import VaguenessModel, default_scorers, score_claims  # noqa: E402


def main() -> int:
    model, scorers = VaguenessModel.load(), default_scorers()
    print(f"vagueness model: {model.model_id}" + ("" if model.calibrated else "  (UNCALIBRATED fallback)"))
    for meta in service.list_documents():
        doc_dir = service.STORAGE / meta.id
        claims = load_claims(doc_dir)
        if not claims:
            continue
        score_claims(claims, model=model, scorers=scorers)
        tmp = doc_dir / "claims.jsonl.tmp"          # atomic: other pipeline steps may be reading
        with open(tmp, "w", encoding="utf-8") as f:
            for c in claims:
                f.write(c.model_dump_json() + "\n")
        os.replace(tmp, doc_dir / "claims.jsonl")
        stats_p = doc_dir / "claims_stats.json"
        if stats_p.exists():
            stats = json.loads(stats_p.read_text())
            stats.update(vague=sum(c.vague for c in claims), vagueness_model=model.model_id)
            stats_p.write_text(json.dumps(stats, indent=2))
        print(f"{meta.id}: {sum(c.vague for c in claims)}/{len(claims)} vague")
    return 0


if __name__ == "__main__":
    sys.exit(main())
