#!/usr/bin/env bash
# Full corpus pipeline, stages 1-6, unattended. Logs to logs/corpus_<date>.log.
#   bash scripts/run_corpus.sh
# Models run on CPU: on Apple GPUs (MPS) every new input length compiles a new
# graph, which stalled variable-length embedding and reranking jobs.
set -uo pipefail
cd "$(dirname "$0")/.."
export INDEX_IMAGES=false EMBED_BACKEND=local RERANK_BACKEND=local HF_HUB_OFFLINE=1 \
       LOCAL_EMBED_DEVICE=cpu RERANK_DEVICE=cpu PYTHONUNBUFFERED=1
PY=.venv/bin/python
step() { echo "=== $(date '+%H:%M:%S') $*"; }
step "1. index";        $PY -W ignore -m scripts.index_corpus --manifest data/raw/brsr/manifest.csv
step "2. claims";       $PY -W ignore -m scripts.extract_claims --workers 4 --max-candidates 40
step "3. evidence";     $PY -W ignore -m scripts.build_evidence
step "4. verify";       $PY -W ignore -m scripts.verify_claims --workers 4
step "5. audit";        $PY -W ignore -m scripts.run_audit
step "6. tables";       $PY -W ignore -m eval.make_tables
step "done"
