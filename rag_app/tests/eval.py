"""Deprecated entry point — kept so existing commands still work.

The old harness here ran ConversationalRAG, which is not the pipeline the
server serves. It now forwards to eval.golden_qa, which runs
DocumentIntelligenceRAG and writes a results file. Same arguments.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.golden_qa import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
