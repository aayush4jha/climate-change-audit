"""Optional LangSmith tracing that degrades to a no-op.

Tracing is for development and error analysis ("why did claim 47 come out
Contradicted?"), never for the paper's numbers — those come from eval/ results
files. So it must never be a hard dependency: when langsmith is not installed or
LANGSMITH_TRACING is not "true", traceable() returns the function unchanged and
wrap_client() returns the client unchanged.

  @traceable(name="judge")          decorate any pipeline stage
  client = wrap_client(OpenAI(...))  trace every LLM call on an OpenAI-compatible client
"""
from __future__ import annotations

import os
from typing import Any, Callable, Optional


def enabled() -> bool:
    """Whether traces are being sent."""
    if os.getenv("LANGSMITH_TRACING", "").strip().lower() != "true":
        return False
    try:
        import langsmith  # noqa: F401
    except ImportError:
        return False
    return True


def traceable(name: Optional[str] = None, run_type: str = "chain") -> Callable:
    """Decorator: a LangSmith span when tracing is on, the bare function otherwise."""
    def decorate(fn: Callable) -> Callable:
        if not enabled():
            return fn
        from langsmith import traceable as _traceable
        return _traceable(name=name or fn.__name__, run_type=run_type)(fn)
    return decorate


def wrap_client(client: Any) -> Any:
    """Wrap an OpenAI SDK client so each completion is traced."""
    if not enabled():
        return client
    from langsmith.wrappers import wrap_openai
    return wrap_openai(client)
