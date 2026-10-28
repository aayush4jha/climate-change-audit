"""The claim schema: what a verifiable corporate climate claim is made of.

This is contribution 1 of the paper, so every field has one meaning:

  verbatim_span     the exact claim text; must be a substring of the source
                    chunk (checked by span_in_source), which is what ties every
                    claim back to the report and blocks invented claims
  claim_type        net_zero | pct_reduction | renewable_share | offset_based |
                    intensity | generic
  scope             GHG scopes covered, None when the claim does not say
  baseline_year / target_year / metric / value / unit
                    the quantitative core; None when absent — absence is what
                    the vagueness score (Phase 5) measures, so never guess.
                    Years are calendar years; an Indian fiscal year is recorded
                    as its start year (FY2019-20 = FY20 -> 2019)
  is_quantified     a number is stated
  is_conditional    "subject to…", "if policy allows…"
  relies_on_offsets the target is met partly through offsets / credits

Fields the extractor (LLM) fills are separated from provenance fields the
pipeline fills, so the JSON schema given to the model never asks it for page
numbers or ids it cannot know.
"""
from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ClaimType = Literal["net_zero", "pct_reduction", "renewable_share", "offset_based", "intensity", "generic"]
Scope = Literal["1", "2", "3"]


class ExtractedClaim(BaseModel):
    """What the LLM fills from one sentence plus its chunk context."""
    verbatim_span: str = Field(description="The claim copied exactly from the source text")
    claim_type: ClaimType
    scope: Optional[List[Scope]] = Field(default=None, description="GHG scopes covered; null if unstated")
    baseline_year: Optional[int] = None
    target_year: Optional[int] = None
    metric: Optional[str] = Field(default=None, description='e.g. "absolute Scope 1+2 emissions"')
    value: Optional[float] = Field(default=None, description="e.g. 40.0 for a 40% reduction")
    unit: Optional[str] = Field(default=None, description='e.g. "%", "tCO2e"')
    is_quantified: bool
    is_conditional: bool
    relies_on_offsets: bool

    @field_validator("scope")
    @classmethod
    def _sorted_unique(cls, v):
        return sorted(set(v)) if v else None

    @field_validator("baseline_year", "target_year")
    @classmethod
    def _plausible_year(cls, v):
        if v is not None and not 1990 <= v <= 2100:
            raise ValueError(f"implausible year {v}")
        return v


class Claim(ExtractedClaim):
    """An extracted claim plus provenance filled by the pipeline."""
    claim_id: str
    company_id: str
    fiscal_year: str
    doc_id: str
    page: int
    source_chunk_id: int
    detector_score: Optional[float] = None
    also_on_pages: List[int] = Field(default_factory=list)
    # Fields the model left null that a deterministic rule filled from the
    # verbatim span (extract._rule_fill) — kept so rule vs. model can be audited.
    rule_filled: List[str] = Field(default_factory=list)
    # Stage 3 (vagueness.py). vagueness_model names what produced the score:
    # a trained, calibrated model id, or "heuristic-uncalibrated" before one exists.
    vagueness_score: Optional[float] = None
    vague: Optional[bool] = None
    vagueness_features: Dict[str, float] = Field(default_factory=dict)
    vagueness_model: Optional[str] = None


_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


def normalize_span(text: str) -> str:
    """Whitespace-collapsed, quote-normalised, lower-cased text for comparisons."""
    return _WS.sub(" ", (text or "").translate(_QUOTES)).strip().lower()


def span_in_source(span: str, source: str) -> bool:
    """The verbatim-span check (hallucination control 2): span occurs in source."""
    s = normalize_span(span)
    return bool(s) and s in normalize_span(source)


def make_claim_id(doc_id: str, chunk_id: int, span: str) -> str:
    """Stable id: same claim text in the same chunk always gets the same id."""
    digest = hashlib.sha1(f"{doc_id}|{chunk_id}|{normalize_span(span)}".encode()).hexdigest()[:10]
    return f"{doc_id}:c{chunk_id}:{digest}"


def deduplicate(claims: List[Claim]) -> List[Claim]:
    """Merge the same claim repeated across pages (chairman's letter + Principle 6).

    Two claims are the same when their normalised spans match, or when they
    agree on every quantitative field and type. The earliest page is kept and the
    others are recorded in also_on_pages.
    """
    def key(c: Claim):
        if c.is_quantified:
            return ("q", c.claim_type, tuple(c.scope or ()), c.baseline_year, c.target_year, c.value, c.unit)
        return ("s", normalize_span(c.verbatim_span))

    kept: dict = {}
    by_span: dict = {}
    for c in sorted(claims, key=lambda c: (c.page, c.source_chunk_id)):
        span = normalize_span(c.verbatim_span)
        first = kept.get(key(c)) or by_span.get(span)
        if first is None:
            kept[key(c)] = c
            by_span[span] = c
        elif c.page != first.page and c.page not in first.also_on_pages:
            first.also_on_pages.append(c.page)
    unique = list({id(c): c for c in kept.values()}.values())
    # A non-quantified claim whose span sits inside another claim's span from
    # the same chunk is a fragment of it (a mis-split sentence), not a claim.
    return [c for c in unique if c.is_quantified or not any(
        o is not c and o.doc_id == c.doc_id and o.source_chunk_id == c.source_chunk_id
        and normalize_span(c.verbatim_span) in normalize_span(o.verbatim_span)
        and len(o.verbatim_span) > len(c.verbatim_span)
        for o in unique)]
