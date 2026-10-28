"""Tests for Phase 4 deterministic parts: schema, span check, dedupe, extraction loop.

The detector and LLM are stubbed, so no model is needed.
Run from rag_app/:  python -m pytest tests/test_claims.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import Chunk  # noqa: E402
from src.claims import detect, extract  # noqa: E402
from src.claims.schema import Claim, ExtractedClaim, deduplicate, span_in_source  # noqa: E402

TEXT = ("Our company was founded in 1950 and operates six plants across India. "
        "We are committed to reducing our Scope 1 and 2 emissions by 40% by 2030 from a FY2019-20 baseline. "
        "The board met eleven times during the year under review.")
CHUNK = Chunk(chunk_id=4, page=12, text=TEXT, doc_id="cem-23", company_id="INE_CEM", fiscal_year="2023-24")

GOOD = {"verbatim_span": "reducing our Scope 1 and 2 emissions by 40% by 2030", "claim_type": "pct_reduction",
        "scope": ["2", "1"], "baseline_year": 2019, "target_year": 2030,
        "metric": "absolute Scope 1+2 emissions", "value": 40, "unit": "%",
        "is_quantified": True, "is_conditional": False, "relies_on_offsets": False}


def test_span_check_normalises_whitespace_and_quotes():
    assert span_in_source("reducing  our Scope 1\nand 2", TEXT)
    assert span_in_source("“quoted” text", 'some "quoted" text here')
    assert not span_in_source("reducing Scope 3 emissions", TEXT)
    assert not span_in_source("   ", TEXT)


def test_schema_validation():
    claim = ExtractedClaim(**GOOD)
    assert claim.scope == ["1", "2"]
    with pytest.raises(ValidationError):
        ExtractedClaim(**{**GOOD, "target_year": 3030})
    with pytest.raises(ValidationError):
        ExtractedClaim(**{**GOOD, "claim_type": "aspirational"})


def test_strict_schema_requires_every_field():
    schema = extract.strict_schema(extract.ExtractionResult)
    claim_def = schema["$defs"]["ExtractedClaim"]
    assert set(claim_def["required"]) == set(claim_def["properties"])
    assert claim_def["additionalProperties"] is False


def test_detect_filters_by_threshold():
    scorer = lambda sents: [0.9 if "committed" in s else 0.1 for s in sents]
    cands = detect.detect([CHUNK], scorer=scorer, min_score=0.5)
    assert len(cands) == 1 and "40%" in cands[0].sentence and cands[0].page == 12


def _run(responses):
    calls = iter(responses)
    stats = extract.ExtractionStats()
    cands = detect.detect([CHUNK], scorer=lambda s: [0.9 if "committed" in x else 0.0 for x in s], min_score=0.5)
    claims = extract.extract_claims(cands, {("cem-23", 4): CHUNK},
                                    generator=lambda *a: next(calls), stats=stats)
    return claims, stats


def test_extraction_attaches_provenance():
    claims, stats = _run([json.dumps({"claims": [GOOD]})])
    assert len(claims) == 1
    c = claims[0]
    assert (c.company_id, c.fiscal_year, c.page, c.source_chunk_id) == ("INE_CEM", "2023-24", 12, 4)
    assert c.claim_id.startswith("cem-23:c4:")
    assert stats.span_validity == 1.0


def test_invented_span_is_rejected():
    bad = {**GOOD, "verbatim_span": "We will be net zero by 2040"}
    claims, stats = _run([json.dumps({"claims": [bad]})])
    assert claims == [] and stats.span_rejected == 1 and stats.span_validity == 0.0


def test_invalid_json_retried_once_then_discarded():
    claims, stats = _run(["not json", json.dumps({"claims": [GOOD]})])
    assert len(claims) == 1 and stats.retries == 1

    claims, stats = _run(["not json", '{"claims": [{"claim_type": "x"}]}'])
    assert claims == [] and stats.invalid_json == 1


def test_deduplicate_merges_repeats_across_pages():
    def mk(page, span, value=40.0):
        return Claim(**{**GOOD, "verbatim_span": span, "value": value}, claim_id=f"x{page}", company_id="c",
                     fiscal_year="2023-24", doc_id="d", page=page, source_chunk_id=page)
    claims = [mk(40, "cut Scope 1 and 2 emissions by 40% by 2030"),
              mk(3, "reducing our Scope 1 and 2 emissions by 40% by 2030"),
              mk(41, "cut emissions by 25% by 2030", value=25.0)]
    out = deduplicate(claims)
    assert len(out) == 2
    first = next(c for c in out if c.value == 40.0)
    assert first.page == 3 and first.also_on_pages == [40]


def test_rule_fill_only_from_span_and_is_recorded():
    nulls = {**GOOD, "baseline_year": None, "target_year": None, "scope": None}
    claims, stats = _run([json.dumps({"claims": [nulls]})])
    c = claims[0]
    # span "reducing our Scope 1 and 2 emissions by 40% by 2030" states target and scope,
    # not the baseline (that is outside the span), so baseline stays null
    assert c.target_year == 2030 and c.scope == ["1", "2"] and c.baseline_year is None
    assert sorted(c.rule_filled) == ["scope", "target_year"]
    assert stats.rule_filled == {"target_year": 1, "scope": 1}


def test_one_llm_call_per_chunk():
    two = Chunk(chunk_id=4, page=12, doc_id="cem-23",
                text="We will achieve net zero emissions by 2040 across operations. "
                     "We are committed to sourcing 60% renewable electricity by 2030 for all plants.")
    calls = []

    def gen(system, user, schema):
        calls.append(user)
        return json.dumps({"claims": []})
    cands = detect.detect([two], scorer=lambda s: [0.9] * len(s), min_score=0.5)
    stats = extract.ExtractionStats()
    extract.extract_claims(cands, {("cem-23", 4): two}, generator=gen, stats=stats)
    assert len(cands) == 2 and len(calls) == 1 and "1. We will" in calls[0] and "2. We are" in calls[0]


def test_deduplicate_drops_fragments_from_same_chunk():
    def mk(span, chunk=4):
        return Claim(**{**GOOD, "verbatim_span": span, "is_quantified": False, "claim_type": "generic",
                        "value": None, "unit": None}, claim_id=span[:5], company_id="c", fiscal_year="2023-24",
                     doc_id="d", page=11, source_chunk_id=chunk)
    whole = mk("JKCL has identified four major strategies to reduce its carbon footprint")
    assert deduplicate([whole, mk("to reduce its carbon footprint")]) == [whole]
    # the same words in a different chunk are not a fragment of this claim
    other = mk("to reduce its carbon footprint", chunk=9)
    assert len(deduplicate([whole, other])) == 2


def test_scope_with_hyphen():
    from src.climate import parse_scopes
    assert parse_scopes("Absolute Gross GHG Scope-1 & 2 563 kg CO2/t") == ["1", "2"]
