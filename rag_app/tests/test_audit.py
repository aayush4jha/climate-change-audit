"""Tests for Phase 9 aggregation: risk score, Kendall tau, sensitivity, report wording."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audit import aggregate, report  # noqa: E402
from src.claims.schema import Claim  # noqa: E402
from src.companies import Company  # noqa: E402


def claim(cid, vague_score):
    return Claim(claim_id=cid, company_id="INE1", fiscal_year="2023-24", doc_id="d", page=1, source_chunk_id=1,
                 verbatim_span=f"claim {cid}", claim_type="generic", is_quantified=False, is_conditional=False,
                 relies_on_offsets=False, vagueness_score=vague_score, vague=vague_score >= 0.5)


def test_risk_components_and_bounds():
    cs = [claim("a", 0.2), claim("b", 0.6), claim("c", 0.4), claim("d", 0.8)]
    vs = {"a": {"final_verdict": "Supported"}, "b": {"final_verdict": "Contradicted"},
          "c": {"final_verdict": "Unverifiable"}, "d": {"final_verdict": "Vague"}}
    r = aggregate.company_risk("INE1", cs, vs, cross_year_flags=3)
    assert r.mean_vagueness == pytest.approx(0.5)
    assert r.share_contradicted == 0.25 and r.share_unverifiable == 0.25
    assert r.risk == pytest.approx(0.3 * 0.5 + 0.35 * 0.25 + 0.15 * 0.25 + 0.2 * 1.0)
    assert 0 <= r.risk <= 1


def test_kendall_tau():
    assert aggregate.kendall_tau(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert aggregate.kendall_tau(["a", "b", "c"], ["c", "b", "a"]) == -1.0
    assert aggregate.kendall_tau(["a", "b", "c", "d"], ["b", "a", "c", "d"]) == pytest.approx(4 / 6)


def test_sensitivity_stable_when_one_company_dominates_every_term():
    comps = {"high": {"vagueness": 0.9, "contradicted": 0.8, "unverifiable": 0.7, "cross_year": 1.0},
             "mid": {"vagueness": 0.5, "contradicted": 0.4, "unverifiable": 0.4, "cross_year": 0.3},
             "low": {"vagueness": 0.1, "contradicted": 0.0, "unverifiable": 0.1, "cross_year": 0.0}}
    s = aggregate.sensitivity(comps, n_draws=200)
    assert s["tau_min"] == 1.0 and s["n_companies"] == 3


def test_report_wording_is_risk_flags(tmp_path):
    cs = [claim("a", 0.2)]
    vs = {"a": {"final_verdict": "Contradicted", "judge_verdict": "Contradicted", "confidence": 0.7,
                "rationale": ["Emissions rose."], "evidence_ids": ["report:d:p2:c3"], "quotes": [], "guard_log": []}}
    bundles = {"a": {"evidence": {"report": [{"evidence_id": "report:d:p2:c3", "source_type": "report",
                                              "text": "Scope 1 rose 27%.", "url_or_citation": "d page 2", "date": "2023-24"}]}}}
    comp = Company(name="Example Ltd", isin="INE1", nse_symbol="EX", sector="cement")
    paths = report.write_company_report(comp, aggregate.company_risk("INE1", cs, vs), cs, vs, bundles, tmp_path)
    md = paths["md"].read_text()
    assert "risk flags for human review" in md and "greenwashing" not in md.lower().replace("not a finding of greenwashing", "")
    assert "evidence conflicts with the claim" in md and "report:d:p2:c3" in md
    assert json.loads(paths["json"].read_text())["claims"][0]["cited_evidence"][0]["text"] == "Scope 1 rose 27%."
