"""Tests for the eval tooling: XBRL gold parsing, extraction scoring, statistics.

Run from rag_app/:  python -m pytest tests/test_eval_tools.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import extraction_xbrl, stats, xbrl_gold  # noqa: E402

XBRL = """<?xml version="1.0" encoding="UTF-8"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:x="http://example.org/brsr">
  <xbrli:context id="CY"><xbrli:period><xbrli:startDate>2023-04-01</xbrli:startDate><xbrli:endDate>2024-03-31</xbrli:endDate></xbrli:period></xbrli:context>
  <xbrli:context id="PY"><xbrli:period><xbrli:startDate>2022-04-01</xbrli:startDate><xbrli:endDate>2023-03-31</xbrli:endDate></xbrli:period></xbrli:context>
  <xbrli:unit id="tCO2e"><xbrli:measure>x:tCO2e</xbrli:measure></xbrli:unit>
  <x:TotalScope1Emissions contextRef="CY" unitRef="tCO2e" decimals="0">120345</x:TotalScope1Emissions>
  <x:TotalScope1Emissions contextRef="PY" unitRef="tCO2e" decimals="0">131002</x:TotalScope1Emissions>
  <x:NameOfTheCompany contextRef="CY">Example Cement Limited</x:NameOfTheCompany>
</xbrli:xbrl>"""


def test_parse_facts_maps_periods_to_fiscal_years(tmp_path):
    p = tmp_path / "f.xml"
    p.write_text(XBRL)
    facts = {(f["element"], f["fiscal_year"]): f for f in xbrl_gold.parse_facts(p)}
    assert facts[("TotalScope1Emissions", "2023-24")]["value"] == 120345
    assert facts[("TotalScope1Emissions", "2022-23")]["unit"] == "tCO2e"
    assert not any(e == "NameOfTheCompany" for e, _ in facts)     # non-numeric skipped


def test_extraction_scoring_prefers_current_year_column():
    gold = {"company_id": "INE1", "fiscal_year": "2022-23", "metric": "scope1_emissions",
            "value": 131002, "unit": "tCO2e"}
    rows = [
        # comparative column of the 2023-24 report, restated
        {"company_id": "INE1", "fiscal_year": "2022-23", "report_fiscal_year": "2023-24",
         "metric": "scope1_emissions", "canonical_value": 129000, "canonical_unit": "tCO2e", "scope": ["1"]},
        # the 2022-23 report's own column
        {"company_id": "INE1", "fiscal_year": "2022-23", "report_fiscal_year": "2022-23",
         "metric": "scope1_emissions", "canonical_value": 131002, "canonical_unit": "tCO2e", "scope": ["1"]},
    ]
    pred = extraction_xbrl.index_predictions(rows)[("INE1", "2022-23", "scope1_emissions")]
    result = extraction_xbrl.score(gold, pred)
    assert result["exact"] and result["within_1pct"] and result["unit_correct"] and result["scope_correct"]
    assert not extraction_xbrl.score(gold, None)["covered"]


def test_within_tolerance_but_not_exact():
    gold = {"metric": "scope2_emissions", "value": 1000.0, "unit": "tCO2e"}
    r = extraction_xbrl.score(gold, {"canonical_value": 1009.0, "canonical_unit": "tCO2e", "scope": ["2"]})
    assert r["within_1pct"] and not r["exact"]


def test_bootstrap_ci_brackets_mean():
    point, low, high = stats.bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    assert point == pytest.approx(0.7) and low <= point <= high


def test_mcnemar():
    a = [True] * 10 + [False] * 2
    b = [False] * 10 + [True] * 2
    n_ab, n_ba, p = stats.mcnemar(a, b)
    assert (n_ab, n_ba) == (10, 2) and p < 0.05
    assert stats.mcnemar([True, False], [True, False])[2] == 1.0


def test_handcheck_scoring(tmp_path, monkeypatch):
    import csv
    import json

    from eval import claims_handcheck as hc

    monkeypatch.setattr("eval.common.RESULTS", tmp_path / "results")
    header = ["claim_id", "rule_filled", "is_claim"] + [x for f in hc.FIELDS for x in (f, f"gold_{f}")]
    base = {f: "null" for f in hc.FIELDS}
    rows = [
        # correct everywhere (blank gold = correct); target_year was rule-filled
        {**base, "claim_id": "a", "rule_filled": "target_year", "is_claim": "y",
         "claim_type": "pct_reduction", "value": "40", "target_year": "2030"},
        # wrong claim_type, value off by 0.5% (inexact but within 1%)
        {**base, "claim_id": "b", "rule_filled": "", "is_claim": "y",
         "claim_type": "generic", "gold_claim_type": "net_zero", "value": "201", "gold_value": "200"},
        # not a claim: excluded from field accuracy
        {**base, "claim_id": "c", "rule_filled": "", "is_claim": "n", "claim_type": "generic"},
        # not annotated yet: ignored
        {**base, "claim_id": "d", "rule_filled": "", "is_claim": ""},
    ]
    sheet = tmp_path / "sheet.csv"
    with open(sheet, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(rows)

    monkeypatch.setattr("sys.argv", ["x", "score", str(sheet)])
    assert hc.main() == 0
    result = json.loads(next((tmp_path / "results" / "claims_handcheck").glob("*.json")).read_text())
    m = result["metrics"]
    assert m["claim_precision"]["value"] == pytest.approx(2 / 3)
    assert m["per_field"]["claim_type"]["exact"]["value"] == 0.5
    assert m["per_field"]["value"]["exact"]["value"] == 0.5
    assert m["per_field"]["value"]["within_1pct"]["value"] == 1.0
    assert m["per_field"]["target_year"]["exact_rule_filled"] == {"value": 1.0, "ci95": [1.0, 1.0], "n": 1}
    assert m["per_field"]["target_year"]["exact"]["n"] == 1


def test_rq3_truth_and_scoring():
    from eval import rq3_numeric as rq3

    task = {"source": "synthetic", "values": {2019: 1000.0, 2021: 900.0, 2023: 800.0}, "baseline_year": 2019,
            "target_year": 2029, "target_reduction": 0.3}
    t = rq3.truth(task)
    assert t["status"] == "on_track" and t["change_to_date"] == pytest.approx(-0.2)
    perfect = lambda s, u, sc: json.dumps(t)
    off = lambda s, u, sc: json.dumps({**t, "change_to_date": -0.25, "status": "off_track"})
    items = [{**task, "truth": t, "llm": rq3.ask_llm(task, perfect)},
             {**task, "truth": t, "llm": rq3.ask_llm(task, off)},
             {**task, "truth": t, "llm": rq3.ask_llm(task, lambda s, u, sc: "garbage")}]
    m = rq3.score(items)
    assert m["invalid"] == 1 and m["status_accuracy"]["value"] == pytest.approx(1 / 3)
    assert m["change_to_date"]["share_within_1pct"] == 0.5
    assert "2019" not in rq3.prompt(task).split("baseline_year = ")[0]
