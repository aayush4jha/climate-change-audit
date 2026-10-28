"""Phase 7 numeric checker on hand-built trajectories (plan: on track, off track,
missing years, changed baseline). Run from rag_app/:  python -m pytest tests/test_numeric_check.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.claims.schema import Claim  # noqa: E402
from src.verify import numeric_check as nc  # noqa: E402


def target(value=40.0, baseline=2019, target_year=2029, scope=("1", "2"), ctype="pct_reduction",
           fy="2023-24", span="reduce Scope 1 and 2 emissions by 40% by FY2030", claim_id="c1"):
    return Claim(claim_id=claim_id, company_id="INE1", fiscal_year=fy, doc_id="d", page=1, source_chunk_id=1,
                 verbatim_span=span, claim_type=ctype, scope=list(scope) if scope else None,
                 baseline_year=baseline, target_year=target_year, value=value, unit="%",
                 is_quantified=True, is_conditional=False, relies_on_offsets=False)


def rows(series: dict, metric="scope1_emissions", split_scope2=True):
    """Metric rows for {start_year: total}; split 80/20 into Scope 1 / Scope 2 by default."""
    out = []
    for y, v in series.items():
        fy = nc.fy_label(y)
        if split_scope2:
            out.append({"metric": "scope1_emissions", "fiscal_year": fy, "canonical_value": 0.8 * v,
                        "canonical_unit": "tCO2e", "page": 11, "doc_id": "d", "is_primary": True})
            out.append({"metric": "scope2_emissions", "fiscal_year": fy, "canonical_value": 0.2 * v,
                        "canonical_unit": "tCO2e", "page": 11, "doc_id": "d", "is_primary": True})
        else:
            out.append({"metric": metric, "fiscal_year": fy, "canonical_value": v, "canonical_unit": "x",
                        "page": 11, "doc_id": "d", "is_primary": True})
    return out


def test_on_track():
    # -40% over 10 years needs ~-5%/yr; this company cut 25% in 4 years (~-7%/yr)
    r = nc.check_target(target(), rows({2019: 1000, 2021: 870, 2023: 750}))
    assert r.status == nc.ON_TRACK
    assert r.series == "scope1+scope2_emissions"
    assert r.change_to_date == pytest.approx(-0.25)
    assert r.required_annual == pytest.approx(0.6 ** 0.1 - 1)
    assert r.observed_annual == pytest.approx(0.75 ** 0.25 - 1)
    assert len(r.sources) == 6                          # scope 1 + scope 2 for 3 years, all cited


def test_off_track_when_emissions_rise():
    r = nc.check_target(target(), rows({2019: 1000, 2022: 1080, 2023: 1100}))
    assert r.status == nc.OFF_TRACK and r.change_to_date == pytest.approx(0.10)
    assert r.projected_change > 0


def test_already_met():
    r = nc.check_target(target(value=20), rows({2019: 1000, 2023: 790}))
    assert r.status == nc.ON_TRACK and r.reason == "target already met"


def test_missing_baseline_year_is_insufficient_but_keeps_trend():
    # the real JK Cement situation: a FY2019-20 baseline, but only FY23 and FY24 reported
    r = nc.check_target(target(value=21.7), rows({2022: 8_405_201, 2023: 10_702_950}))
    assert r.status == nc.INSUFFICIENT and "FY2019-20 not reported" in r.reason
    assert r.yoy_change == pytest.approx(10_702_950 / 8_405_201 - 1)
    assert r.latest_year == 2023


def test_not_a_reduction_target():
    r = nc.check_target(target(ctype="net_zero", value=None), rows({2019: 1}))
    assert r.status == nc.INSUFFICIENT and "not a quantified" in r.reason


def test_intensity_target_uses_intensity_series():
    claim = target(ctype="intensity", value=10, span="reduce emission intensity by 10% per tonne by FY2030")
    data = rows({2019: 0.60, 2023: 0.565}, metric="scope1_2_intensity_physical", split_scope2=False)
    r = nc.check_target(claim, data)
    assert r.series == "scope1_2_intensity_physical"
    assert r.change_to_date == pytest.approx(0.565 / 0.60 - 1)
    assert r.status == nc.ON_TRACK                      # -5.8% in 4 of 10 years beats the required pace


def test_facility_rows_are_ignored():
    data = rows({2019: 1000, 2023: 700})
    data.append({"metric": "scope1_emissions", "fiscal_year": "2023-24", "canonical_value": 5.0,
                 "canonical_unit": "tCO2e", "page": 13, "doc_id": "d", "is_primary": False})
    assert nc.check_target(target(), data).latest_value == pytest.approx(700)


def test_cross_year_flags_moved_target_and_changed_baseline():
    fy23 = target(fy="2022-23", baseline=2017, target_year=2030, value=30, claim_id="a")
    fy24 = target(fy="2023-24", baseline=2019, target_year=2035, value=30, claim_id="b")
    flags = {f["flag"]: f for f in nc.cross_year_flags([fy24, fy23])}
    assert flags["baseline_year_changed"]["before"] == 2017 and flags["baseline_year_changed"]["after"] == 2019
    assert flags["target_year_moved"]["after"] == 2035
    assert "target_value_changed" not in flags


def test_restated_baseline_value():
    by_report = {"2022-23": [{"metric": "scope1_emissions", "fiscal_year": "2021-22", "canonical_value": 100.0}],
                 "2023-24": [{"metric": "scope1_emissions", "fiscal_year": "2021-22", "canonical_value": 90.0}]}
    f = nc.baseline_value_flags(by_report)
    assert len(f) == 1 and f[0]["relative_change"] == pytest.approx(-0.10)
    assert nc.baseline_value_flags(by_report, tolerance=0.2) == []
