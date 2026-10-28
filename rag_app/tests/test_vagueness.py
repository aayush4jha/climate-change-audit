"""Tests for Phase 5: vagueness features, fallback vs trained model, calibration, fit.

ClimateBERT scorers are stubbed. Run from rag_app/:  python -m pytest tests/test_vagueness.py -q
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import calibration, vagueness_eval  # noqa: E402
from src.claims import vagueness as vg  # noqa: E402
from src.claims.schema import Claim  # noqa: E402

BASE = dict(claim_id="x", company_id="INE1", fiscal_year="2023-24", doc_id="d", page=1, source_chunk_id=1,
            is_conditional=False, relies_on_offsets=False)
SPECIFIC = Claim(**BASE, verbatim_span="reduce Scope 1 and 2 emissions by 21.7% from FY2019-20 to FY2029-30",
                 claim_type="pct_reduction", scope=["1", "2"], baseline_year=2019, target_year=2029,
                 value=21.7, unit="%", is_quantified=True)
VAGUE = Claim(**BASE, verbatim_span="We aim to strive towards a greener future where feasible",
              claim_type="generic", is_quantified=False)
STUB = {"specificity_p": lambda t: [0.95 if "%" in s else 0.1 for s in t],
        "commitment_p": lambda t: [0.8] * len(t)}


def test_hedges_and_features():
    assert vg.hedge_hits(VAGUE.verbatim_span) >= 3
    assert vg.hedge_hits(SPECIFIC.verbatim_span) == 0
    f = vg.features(VAGUE, 0.1, 0.8)
    assert f["missing_frac"] == 1.0 and f["is_quantified"] == 0.0 and set(f) == set(vg.FEATURES)
    assert vg.features(SPECIFIC, 0.9, 0.8)["missing_frac"] == 0.0


def test_fallback_is_flagged_uncalibrated(tmp_path):
    model = vg.VaguenessModel.load(tmp_path / "absent.json")
    assert not model.calibrated and model.model_id == vg.FALLBACK_ID
    claims = vg.score_claims([SPECIFIC.model_copy(), VAGUE.model_copy()], model=model, scorers=STUB)
    spec, vague = claims
    assert spec.vagueness_score < 0.2 and not spec.vague
    assert vague.vagueness_score > 0.8 and vague.vague
    assert all(c.vagueness_model == vg.FALLBACK_ID for c in claims)


def test_trained_model_roundtrip(tmp_path):
    coef = {f: 0.0 for f in vg.FEATURES}
    coef["missing_frac"] = 4.0
    model = vg.VaguenessModel(coef=coef, intercept=-2.0, threshold=0.6, model_id="lr-test")
    path = tmp_path / "m.json"
    model.save(path)
    loaded = vg.VaguenessModel.load(path)
    assert loaded.calibrated and loaded.model_id == "lr-test" and loaded.threshold == 0.6
    f = vg.features(VAGUE, 0.1, 0.8)
    assert loaded.score(f) == pytest.approx(1 / (1 + np.exp(-2.0)))


def test_ece():
    # perfectly calibrated: predictions equal observed rates
    assert calibration.ece([0.0] * 10 + [1.0] * 10, [0] * 10 + [1] * 10) == pytest.approx(0.0)
    # always 0.9 confident, 50% right -> gap 0.4
    assert calibration.ece([0.9] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.4)


def test_split_is_by_company_and_seeded():
    comps = [f"C{i}" for i in range(10)] * 3
    dev, test = vagueness_eval.split_companies(comps, 0.3, seed=13)
    assert len(dev) == 3 and len(test) == 7 and not set(dev) & set(test)
    assert vagueness_eval.split_companies(comps, 0.3, seed=13) == (dev, test)
    with pytest.raises(ValueError):
        vagueness_eval.split_companies(["only"], 0.3, seed=1)


def test_fit_end_to_end_on_synthetic_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr("eval.common.RESULTS", tmp_path / "results")
    rng = np.random.default_rng(0)
    rows = []
    for c in range(10):
        for i in range(20):
            vague = int(rng.random() < 0.5)
            f = {k: 0.0 for k in vg.FEATURES}
            f["missing_frac"] = float(np.clip(0.8 * vague + rng.normal(0.1, 0.15), 0, 1))
            f["specificity_p"] = float(np.clip(0.9 - 0.7 * vague + rng.normal(0, 0.1), 0, 1))
            f["hedge_hits"] = float(rng.poisson(1.5 if vague else 0.2))
            rows.append({"claim_id": f"{c}-{i}", "company_id": f"C{c}", "vague": "y" if vague else "n",
                         "features_json": json.dumps(f)})
    sheet = tmp_path / "sheet.csv"
    with open(sheet, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "company_id", "vague", "features_json"])
        w.writeheader()
        w.writerows(rows)

    monkeypatch.setattr("sys.argv", ["x", "fit", str(sheet), "--dry-run"])
    assert vagueness_eval.main() == 0
    out = next((tmp_path / "results" / "vagueness_fit").glob("*.json"))
    m = json.loads(out.read_text())["metrics"]
    assert m["test"]["f1"]["value"] > 0.85
    assert m["coefficients"]["missing_frac"] > 0 and m["coefficients"]["specificity_p"] < 0
    assert out.with_suffix(".png").exists()
