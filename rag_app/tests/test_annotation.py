"""Tests for the annotation workflow: kappa, agreement sheets, gold scoring."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import annotation as ann  # noqa: E402


def test_cohen_kappa_known_values():
    assert ann.cohen_kappa(list("yyyn"), list("yyyn")) == 1.0
    # textbook example: po = 0.7, pe = 0.5 -> kappa 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
    assert ann.cohen_kappa(a, b) == pytest.approx(0.4)
    assert ann.cohen_kappa([], []) is None


def _sheet(path: Path, rows):
    cols = ["claim_id", "verbatim_span"] + [x for f in ann.FIELDS for x in (f, f"gold_{f}")] + ann.ANNOTATOR_COLS
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def test_agree_counts_verdict_only_where_both_said_claim(tmp_path, monkeypatch):
    monkeypatch.setattr("eval.common.RESULTS", tmp_path / "results")
    a = [{"claim_id": "1", "verbatim_span": "x", "is_claim": "y", "vague": "n", "verdict": "Supported"},
         {"claim_id": "2", "verbatim_span": "x", "is_claim": "y", "vague": "y", "verdict": "Vague"},
         {"claim_id": "3", "verbatim_span": "x", "is_claim": "n"},
         {"claim_id": "4", "verbatim_span": "x", "is_claim": "y", "vague": "n", "verdict": "Unverifiable"}]
    b = [{"claim_id": "1", "verbatim_span": "x", "is_claim": "y", "vague": "n", "verdict": "Supported"},
         {"claim_id": "2", "verbatim_span": "x", "is_claim": "y", "vague": "y", "verdict": "Vague"},
         {"claim_id": "3", "verbatim_span": "x", "is_claim": "y", "vague": "n", "verdict": "Contradicted"},
         {"claim_id": "4", "verbatim_span": "x", "is_claim": "y", "vague": "n", "verdict": "Contradicted"}]
    _sheet(tmp_path / "pilot_v1_AA.csv", a)
    _sheet(tmp_path / "pilot_v1_BB.csv", b)
    monkeypatch.setattr("sys.argv", ["x", "agree", str(tmp_path / "pilot_v1_AA.csv"), str(tmp_path / "pilot_v1_BB.csv")])
    assert ann.main() == 0
    m = json.loads(next((tmp_path / "results" / "annotation_agreement").glob("*.json")).read_text())["metrics"]
    assert m["is_claim"]["n"] == 4 and m["verdict"]["n"] == 3        # item 3 excluded: A said not a claim
    assert m["verdict"]["agreement"] == pytest.approx(2 / 3)
    dis = list(csv.DictReader(open(tmp_path / "pilot_v1_disagreements.csv")))
    assert {(d["claim_id"], d["label"]) for d in dis} == {("3", "is_claim"), ("4", "verdict")}


def test_macro_f1_and_contradicted_precision():
    pairs = ann.np.array([["Supported", "Supported"], ["Contradicted", "Contradicted"],
                          ["Unverifiable", "Contradicted"], ["Vague", "Vague"]])
    per = ann._f1(list(pairs[:, 0]), list(pairs[:, 1]), "Contradicted")
    assert per["precision"] == 0.5 and per["recall"] == 1.0
    assert 0 < ann.macro_f1(pairs, ann.VERDICTS) < 1
