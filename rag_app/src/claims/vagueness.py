"""Stage 3: a 0-1 vagueness score per claim and the *Vague* flag.

Features (all computed from the claim and its verbatim span):

  specificity_p     ClimateBERT climate-specificity, P(specific)
  commitment_p      ClimateBERT climate-commitment, P(commitment/action) —
                    a commitment without numbers is the typical vague pledge
  hedge_hits        hedging-lexicon matches ("aim to", "strive", "where feasible" …)
  missing_scope / missing_baseline / missing_target / missing_value
                    schema fields the claim leaves empty
  missing_frac      share of those four that are empty
  is_quantified, is_conditional
  concrete_action   the span reports an action taken (installed, replaced, switched, piloted …)
  named_lever       the span names a specific technology or lever (rooftop solar, VFD, LNG, AFR …)
                    — guideline v0.2 §7: a concrete action with no number is not vague, which the
                    missing-field features alone cannot see

How the score is produced:
  The plan requires a logistic regression trained on a labelled dev set, so the
  weights are fitted, not chosen, and the score is a calibrated probability.
  eval/vagueness_eval.py fit writes that model to data/models/vagueness_lr.json;
  score_claims() uses it whenever it exists.

  Until then a transparent fallback runs: the mean of (1 - specificity_p),
  min(hedge_hits, 2) / 2 and missing_frac, with threshold 0.5. Every claim
  scored this way is stamped vagueness_model="heuristic-uncalibrated" so it
  can never be mistaken for, or reported as, the calibrated score.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

SPECIFICITY_MODEL = os.getenv("SPECIFICITY_MODEL", "climatebert/distilroberta-base-climate-specificity")
COMMITMENT_MODEL = os.getenv("COMMITMENT_MODEL", "climatebert/distilroberta-base-climate-commitment")
MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "vagueness_lr.json"
FALLBACK_ID = "heuristic-uncalibrated"

HEDGES = [
    r"aim(?:s|ing)? to", r"aspir(?:e|es|ing|ation)", r"strive(?:s)?", r"striving", r"endeavou?r",
    r"where (?:feasible|possible|practicable)", r"as far as (?:possible|practicable)",
    r"committed to (?:exploring|evaluating|assessing|studying)", r"subject to", r"explor(?:e|es|ing)",
    r"intend(?:s)? to", r"plan(?:s)? to", r"seek(?:s)? to", r"hope(?:s)? to", r"envisage(?:s)?",
    r"to the extent possible", r"in the (?:near|long) term", r"wherever possible", r"may\b", r"could\b",
    r"potential(?:ly)?", r"journey", r"green(?:er)? future", r"sustainable future", r"eco-friendly",
]
_HEDGE_RE = re.compile(r"\b(?:" + "|".join(HEDGES) + r")", re.IGNORECASE)

_ACTION_RE = re.compile(
    r"\b(?:install(?:ed|ing|ation)|commission(?:ed|ing)|replac(?:ed|ing|ement)|retrofit(?:ted|ting)?|"
    r"convert(?:ed|ing)|switch(?:ed|ing)|deploy(?:ed|ing)|procur(?:ed|ing|ement)|set up|upgrad(?:ed|ing)|"
    r"introduc(?:ed|ing)|pilot(?:ed)?|trials?|implement(?:ed|ing)|adopt(?:ed|ing)|signed|completed|carried out|"
    r"substitut(?:ed|ing|ion)|shift(?:ed|ing)|increas(?:ed|ing)|reduc(?:ed|ing))\b", re.IGNORECASE)
_LEVER_RE = re.compile(
    r"\b(?:solar|wind|rooftop|led|v?vfd|heat pumps?|waste heat|whr|biomass|afr|alternat(?:e|ive) fuels?|lng|cng|"
    r"png|evs?|electric vehicles?|hydrogen|ppa|re100|iso ?\d{4,5}|lca|pinch|clinker|fly ash|slag|inverters?|"
    r"boilers?|kilns?|compressors?|chillers?|motors?|hvac|dg sets?|diesel|coal|renewable|green power|"
    r"energy[- ]efficient|r22|refrigerant|mangroves?|saplings?|trees?|sbti|science based)\b", re.IGNORECASE)

FEATURES = ["specificity_p", "commitment_p", "hedge_hits", "missing_scope", "missing_baseline",
            "missing_target", "missing_value", "missing_frac", "is_quantified", "is_conditional",
            "concrete_action", "named_lever"]

_pipes: Dict[str, object] = {}


def hedge_hits(text: str) -> int:
    return len(_HEDGE_RE.findall(text or ""))


def _positive_scorer(model_id: str, positive: Sequence[str]) -> Callable[[List[str]], List[float]]:
    """P(positive label) from a ClimateBERT text classifier, loaded once."""
    def score(texts: List[str]) -> List[float]:
        if model_id not in _pipes:
            from transformers import pipeline
            revision = os.getenv("SPECIFICITY_MODEL_REVISION" if model_id == SPECIFICITY_MODEL else "COMMITMENT_MODEL_REVISION")
            _pipes[model_id] = pipeline("text-classification", model=model_id, revision=revision or None, top_k=None,
                                        truncation=True, device=os.getenv("CLASSIFIER_DEVICE", "cpu"))
        out = []
        for labels in _pipes[model_id](texts, batch_size=32):
            out.append(next((l["score"] for l in labels if l["label"].lower() in positive), 0.0))
        return out
    return score


def default_scorers() -> Dict[str, Callable[[List[str]], List[float]]]:
    return {"specificity_p": _positive_scorer(SPECIFICITY_MODEL, ("spec", "specific", "label_1")),
            "commitment_p": _positive_scorer(COMMITMENT_MODEL, ("yes", "label_1"))}


def text_features(span: str) -> Dict[str, float]:
    return {"concrete_action": float(bool(_ACTION_RE.search(span or ""))),
            "named_lever": float(bool(_LEVER_RE.search(span or "")))}


def features(claim, specificity_p: float, commitment_p: float) -> Dict[str, float]:
    missing = {
        "missing_scope": float(not claim.scope),
        "missing_baseline": float(claim.baseline_year is None),
        "missing_target": float(claim.target_year is None),
        "missing_value": float(claim.value is None),
    }
    return {
        "specificity_p": float(specificity_p),
        "commitment_p": float(commitment_p),
        "hedge_hits": float(hedge_hits(claim.verbatim_span)),
        **missing,
        "missing_frac": sum(missing.values()) / len(missing),
        "is_quantified": float(claim.is_quantified),
        "is_conditional": float(claim.is_conditional),
        **text_features(claim.verbatim_span),
    }


class VaguenessModel:
    """Logistic regression over FEATURES (trained), or the flagged fallback."""

    def __init__(self, coef: Optional[Dict[str, float]] = None, intercept: float = 0.0,
                 threshold: float = 0.5, model_id: str = FALLBACK_ID, provenance: Optional[dict] = None):
        self.coef = coef
        self.intercept = intercept
        self.threshold = threshold
        self.model_id = model_id
        self.provenance = provenance or {}

    @property
    def calibrated(self) -> bool:
        return self.coef is not None

    def score(self, f: Dict[str, float]) -> float:
        if self.coef is None:
            return ((1 - f["specificity_p"]) + min(f["hedge_hits"], 2) / 2 + f["missing_frac"]) / 3
        z = self.intercept + sum(self.coef[k] * f[k] for k in self.coef)
        return 1 / (1 + math.exp(-z))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model_id": self.model_id, "coef": self.coef, "intercept": self.intercept,
                                    "threshold": self.threshold, "features": FEATURES,
                                    "provenance": self.provenance}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "VaguenessModel":
        """The trained model if one has been saved, else the fallback."""
        if not path.exists():
            return cls()
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(coef=d["coef"], intercept=d["intercept"], threshold=d["threshold"],
                   model_id=d["model_id"], provenance=d.get("provenance"))


def compute_features(claims: List, scorers: Optional[Dict[str, Callable]] = None) -> List[Dict[str, float]]:
    scorers = scorers or default_scorers()
    spans = [c.verbatim_span for c in claims]
    if not spans:
        return []
    spec = scorers["specificity_p"](spans)
    commit = scorers["commitment_p"](spans)
    return [features(c, s, m) for c, s, m in zip(claims, spec, commit)]


def score_claims(claims: List, model: Optional[VaguenessModel] = None,
                 scorers: Optional[Dict[str, Callable]] = None) -> List:
    """Set vagueness_score, vague, vagueness_features and vagueness_model on each claim."""
    model = model or VaguenessModel.load()
    for claim, f in zip(claims, compute_features(claims, scorers)):
        claim.vagueness_features = {k: round(v, 4) for k, v in f.items()}
        claim.vagueness_score = round(model.score(f), 4)
        claim.vague = claim.vagueness_score >= model.threshold
        claim.vagueness_model = model.model_id
    return claims
