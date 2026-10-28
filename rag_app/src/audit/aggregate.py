"""Company-level risk score (pipeline stage 6) and its weight sensitivity.

    risk = w1 * mean(vagueness_score)
         + w2 * share(Contradicted)
         + w3 * share(Unverifiable)
         + w4 * min(1, cross_year_flags / 3)

Every term is in [0, 1] and the default weights sum to 1, so risk is in [0, 1].
The score ranks companies for HUMAN REVIEW; it is not a finding of
greenwashing, and everything built on it is labelled as risk flags.

Weights are a modelling choice, so sensitivity() reports how stable the
company ranking is when they change: Kendall's tau between the default ranking
and rankings under random Dirichlet-perturbed weights (plan Phase 9: reviewers
will ask). A tau close to 1 means the ranking does not hinge on the weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

DEFAULT_WEIGHTS = {"vagueness": 0.3, "contradicted": 0.35, "unverifiable": 0.15, "cross_year": 0.2}


@dataclass
class CompanyRisk:
    company_id: str
    n_claims: int
    mean_vagueness: float
    share_contradicted: float
    share_unverifiable: float
    cross_year_flags: int
    risk: float
    components: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def components(claims: Sequence, verdicts: Dict[str, dict], cross_year_flags: int) -> Dict[str, float]:
    """The four [0, 1] terms for one company. `verdicts` maps claim_id -> verdict record."""
    scored = [c.vagueness_score for c in claims if c.vagueness_score is not None]
    finals = [verdicts[c.claim_id]["final_verdict"] for c in claims if c.claim_id in verdicts]
    n = len(finals) or 1
    return {
        "vagueness": sum(scored) / len(scored) if scored else 0.0,
        "contradicted": sum(v == "Contradicted" for v in finals) / n,
        "unverifiable": sum(v == "Unverifiable" for v in finals) / n,
        "cross_year": min(1.0, cross_year_flags / 3),
    }


def risk_score(comp: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    w = weights or DEFAULT_WEIGHTS
    return sum(w[k] * comp[k] for k in w)


def company_risk(company_id: str, claims: Sequence, verdicts: Dict[str, dict], cross_year_flags: int = 0,
                 weights: Optional[Dict[str, float]] = None) -> CompanyRisk:
    comp = components(claims, verdicts, cross_year_flags)
    return CompanyRisk(company_id=company_id, n_claims=len(claims), mean_vagueness=comp["vagueness"],
                       share_contradicted=comp["contradicted"], share_unverifiable=comp["unverifiable"],
                       cross_year_flags=cross_year_flags, risk=risk_score(comp, weights), components=comp)


def kendall_tau(a: Sequence[str], b: Sequence[str]) -> float:
    """Kendall's tau-a between two rankings of the same items (lists, best first)."""
    pos = {x: i for i, x in enumerate(b)}
    items = list(a)
    n = len(items)
    if n < 2:
        return 1.0
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = pos[items[i]] - pos[items[j]]
            if s < 0:
                concordant += 1
            elif s > 0:
                discordant += 1
    return (concordant - discordant) / (n * (n - 1) / 2)


def sensitivity(company_components: Dict[str, Dict[str, float]], n_draws: int = 1000, concentration: float = 10.0,
                seed: int = 13) -> Dict[str, float]:
    """Ranking stability under Dirichlet weight draws centred on DEFAULT_WEIGHTS."""
    import numpy as np

    keys = list(DEFAULT_WEIGHTS)
    base = sorted(company_components, key=lambda c: -risk_score(company_components[c]))
    rng = np.random.default_rng(seed)
    alpha = np.array([DEFAULT_WEIGHTS[k] for k in keys]) * concentration
    taus = []
    for _ in range(n_draws):
        w = dict(zip(keys, rng.dirichlet(alpha)))
        ranked = sorted(company_components, key=lambda c: -risk_score(company_components[c], w))
        taus.append(kendall_tau(base, ranked))
    t = np.asarray(taus)
    return {"tau_mean": float(t.mean()), "tau_p05": float(np.quantile(t, 0.05)), "tau_min": float(t.min()),
            "n_companies": len(base), "n_draws": n_draws, "concentration": concentration}
