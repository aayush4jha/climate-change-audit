"""Supporting and refuting queries built from a structured claim (plan Phase 6, task 3).

Every claim is searched in both directions — evidence that would back it AND
evidence that would contradict it — so the verifier is not shown only what
the company chose to say (hallucination control 7, counter-evidence retrieval).

Two variants per direction:
  report  queries for the company's own report index, already filtered by
          company and year, so the company name is left out;
  news    queries for the news index / news collection, which need the name.
"""
from __future__ import annotations

from typing import Dict, List


def _scope_text(claim) -> str:
    return ("Scope " + " and ".join(claim.scope)) if claim.scope else "Scope 1 and Scope 2"


def _fy(year) -> str:
    return f"FY{year}-{(year + 1) % 100:02d}" if year else ""


def build_queries(claim, company_name: str = "") -> Dict[str, Dict[str, List[str]]]:
    """{"supporting": {"report": [...], "news": [...]}, "refuting": {...}}."""
    scope = _scope_text(claim)
    span = " ".join(claim.verbatim_span.split())[:300]
    t = claim.claim_type
    sup: List[str] = [span]
    ref: List[str] = []

    if t in ("pct_reduction", "intensity"):
        what = "emission intensity" if t == "intensity" or "intensity" in (claim.metric or "").lower() else "emissions"
        sup += [f"{scope} {what} {_fy(claim.baseline_year)} baseline".strip(),
                f"{scope} {what} reported for {claim.fiscal_year}",
                f"progress towards {claim.value or ''}% {what} reduction target {claim.target_year or ''}".strip()]
        ref += [f"{scope} {what} increased compared to previous year",
                f"baseline restated or target revised {scope} {what}"]
    elif t == "net_zero":
        sup += [f"net zero {claim.target_year or ''} roadmap decarbonisation pathway".strip(),
                "science based target validated SBTi"]
        ref += ["net zero target relies on carbon offsets credits", "new coal capacity fossil fuel expansion"]
    elif t == "renewable_share":
        sup += [f"renewable energy share {claim.fiscal_year}", "total energy consumed from renewable sources"]
        ref += ["energy consumed from non-renewable sources increased", "coal and diesel consumption"]
    elif t == "offset_based":
        sup += ["carbon credits retired verified registry"]
        ref += ["offset quality concerns carbon credits invalid"]
    else:
        sup += [f"{claim.metric or 'climate'} initiatives results {claim.fiscal_year}"]
        ref += ["environmental non-compliance show cause notice"]

    generic_ref_news = ["greenwashing", "pollution penalty National Green Tribunal",
                        "environmental violation litigation", "emissions increase"]
    name = company_name.strip()
    return {
        "supporting": {"report": sup, "news": [f"{name} {q}" for q in sup[1:3] or sup[:1]] if name else []},
        "refuting": {"report": ref, "news": [f"{name} {q}" for q in generic_ref_news + ref[:1]] if name else []},
    }
