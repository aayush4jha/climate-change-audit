"""Per-company audit report (pipeline stage 6): claims -> evidence -> verdict.

    write_company_report(company, risk, claims, verdicts, bundles, out_dir)
      -> <out_dir>/<isin>.json and <isin>.md

Wording rule (plan Phase 9): outputs are RISK FLAGS FOR HUMAN REVIEW. The
report never says a company "is greenwashing"; a Contradicted verdict is
phrased as "evidence conflicts with the claim", with the evidence shown.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

DISCLAIMER = ("This is an automated screening output: risk flags for human review, not a finding of "
              "greenwashing. Every flag cites the evidence it is based on; verify it before drawing conclusions.")

VERDICT_TEXT = {
    "Supported": "evidence supports the claim",
    "Contradicted": "evidence conflicts with the claim — review",
    "Unverifiable": "no evidence found either way",
    "Vague": "too unspecific to verify",
}


def write_company_report(company, risk, claims: Sequence, verdicts: Dict[str, dict], bundles: Dict[str, dict],
                         out_dir: Path, cross_year: Sequence[dict] = ()) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for c in sorted(claims, key=lambda c: (c.fiscal_year, c.page)):
        v = verdicts.get(c.claim_id, {})
        b = bundles.get(c.claim_id, {})
        cited = set(v.get("evidence_ids") or [])
        evidence = [e for src in (b.get("evidence") or {}).values() for e in src if e["evidence_id"] in cited]
        items.append({"claim": c.model_dump(include={"claim_id", "doc_id", "fiscal_year", "page", "verbatim_span", "claim_type",
                                                     "scope", "baseline_year", "target_year", "value", "unit",
                                                     "vagueness_score", "vague", "vagueness_model"}),
                      "verdict": v.get("final_verdict"), "judge_verdict": v.get("judge_verdict"),
                      "confidence": v.get("confidence"), "rationale": v.get("rationale", []),
                      "quotes": v.get("quotes", []), "cited_evidence": evidence,
                      "numeric_check": v.get("numeric_check"), "guard_log": v.get("guard_log", [])})
    record = {"disclaimer": DISCLAIMER, "company": {"name": company.name, "isin": company.isin,
                                                    "nse_symbol": company.nse_symbol, "sector": company.sector},
              "risk": risk.to_dict(), "cross_year_flags": list(cross_year), "claims": items}
    jpath = out_dir / f"{company.isin}.json"
    jpath.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    md: List[str] = [f"# {company.name} ({company.nse_symbol}) — climate claim screening", "", f"> {DISCLAIMER}", "",
                     f"**Risk score {risk.risk:.2f}** (0–1; ranks companies for review) · {risk.n_claims} claims · "
                     f"mean vagueness {risk.mean_vagueness:.2f} · evidence conflicts on "
                     f"{risk.share_contradicted:.0%} · unverifiable {risk.share_unverifiable:.0%} · "
                     f"cross-year changes {risk.cross_year_flags}", ""]
    for f in cross_year:
        md.append(f"- ⚑ {f['flag'].replace('_', ' ')}: {f.get('before')} → {f.get('after')} "
                  f"(FY{f.get('from_fy', f.get('reported_in', ['?'])[0])} → FY{f.get('to_fy', '')})")
    if cross_year:
        md.append("")
    for it in items:
        c = it["claim"]
        md += [f"## FY{c['fiscal_year']} p.{c['page']} — {VERDICT_TEXT.get(it['verdict'], it['verdict'] or 'not verified')}",
               "", f"> {c['verbatim_span']}", "",
               f"Type `{c['claim_type']}` · scope {c['scope'] or '–'} · baseline {c['baseline_year'] or '–'} · "
               f"target {c['target_year'] or '–'} · value {c['value'] if c['value'] is not None else '–'}{c['unit'] or ''} · "
               f"vagueness {c['vagueness_score'] if c['vagueness_score'] is not None else '–'}"
               + (" (uncalibrated)" if c.get("vagueness_model") == "heuristic-uncalibrated" else ""), ""]
        if it["numeric_check"]:
            n = it["numeric_check"]
            md.append(f"Numeric check: **{n['status']}** — {n['reason']}")
            md.append("")
        for s in it["rationale"]:
            md.append(f"- {s}")
        for e in it["cited_evidence"]:
            md.append(f"  - `{e['evidence_id']}` ({e['source_type']}, {e.get('date') or 'n.d.'}): "
                      f"{' '.join(e['text'].split())[:240]} — {e['url_or_citation']}")
        md.append("")
    mpath = out_dir / f"{company.isin}.md"
    mpath.write_text("\n".join(md), encoding="utf-8")
    return {"json": jpath, "md": mpath}
