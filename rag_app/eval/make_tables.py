"""Regenerate every paper table from the latest results files (plan Phase 10).

    python -m eval.make_tables            # -> results/RESULTS.md

Each table cites the results file it came from (and that file records the
git commit, models, data versions and seed), so every number in the paper can
be traced back and re-run. Experiments that have not been run yet are listed
as missing rather than silently skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

from eval.common import RESULTS, ROOT


def latest(experiment: str) -> Optional[Path]:
    files = sorted((RESULTS / experiment).glob("*.json"))
    return files[-1] if files else None


def ci(m: dict, digits: int = 3) -> str:
    v, (lo, hi) = m["value"], m["ci95"]
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def provenance(path: Path, r: dict) -> str:
    dirty = " (dirty tree)" if r.get("git_dirty") else ""
    return f"_Source: `{path.relative_to(ROOT)}` · commit `{(r.get('git_commit') or '')[:8]}`{dirty} · n={r.get('n')}_"


def components() -> List[str]:
    out = ["## Component benchmarks", "", "| Stage | Dataset | Metric | Value [95% CI] |", "|---|---|---|---|"]
    srcs = []
    p = latest("claims_envclaims")
    if p:
        # prefer the dev-tuned run (config.tuned_on set) over fixed-threshold runs
        runs = [(f, json.loads(f.read_text())) for f in sorted((RESULTS / "claims_envclaims").glob("*.json"))]
        tuned = [x for x in runs if x[1]["config"].get("tuned_on")] or runs
        p, r = tuned[-1]
        out.append(f"| Claim detection | environmental_claims (test) | F1 (threshold {r['metrics']['threshold']:.4g}, tuned on validation) | {ci(r['metrics']['f1'])} |")
        out.append(f"| | | Precision / Recall | {r['metrics']['precision']['value']:.3f} / {r['metrics']['recall']['value']:.3f} |")
        srcs.append(provenance(p, r))
    p = latest("claims_netzero")
    if p:
        r = json.loads(p.read_text())
        out.append(f"| Claim type | netzero_reduction (seeded sample) | macro-F1, 3 classes | {ci(r['metrics']['macro_f1_3class'])} |")
        out.append(f"| | | macro-F1, net-zero vs reduction | {ci(r['metrics']['macro_f1_nz_vs_red'])} |")
        srcs.append(provenance(p, r))
    p = latest("vagueness_specificity")
    if p:
        r = json.loads(p.read_text())
        m = r["metrics"]
        out.append(f"| Vagueness: specificity | climate_specificity (test) | F1 (specific) | {ci(m['specific']['f1'])} |")
        out.append(f"| | | macro-F1 / ECE | {m['macro_f1']:.3f} / {m['ece']:.3f} |")
        srcs.append(provenance(p, r))
    p = latest("claims_handcheck")
    if p:
        r = json.loads(p.read_text())
        m = r["metrics"]
        silver = " — **silver labels**" if "silver" in (r["config"].get("sheet") or "") else ""
        out.append(f"| Claim extraction | BRSR claims (n={m['claim_precision']['n']}){silver} | claim precision | {ci(m['claim_precision'])} |")
        fields = " · ".join(f"{f} {v['exact']['value']:.2f}" for f, v in m["per_field"].items() if "exact" in v)
        out.append(f"| | | field exact-match | {fields} |")
        srcs.append(provenance(p, r))
    p = latest("vagueness_fit")
    if p:
        r = json.loads(p.read_text())
        m = r["metrics"]
        silver = " — **silver labels (model-annotated, not human)**" if "silver" in r["config"]["sheet"] else ""
        out.append(f"| Vagueness: trained LR | BRSR claims, test companies (n={m['test']['n']}){silver} | F1 (vague) / ECE | "
                   f"{ci(m['test']['f1'])} / {m['test']['ece']:.3f} |")
        for k, b in m.get("baselines", {}).items():
            out.append(f"| | | baseline {k}: F1 (vague) | {ci(b['f1'])} |")
        srcs.append(provenance(p, r))
    return out + [""] + srcs + [""]


def retrieval() -> List[str]:
    p = latest("retrieval_climretrieve")
    if not p:
        return ["## RQ1 — Retrieval (ClimRetrieve)", "", "_Not run yet: `python -m eval.retrieval_climretrieve`._", ""]
    r = json.loads(p.read_text())
    m = r["metrics"]
    out = ["## RQ1 — Retrieval (ClimRetrieve, test reports)", "",
           "| Configuration | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | p (hybrid+rerank better, nDCG) |",
           "|---|---|---|---|---|---|"]
    for mode, x in m.items():
        p_val = x.get("p_ref_better_ndcg@10")
        out.append(f"| {mode} | {ci(x['recall@5'])} | {ci(x['recall@10'])} | {ci(x['ndcg@10'])} | {ci(x['mrr@10'])} | "
                   f"{'' if p_val is None else f'{p_val:.3f}'} |")
    out += ["", f"Tuned on dev reports only: `{json.dumps(r['config']['params'])}`.", "", provenance(p, r), ""]
    return out


def verdicts() -> List[str]:
    p = latest("verdicts_emerald")
    if not p:
        return ["## RQ2 / RQ4 — Verdicts (EmeraldData)", "", "_Not run yet: `python -m eval.verdicts_emerald run`._", ""]
    r = json.loads(p.read_text())
    m = r["metrics"]
    out = ["## RQ2 / RQ4 — Verdicts (EmeraldData sample)", "",
           "| Evidence setting | macro-F1 [95% CI] | accuracy | Unverifiable rate | macro-F1 (strict mapping) | McNemar p vs zero-shot |",
           "|---|---|---|---|---|---|"]
    for s in r["config"]["settings"]:
        x, strict = m[s], m.get(s + ":strict", {})
        mc = x.get("mcnemar_vs_zero_shot", {}).get("p")
        out.append(f"| {s} | {ci(x['macro_f1'])} | {x['accuracy']:.3f} | {x.get('unverifiable_rate', 0):.2f} | "
                   f"{strict.get('macro_f1', {}).get('value', float('nan')):.3f} | {'' if mc is None else f'{mc:.3f}'} |")
    out += ["", f"Label mapping: {r['config']['label_mapping']}. {r['config']['note']}.", "", provenance(p, r), ""]
    return out


def rq3() -> List[str]:
    p = latest("rq3_numeric")
    if not p:
        return ["## RQ3 — Python numeric checker vs LLM arithmetic", "", "_Not run yet: `python -m eval.rq3_numeric`._", ""]
    r = json.loads(p.read_text())
    out = ["## RQ3 — Python numeric checker vs LLM arithmetic", "",
           f"LLM: `{r['config'].get('llm')}`. The Python checker is exact by construction; rows show the LLM given the same numbers and formulas.", "",
           "| Task set | n | LLM status accuracy [95% CI] | invalid | change_to_date within 1% | required_annual within 1% | observed_annual within 1% | projected_change within 1% |",
           "|---|---|---|---|---|---|---|---|"]
    for k in ("all", "real", "synthetic"):
        m = r["metrics"].get(k)
        if not m or not m.get("n"):
            continue
        cells = [f"{m[q]['share_within_1pct']:.0%}" if q in m else "–"
                 for q in ("change_to_date", "required_annual", "observed_annual", "projected_change")]
        out.append(f"| {k} | {m['n']} | {ci(m['status_accuracy'])} | {m['invalid']} | " + " | ".join(cells) + " |")
    out += ["", provenance(p, r), ""]
    p_small = latest("rq3_numeric_small")
    if p_small:                     # cost vs quality: same tasks, small open model
        rs = json.loads(p_small.read_text())
        m = rs["metrics"]["all"]
        cells = [f"{m[q]['share_within_1pct']:.0%}" if q in m else "–"
                 for q in ("change_to_date", "required_annual", "observed_annual", "projected_change")]
        out += [f"Small-model ablation, `{rs['config'].get('llm')}` (same seeded tasks):", "",
                "| Task set | n | LLM status accuracy [95% CI] | invalid | change_to_date | required_annual | observed_annual | projected_change |",
                "|---|---|---|---|---|---|---|---|",
                f"| all | {m['n']} | {ci(m['status_accuracy'])} | {m['invalid']} | " + " | ".join(cells) + " |",
                "", provenance(p_small, rs), ""]
    return out


def rq4() -> List[str]:
    out = ["## RQ4 — Hallucination guards (ablation, same judge outputs)", ""]
    found = False
    for ds in ("emerald", "brsr"):
        p = latest(f"rq4_guards_{ds}")
        if not p:
            continue
        found = True
        r = json.loads(p.read_text())
        m = r["metrics"]
        out += [f"**{ds}** (n={r['n']})", "", "| Configuration | accuracy [95% CI] | coverage | accusations | accusation precision | demotions |",
                "|---|---|---|---|---|---|"]
        for name in r["config"]["configs"]:
            x = m[name]
            prec = "–" if x["accusation_precision"] is None else f"{x['accusation_precision']:.2f}"
            out.append(f"| {name} | {ci(x['accuracy'])} | {x['coverage']:.2f} | {x['n_accusations']} | {prec} | {x['demotions']} |")
        out += ["", provenance(p, r), ""]
    if not found:
        out += ["_Not run yet: `python -m eval.rq4_guards emerald`._", ""]
    return out


def sanity() -> List[str]:
    out = ["## Verifier sanity check (CLIMATE-FEVER) and annotation", ""]
    p = latest("climate_fever")
    if p:
        r = json.loads(p.read_text())
        out += ["| Guards | macro-F1 [95% CI] | Contradicted precision |", "|---|---|---|"]
        for k in ("guards_off", "guards_on"):
            x = r["metrics"][k]
            cp = x["per_class"]["Contradicted"]["precision"]
            out.append(f"| {k} | {ci(x['macro_f1'])} | {'–' if cp is None else f'{cp:.2f}'} |")
        out += ["", provenance(p, r), ""]
    else:
        out += ["_CLIMATE-FEVER not run yet: `python -m eval.climate_fever`._", ""]
    p = latest("annotation_agreement")
    if p:
        r = json.loads(p.read_text())
        m = r["metrics"]
        out += ["| Label | Cohen's κ | agreement | n |", "|---|---|---|---|"]
        for k in ("is_claim", "vague", "verdict"):
            kap = m[k]["kappa"]
            out.append(f"| {k} | {'–' if kap is None else f'{kap:.2f}'} | {(m[k]['agreement'] or 0):.0%} | {m[k]['n']} |")
        out += ["", provenance(p, r), ""]
    else:
        out += ["_Inter-annotator agreement: not available until the pilot is annotated._", ""]
    p = latest("verdicts_brsr")
    if p:
        r = json.loads(p.read_text())
        m = r["metrics"]
        out += [f"BRSR verdicts vs gold: macro-F1 {ci(m['verdict_macro_f1'])}, Contradicted precision "
                f"{m['contradicted_precision']}.", "", provenance(p, r), ""]
    p = latest("error_analysis")
    if p:
        r = json.loads(p.read_text())
        m = r["metrics"]
        out += ["**Error analysis** (pipeline ≠ gold, primary cause)", "", "| Cause | n | share |", "|---|---|---|"]
        out += [f"| {c} | {k} | {k / m['n']:.0%} |" for c, k in m["primary_cause"].items()]
        out += ["", provenance(p, r), ""]
    return out


def corpus() -> List[str]:
    sys.path.insert(0, str(ROOT))
    from src import companies, service
    docs = [m for m in service.list_documents() if m.status == "ready" and m.report_type == "brsr"]
    out = ["## BRSR corpus (current storage/)", "",
           "| Company (ISIN) | FY | BRSR chunks | Metric rows | Claims | Span validity | Vague (model) |",
           "|---|---|---|---|---|---|---|"]
    tot_claims = 0
    def name(m):
        c = companies.lookup(isin=m.company_id) if m.company_id else None
        return c.name if c else m.company_name
    for m in sorted(docs, key=lambda m: (name(m), m.fiscal_year)):
        stats_p = service.STORAGE / m.id / "claims_stats.json"
        s = json.loads(stats_p.read_text()) if stats_p.exists() else {}
        tot_claims += s.get("claims", 0)
        sv = s.get("extraction", {}).get("span_validity")
        out.append(f"| {name(m) or '?'} ({m.company_id or '?'}) | {m.fiscal_year} | {m.brsr_chunks} | {m.metric_rows} | "
                   f"{s.get('claims', '–')} | {'–' if sv is None else f'{sv:.2f}'} | "
                   f"{s.get('vague', '–')} ({s.get('vagueness_model', '–')}) |")
    out += ["", f"{len(docs)} BRSR reports, {tot_claims} claims.", ""]
    return out


def main() -> int:
    parts = ["# Results", "", "_Generated by `python -m eval.make_tables`; do not edit by hand._", ""]
    for section in (components, retrieval, verdicts, rq3, rq4, sanity, corpus):
        try:
            parts += section()
        except Exception as exc:
            parts += [f"_{section.__name__}: failed — {type(exc).__name__}: {exc}_", ""]
    out = RESULTS / "RESULTS.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
