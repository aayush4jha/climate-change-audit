"""Build the paper's result figures from the experiment outputs (no value is typed by hand).

    cd rag_app && .venv/bin/python ../paper/figures/make_figures.py

Reads rag_app/results/<experiment>/*.json (the run each figure names) and, for the corpus verdict
distribution, the per-report verdict files in rag_app/storage/. Writes <name>.pdf (vector, fonts
embedded), <name>.svg and <name>.png (300 dpi) next to this script.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1] / "rag_app"
RESULTS = APP / "results"

# validated categorical slots 1-3 (light mode, all-pairs CVD-safe), greys for baselines
BLUE, ORANGE, AQUA = "#2A78D6", "#EB6834", "#1BAF7A"
GREY, LIGHT = "#9AA5A8", "#C9D0D2"
INK, MUTED = "#1F2A30", "#5C676D"
SEQ = ["#C6DBF2", "#8DB5E6", "#4F8FDB", "#1F5FAF"]          # one hue, light to dark

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#E3E7E8", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
COL, FULL = 3.45, 7.16          # IEEE column and text widths, inches
ERR = dict(ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6)


def latest(experiment: str, pick=None) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted((RESULTS / experiment).glob("*.json"))]
    if pick:
        runs = [r for r in runs if pick(r)]
    if not runs:
        raise SystemExit(f"no run of {experiment} matches")
    return runs[-1]


def v(m):
    return m["value"] if isinstance(m, dict) else m


def err(m):
    """Asymmetric error-bar half-lengths from a {value, ci95} cell."""
    lo, hi = m["ci95"]
    return [[m["value"] - lo], [hi - m["value"]]]


def save(fig, name: str) -> None:
    for ext in ("pdf", "svg"):
        fig.savefig(HERE / f"{name}.{ext}")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


def label_bars(ax, bars, fmt="{:.2f}", pad=0.012, size=6.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + pad, fmt.format(h), ha="center", va="bottom",
                fontsize=size, color=INK)


# ------------------------------------------------------------------ RQ1 retrieval
def fig_rq1():
    m = latest("retrieval_climretrieve")["metrics"]
    cfgs = [("bm25", "BM25"), ("dense", "Dense (bge-m3)"), ("hybrid", "Hybrid (RRF)"), ("hybrid+rerank", "Hybrid + rerank")]
    metrics = [("recall@5", "Recall@5"), ("recall@10", "Recall@10"), ("ndcg@10", "nDCG@10"), ("mrr@10", "MRR@10")]
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    x, w = np.arange(len(metrics)), 0.2
    for i, ((key, name), color) in enumerate(zip(cfgs, SEQ)):
        vals = [v(m[key][mk]) for mk, _ in metrics]
        lo = [v(m[key][mk]) - m[key][mk]["ci95"][0] for mk, _ in metrics]
        hi = [m[key][mk]["ci95"][1] - v(m[key][mk]) for mk, _ in metrics]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=color, label=name, yerr=[lo, hi], error_kw=ERR,
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylabel("Score (95% CI)")
    ax.set_ylim(0, 0.6)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=0.9, columnspacing=0.8,
              handletextpad=0.4, fontsize=6.5)
    save(fig, "fig_rq1_retrieval")


# ------------------------------------------------------------------ RQ2 external evidence
def fig_rq2():
    m = latest("verdicts_emerald")["metrics"]
    rows = [("zero_shot", "Zero-\nshot"), ("registry", "Registry\nctrl. on"), ("registry:noguards", "Registry\nctrl. off")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(rows))
    f1 = [v(m[k]["macro_f1"]) for k, _ in rows]
    e = np.hstack([err(m[k]["macro_f1"]) for k, _ in rows])
    bars = a.bar(x, f1, 0.6, color=[GREY, BLUE, BLUE], yerr=e, error_kw=ERR)
    a.set_xticks(x, [n for _, n in rows], fontsize=6.5)
    a.set_ylim(0, 1)
    a.set_title("Macro-F1 (95% CI)", loc="left")
    for bar, val in zip(bars, f1):
        a.text(bar.get_x() + bar.get_width() / 2, 0.04, f"{val:.3f}", ha="center", fontsize=6.5, color="white")
    ur = [m[k]["unverifiable_rate"] for k, _ in rows]
    bars = b.bar(x, ur, 0.6, color=[GREY, BLUE, BLUE])
    b.set_xticks(x, [n for _, n in rows], fontsize=6.5)
    b.set_ylim(0, 1)
    b.set_title("Share judged Unverifiable", loc="left")
    label_bars(b, bars, "{:.2f}")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_rq2_emerald")


# ------------------------------------------------------------------ RQ3 arithmetic
def fig_rq3():
    big = latest("rq3_numeric")["metrics"]["all"]
    small = latest("rq3_numeric_small")["metrics"]["all"]
    qs = [("change_to_date", "Change\nto date"), ("required_annual", "Required\nannual rate"),
          ("observed_annual", "Observed\nannual rate"), ("projected_change", "Projected\nchange")]
    groups = ["On-track\nstatus"] + [n for _, n in qs]
    series = [("Python checker", [1.0] * 5, AQUA),
              ("Nemotron Super 120B", [v(big["status_accuracy"])] + [big[k]["share_within_1pct"] for k, _ in qs], BLUE),
              ("Nemotron Bolt (small)", [v(small["status_accuracy"])] + [small[k]["share_within_1pct"] for k, _ in qs], ORANGE)]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    x, w = np.arange(len(groups)), 0.26
    for i, (name, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=color, label=name, edgecolor="white", linewidth=0.3)
        if i == 2:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{100 * h:.3g}%", ha="center",
                        va="bottom", fontsize=6, color=INK)
    ax.set_xticks(x, groups, fontsize=6.8)
    ax.set_ylabel("Accuracy / share within 1%")
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1, columnspacing=0.9)
    save(fig, "fig_rq3_arithmetic")


# ------------------------------------------------------------------ RQ4 controls
def fig_rq4():
    cf = latest("climate_fever")["metrics"]
    br = latest("rq4_guards_brsr", pick=lambda r: "all+restate" in r["metrics"])["metrics"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.15), gridspec_kw={"width_ratios": [0.85, 1.4]})

    # (a) CLIMATE-FEVER: precision of Contradicted, with the number of contradictions
    names = [("guards_off", "Checks off"), ("guards_on", "Checks on")]
    prec = [cf[k]["per_class"]["Contradicted"]["precision"] for k, _ in names]
    n = [cf[k]["verdicts"]["Contradicted"] for k, _ in names]
    f1 = [v(cf[k]["macro_f1"]) for k, _ in names]
    bars = a.bar([0, 1], prec, 0.55, color=[GREY, BLUE])
    for bar, p, k, f in zip(bars, prec, n, f1):
        a.text(bar.get_x() + bar.get_width() / 2, p + 0.02, f"{p:.2f}", ha="center", fontsize=7.5, fontweight="bold")
        a.text(bar.get_x() + bar.get_width() / 2, 0.05, f"{k} accusations\nmacro-F1 {f:.3f}", ha="center",
               fontsize=6.3, color="white")
    a.set_xticks([0, 1], [nm for _, nm in names])
    a.set_ylim(0, 1)
    a.set_ylabel("Precision of Contradicted")
    a.set_title("(a) CLIMATE-FEVER, 120 claims", loc="left")

    # (b) BRSR ablation: accuracy with CI per configuration; coverage and accusations alongside
    cfgs = [("none", "No checks"), ("all-nli", "ID + quote"), ("all", "+ entailment (NLI)"),
            ("all+consistency3", "+ repeat runs"), ("all+restate", "+ independent evidence"),
            ("all+arith+restate", "+ arithmetic (all six)")]
    y = np.arange(len(cfgs))[::-1]
    for yi, (key, name) in zip(y, cfgs):
        r = br[key]
        acc, k = v(r["accuracy"]), r["n_accusations"]
        right = round((r["accusation_precision"] or 0) * k)
        color = GREY if key == "none" else BLUE
        b.errorbar(acc, yi, xerr=err(r["accuracy"]), fmt="o", ms=4, color=color, mec="white", mew=0.5,
                   ecolor=color, elinewidth=0.7, capsize=1.6)
        b.text(0.915, yi, f"{100 * r['coverage']:.1f}%", va="center", ha="right", fontsize=6.6)
        b.text(0.985, yi, f"{k}" + (f" ({right} correct)" if k else ""), va="center", ha="right", fontsize=6.6)
    b.text(0.915, len(cfgs) - 0.35, "coverage", ha="right", fontsize=6.4, color=MUTED, style="italic")
    b.text(0.985, len(cfgs) - 0.35, "accusations", ha="right", fontsize=6.4, color=MUTED, style="italic")
    b.set_yticks(y, [n for _, n in cfgs])
    b.set_xlim(0.55, 0.99)
    b.set_ylim(-0.6, len(cfgs) - 0.1)
    b.set_xticks([0.6, 0.65, 0.7, 0.75, 0.8, 0.85])
    b.set_xlabel("Accuracy (95% CI)")
    b.grid(axis="y", visible=False)
    b.grid(axis="x", color="#E3E7E8", linewidth=0.6)
    b.set_title("(b) BRSR reference set, 146 claims", loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_rq4_controls")


# ------------------------------------------------------------------ BRSR end to end
def corpus_verdicts(run: str) -> Counter:
    c = Counter()
    for p in (APP / "storage").glob(f"*/verdicts_{run}.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                c[json.loads(line)["final_verdict"]] += 1
    return c


def fig_brsr():
    run = latest("audit_risk")["config"]["verdict_run"]
    c = corpus_verdicts(run)
    ea = latest("error_analysis")["metrics"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.95), gridspec_kw={"width_ratios": [1, 1.25]})

    order = [("Unverifiable", GREY), ("Vague", "#C9A227"), ("Supported", AQUA), ("Contradicted", ORANGE)]
    total = sum(c.values())
    y = np.arange(len(order))[::-1]
    bars = a.barh(y, [c[k] for k, _ in order], 0.6, color=[col for _, col in order])
    for bar, (k, _) in zip(bars, order):
        a.text(bar.get_width() + total * 0.01, bar.get_y() + bar.get_height() / 2,
               f"{c[k]} ({100 * c[k] / total:.1f}%)", va="center", fontsize=6.8)
    a.set_yticks(y, [k for k, _ in order])
    a.set_xlim(0, max(c.values()) * 1.3)
    a.set_xlabel("Claims")
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color="#E3E7E8", linewidth=0.6)
    a.set_title(f"(a) Final verdicts on all {total} claims", loc="left")

    names = {"vague_flag": "Vagueness flag overrode judge", "judge_over_trust": "Judge trusted a restatement",
             "nli_false_reject": "NLI rejected a correct derivation", "judge_reasoning": "Judge reasoning error",
             "other": "Judge produced no output", "correct_pipeline": "Pipeline right, label wrong"}
    causes = sorted(ea["primary_cause"].items(), key=lambda kv: kv[1])
    y = np.arange(len(causes))
    bars = b.barh(y, [n for _, n in causes], 0.6, color=[ORANGE if k == "vague_flag" else BLUE for k, _ in causes])
    for bar, (_, n) in zip(bars, causes):
        b.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, str(n), va="center", fontsize=6.8)
    b.set_yticks(y, [names.get(k, k) for k, _ in causes])
    b.set_xlim(0, max(n for _, n in causes) * 1.15)
    b.set_xlabel("Disagreements")
    b.grid(axis="y", visible=False)
    b.grid(axis="x", color="#E3E7E8", linewidth=0.6)
    b.set_title(f"(b) Primary cause of {ea['n']} disagreements (first version)", loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_brsr_verdicts_errors")


# ------------------------------------------------------------------ fixes: before / after
def fig_fixes():
    first = latest("verdicts_brsr", pick=lambda r: r["config"].get("guards") == "id+span+nli"
                   and not r["config"].get("vagueness_model"))
    final = latest("verdicts_brsr", pick=lambda r: r["config"].get("guards") == "id+span+nli+arith+restate"
                   and "f12" in (r["config"].get("vagueness_model") or ""))
    rows = [("Macro-F1", lambda m: v(m["verdict_macro_f1"]), lambda m: err(m["verdict_macro_f1"])),
            ("Accuracy", lambda m: m["verdict_accuracy"], None),
            ("Supported F1", lambda m: m["per_class"]["Supported"]["f1"], None),
            ("Vague F1", lambda m: m["vague_f1"]["f1"], None)]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    x, w = np.arange(len(rows)), 0.36
    for i, (run, name, color) in enumerate([(first, "First version", GREY), (final, "Final version", BLUE)]):
        m = run["metrics"]
        xs = x + (i - 0.5) * w
        vals = [f(m) for _, f, _ in rows]
        ax.bar(xs, vals, w * 0.92, color=color, label=name)
        for j, (_, _, ef) in enumerate(rows):
            top = vals[j]
            if ef:
                e = ef(m)
                ax.errorbar(xs[j], vals[j], yerr=e, fmt="none", **ERR)
                top = vals[j] + e[1][0]
            ax.text(xs[j], top + 0.015, f"{vals[j]:.3f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(x, [n for n, _, _ in rows])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (macro-F1 with 95% CI)")
    ax.legend(ncol=2, loc="upper left", handlelength=1)
    save(fig, "fig_brsr_fixes")


# ------------------------------------------------------------------ vagueness model vs baselines
def fig_vagueness():
    m = latest("vagueness_fit")["metrics"]
    rows = [("always_vague", "Always Vague"), ("specificity_only", "Specificity only"),
            ("heuristic_fallback", "Unweighted fallback")]
    vals = [(name, m["baselines"][k]["f1"]) for k, name in rows] + [("Logistic model (ours)", m["test"]["f1"])]
    fig, ax = plt.subplots(figsize=(COL, 1.45))
    y = np.arange(len(vals))
    for i, (name, cell) in enumerate(vals):
        ax.barh(i, v(cell), 0.6, color=BLUE if i == len(vals) - 1 else GREY,
                xerr=[[v(cell) - cell["ci95"][0]], [cell["ci95"][1] - v(cell)]], error_kw=ERR)
        ax.text(cell["ci95"][1] + 0.015, i, f"{v(cell):.3f}", va="center", fontsize=6.8)
    ax.set_yticks(y, [n for n, _ in vals])
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"F1 for Vague, held-out companies (n = {m['test']['n']}, 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#E3E7E8", linewidth=0.6)
    save(fig, "fig_vagueness")


# ------------------------------------------------------------------ four-class results (final pipeline)
def final_brsr_run():
    return latest("verdicts_brsr", pick=lambda r: r["config"].get("guards") == "id+span+nli+arith+restate"
                  and "f12" in (r["config"].get("vagueness_model") or ""))


def fig_brsr_verdicts():
    run = latest("audit_risk")["config"]["verdict_run"]
    c = corpus_verdicts(run)
    order = [("Unverifiable", GREY), ("Vague", "#C9A227"), ("Supported", AQUA), ("Contradicted", ORANGE)]
    total = sum(c.values())
    fig, a = plt.subplots(figsize=(COL, 1.45))
    y = np.arange(len(order))[::-1]
    bars = a.barh(y, [c[k] for k, _ in order], 0.62, color=[col for _, col in order])
    for bar, (k, _) in zip(bars, order):
        a.text(bar.get_width() + total * 0.012, bar.get_y() + bar.get_height() / 2,
               f"{c[k]} ({100 * c[k] / total:.1f}%)", va="center", fontsize=6.8)
    a.set_yticks(y, [k for k, _ in order])
    a.set_xlim(0, max(c.values()) * 1.32)
    a.set_xlabel(f"Claims (all {total} claims in the corpus)")
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color="#E3E7E8", linewidth=0.6)
    save(fig, "fig_brsr_verdicts")


def fig_confusion():
    m = final_brsr_run()["metrics"]
    classes = ["Supported", "Contradicted", "Unverifiable", "Vague"]
    gold_rows = [g for g in classes if sum(m["confusion"][g].values()) > 0]
    mat = np.array([[m["confusion"][g][p] for p in classes] for g in gold_rows], dtype=float)
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    ax.imshow(mat / mat.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            share = mat[i, j] / mat[i].sum()
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if share > 0.55 else INK,
                    fontweight="bold" if classes[j] == gold_rows[i] else "normal")
    ax.set_xticks(range(len(classes)), classes, fontsize=7)
    ax.set_yticks(range(len(gold_rows)), [f"{g} (n={int(mat[i].sum())})" for i, g in enumerate(gold_rows)], fontsize=7)
    ax.set_xlabel("Predicted verdict")
    ax.set_ylabel("Reference label")
    ax.grid(False)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_confusion")


if __name__ == "__main__":
    fig_rq1()
    fig_rq2()
    fig_rq3()
    fig_rq4()
    fig_brsr()
    fig_fixes()
    fig_vagueness()
    fig_brsr_verdicts()
    fig_confusion()
