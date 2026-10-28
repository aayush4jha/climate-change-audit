"""Hallucination controls around the judge (plan Phase 8), each switchable.

  control  guard            what it does                                        on failure
  -------  ---------------  --------------------------------------------------  ---------------------------
  3        id_whitelist     drop cited evidence ids not in the bundle           no ids left -> Unverifiable
  2        span             drop quotes that are not exact substrings of the    no quote left -> Unverifiable
                            evidence they cite
  5        nli              every rationale sentence must be entailed by the    any not entailed -> Unverifiable
                            cited evidence (or the computed facts)
  6        consistency      run the judge N times with shuffled evidence;      disagreement -> Unverifiable
                            majority verdict
  10       abstain          confidence below a dev-tuned threshold              -> Unverifiable
  12       restate          a decisive verdict must cite independent evidence:  only company prose -> Unverifiable
                            a report table, a registry or a news item
                            (guideline §5.1: the claim restated is not evidence)
  5a       nli+arith        an NLI-failing sentence passes if every number in   (relaxes control 5)
                            it is in the cited evidence or one arithmetic step
                            from two such numbers (guideline §5.2: derived
                            values such as a share from two table rows)

Only Supported / Contradicted verdicts can be demoted: an Unverifiable or
Vague verdict makes no claim that evidence must back. Every guard records what
it did in record["guard_log"], which is what the ablation (RQ4) and the
risk-coverage curve are computed from. Constrained decoding (1), Python
arithmetic (4), counter-evidence retrieval (7), excluding the claim's own chunk
(8), metadata filters (9) and untrusted-news delimiters (11) are enforced
upstream and are always on.

NLI uses a DeBERTa-v3 NLI cross-encoder (NLI_MODEL, default
cross-encoder/nli-deberta-v3-base); a sentence counts as entailed when
P(entailment) >= NLI_THRESHOLD (default 0.5) against at least one cited item.
"""
from __future__ import annotations

import os
import random
import re
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence

from ..claims.schema import normalize_span
from .judge import JudgeOutput, run_judge

NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
_nli = None
_nli_lock = threading.Lock()          # verify_claims.py runs the judge from several threads


@dataclass
class GuardConfig:
    id_whitelist: bool = True
    span: bool = True
    nli: bool = True
    consistency_runs: int = 1          # >1 enables self-consistency
    abstain_threshold: Optional[float] = None
    restatement: bool = False
    nli_arith: bool = False
    seed: int = 13

    def name(self) -> str:
        on = [g for g, v in (("id", self.id_whitelist), ("span", self.span), ("nli", self.nli),
                             ("arith", self.nli and self.nli_arith), ("restate", self.restatement)) if v]
        if self.consistency_runs > 1:
            on.append(f"consistency{self.consistency_runs}")
        if self.abstain_threshold is not None:
            on.append(f"abstain{self.abstain_threshold}")
        return "+".join(on) or "none"

    @classmethod
    def all_off(cls) -> "GuardConfig":
        return cls(id_whitelist=False, span=False, nli=False, consistency_runs=1, abstain_threshold=None)


# ------------------------------------------------------------------ numbers (controls 5a and 12)

_NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


def _numbers(text: str) -> List[float]:
    """Numbers in text, without years and page-like small integers used as labels."""
    out = []
    for m in _NUM.finditer(text or ""):
        s = m.group().replace(",", "")
        v = float(s)
        if "." not in s and 1900 <= v <= 2100:          # years
            continue
        out.append(v)
    return out


def _close(a: float, b: float) -> bool:
    """§5.2 tolerance: within 1%."""
    return abs(a - b) <= 0.01 * max(abs(a), abs(b))


def _rounds_to(c: float, x: float, shown: str) -> bool:
    """c equals x at the precision x is written with (55.18 -> "55.2")."""
    d = len(shown.split(".", 1)[1]) if "." in shown else 0
    return abs(round(c, d) - x) < 10 ** -(d + 6) or abs(round(abs(c), d) - abs(x)) < 10 ** -(d + 6)


def _derivable(x: float, shown: str, pool: List[float]) -> bool:
    """x is in pool, or one step (a±b, a/b, a/(a+b), (a−b)/a; shares also ×100) from two pool numbers,
    matching at the precision x is written with. The pool is the quoted text and computed facts only,
    which keeps it small: over a whole chunk almost any number is one step from some pair."""
    if any(_close(x, p) for p in pool):
        return True
    pool = sorted(set(p for p in pool if p))[:60]
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            for c in (a + b, b - a, a / b, b / a, a / (a + b), b / (a + b), (b - a) / a, (b - a) / b):
                if _rounds_to(c, x, shown) or _rounds_to(100 * c, x, shown):
                    return True
    return False


def _arith_supported(sentence: str, pool: List[float]) -> bool:
    shown = [m.group().replace(",", "") for m in _NUM.finditer(_CITATION.sub("", sentence))]
    shown = [s for s in shown if not ("." not in s and 1900 <= float(s) <= 2100) and float(s) not in (1, 2, 3)]
    return bool(shown) and all(_derivable(float(s), s, pool) for s in shown)


# a BRSR table row flattened into text: a label, then the current- and previous-year values side by side
_ADJACENT = re.compile(r"(?<![\w.,%-])(\d[\d,]*(?:\.\d+)?)\s+(\d[\d,]*(?:\.\d+)?)(?![\w.%-])")


def _is_table_row(quote: str) -> bool:
    for m in _ADJACENT.finditer(quote):
        if re.search(r"[A-Za-z]{3,}", quote[:m.start()]) and not any(
                not re.search(r"[.,]", v) and 1900 <= float(v) <= 2100 for v in m.groups()):
            return True
    return False


def _independent(item: dict, quotes: List[str]) -> bool:
    """§5.1: reported tables, registries and news count; the company's prose does not, even when it
    quotes other figures (highlights pages restate the claim next to unrelated numbers). A quote that
    is a flattened table row counts as a table even when the chunk was typed as text."""
    if item.get("source_type") in ("registry", "news"):
        return True
    meta = str(item.get("meta") or "")
    if "'kind': 'table'" in meta or "Original Table:" in (item.get("text") or ""):
        return True
    return any(_is_table_row(q) for q in quotes)


def nli_entailment_scorer() -> Callable[[List[tuple]], List[float]]:
    """P(entailment) for (premise, hypothesis) pairs, from the NLI cross-encoder."""
    def score(pairs: List[tuple]) -> List[float]:
        global _nli
        with _nli_lock:
            if _nli is None:
                from sentence_transformers import CrossEncoder
                # CPU by default for the same reason as the reranker (variable-length
                # pairs on Apple GPUs compile a graph per shape); NLI_DEVICE overrides.
                _nli = CrossEncoder(NLI_MODEL, revision=os.getenv("NLI_MODEL_REVISION") or None,
                                    device=os.getenv("NLI_DEVICE", "cpu"))
        import numpy as np
        logits = np.asarray(_nli.predict(pairs, show_progress_bar=False))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        labels = {v.lower(): k for k, v in _nli.model.config.id2label.items()}
        return probs[:, labels["entailment"]].tolist()
    return score


_CITATION = re.compile(r"\(?\s*(?:evidence\s+)?\[(?:report|registry|news):[^\]]*\]\s*\)?", re.IGNORECASE)
# "The report's page 5 table states verbatim: ...", "Page 11 lists ..." — attribution the
# premise cannot entail ("page 11" is not in the evidence text); the fact after it is what counts.
_ATTRIB_VERB = re.compile(r"\b(?:states?|lists?|reports?|shows?|says|notes|records?|mentions?|confirms?)\b(?!['\u2019])"
                          r"(?:\s+verbatim)?(?:\s+that)?\s*:?\s*", re.IGNORECASE)
_ATTRIB_SOURCE = re.compile(r"\b(?:report|page|table|brsr|disclosure|evidence|section|registry|sbti|"
                            r"document|filing|dashboard|climate trace)\b", re.IGNORECASE)


def _hypothesis(sentence: str) -> str:
    """A rationale sentence as an NLI hypothesis: no citations, no leading attribution."""
    s = _CITATION.sub("", sentence).strip()
    head = s[:90].split('"', 1)[0].split("\u201c", 1)[0]           # only before any quoted text
    for m in _ATTRIB_VERB.finditer(head):              # first verb preceded by a named source
        if _ATTRIB_SOURCE.search(head[:m.start()]):
            s = s[m.end():]
            break
    s = s.strip(' "\u201c\u201d')
    return " ".join(s.split()) or sentence


def _premise_window(text: str, quotes: List[str], size: int = 1200) -> str:
    """The evidence's original prose, centred on what the judge quoted.

    Enriched chunks start with metadata blocks ("Content Type: … Document: …"),
    so a plain prefix often cuts off the very sentence being checked. The
    window is taken from the source prose (or original table) around the first
    quote that occurs in it, else from the start of the prose.
    """
    from ..claims.extract import source_prose
    prose = text.split("Original Table:\n", 1)[1] if "Original Table:\n" in text else source_prose(text)
    flat = " ".join(prose.split())
    for q in quotes:
        i = flat.lower().find(" ".join(q.split()).lower()[:80])
        if i >= 0:
            start = max(0, i - size // 3)
            return flat[start:start + size]
    return flat[:size]


def _evidence_by_id(bundle: dict) -> Dict[str, dict]:
    return {e["evidence_id"]: e for source in bundle["evidence"].values() for e in source}


def _demote(rec: dict, guard: str, reason: str) -> None:
    if rec["verdict"] in ("Supported", "Contradicted"):
        rec["guard_log"].append({"guard": guard, "action": "demoted", "from": rec["verdict"], "reason": reason})
        rec["verdict"] = "Unverifiable"


def collect_judge_runs(claim, bundle: dict, numeric: Optional[dict], n_runs: int = 1, seed: int = 13,
                       generator: Optional[Callable] = None) -> List[Optional[JudgeOutput]]:
    """The judge's outputs for one claim: run 0 sees the bundle order, later runs a shuffled order.

    Separated from apply_guards() so an ablation can call the LLM once and apply
    every guard configuration offline (guards are deterministic given these outputs).
    """
    ids = list(_evidence_by_id(bundle))
    rng = random.Random(f"{seed}:{claim.claim_id}")
    outputs: List[Optional[JudgeOutput]] = []
    for i in range(max(1, n_runs)):
        order = ids[:]
        if i > 0:
            rng.shuffle(order)
        outputs.append(run_judge(claim, bundle, numeric, order=order, generator=generator))
    return outputs


def judge_with_guards(claim, bundle: dict, numeric: Optional[dict], cfg: GuardConfig,
                      generator: Optional[Callable] = None,
                      nli_scorer: Optional[Callable[[List[tuple]], List[float]]] = None) -> dict:
    """Judge one claim and apply the configured guards. Returns a verdict record."""
    runs = collect_judge_runs(claim, bundle, numeric, cfg.consistency_runs, cfg.seed, generator)
    return apply_guards(claim, bundle, numeric, runs, cfg, nli_scorer)


def apply_guards(claim, bundle: dict, numeric: Optional[dict], runs: Sequence[Optional[JudgeOutput]],
                 cfg: GuardConfig, nli_scorer: Optional[Callable[[List[tuple]], List[float]]] = None) -> dict:
    """Apply the configured guards to judge outputs already collected (see module doc).

    Self-consistency uses the first cfg.consistency_runs outputs; the other guards
    only look at the majority output.
    """
    rec = {"claim_id": claim.claim_id, "guards": cfg.name(), "guard_log": [], "judge_runs": []}
    outputs: List[JudgeOutput] = [o for o in list(runs)[: max(1, cfg.consistency_runs)] if o is not None]
    rec["judge_runs"] = [o.verdict for o in outputs]
    if not outputs:
        rec.update(verdict="Unverifiable", judge_verdict=None, rationale=[], evidence_ids=[], quotes=[],
                   confidence=0.0, judge_failed=True)
        rec["guard_log"].append({"guard": "judge", "action": "failed", "reason": "no valid judge output"})
        return _finalise(rec, claim)
    votes = Counter(o.verdict for o in outputs)
    majority, count = votes.most_common(1)[0]
    out = next(o for o in outputs if o.verdict == majority)
    rec.update(verdict=out.verdict, judge_verdict=out.verdict, rationale=list(out.rationale),
               evidence_ids=list(out.evidence_ids), quotes=[q.model_dump() for q in out.quotes],
               confidence=out.confidence, judge_failed=False)
    if cfg.consistency_runs > 1:
        rec["agreement"] = count / len(outputs)
        if count < len(outputs):
            _demote(rec, "consistency", f"verdicts disagreed across runs: {dict(votes)}")

    evidence = _evidence_by_id(bundle)

    # ---- control 3: evidence-ID whitelist
    if cfg.id_whitelist:
        unknown = [i for i in rec["evidence_ids"] if i not in evidence]
        if unknown:
            rec["guard_log"].append({"guard": "id_whitelist", "action": "dropped_ids", "ids": unknown})
            rec["evidence_ids"] = [i for i in rec["evidence_ids"] if i in evidence]
            rec["quotes"] = [q for q in rec["quotes"] if q["evidence_id"] in evidence]
        if not rec["evidence_ids"]:
            _demote(rec, "id_whitelist", "no cited evidence id is in the bundle")

    # ---- control 2: verbatim quotes
    if cfg.span:
        bad = [q for q in rec["quotes"]
               if q["evidence_id"] not in evidence
               or normalize_span(q["text"]) not in normalize_span(evidence[q["evidence_id"]]["text"])]
        if bad:
            rec["guard_log"].append({"guard": "span", "action": "dropped_quotes", "n": len(bad)})
            rec["quotes"] = [q for q in rec["quotes"] if q not in bad]
        if not rec["quotes"]:
            _demote(rec, "span", "no quote is an exact substring of its cited evidence")

    # ---- control 5: NLI entailment of every rationale sentence
    if cfg.nli and rec["verdict"] in ("Supported", "Contradicted") and rec["rationale"]:
        quotes_by_id: Dict[str, List[str]] = {}
        for q in rec["quotes"]:
            quotes_by_id.setdefault(q["evidence_id"], []).append(q["text"])
        claim_line = f"Claim: {claim.verbatim_span}"
        premises = [f"{claim_line}\nEvidence: {_premise_window(evidence[i]['text'], quotes_by_id.get(i, []))}"
                    for i in rec["evidence_ids"] if i in evidence]
        if len(premises) > 1:                          # sentences that combine two items
            premises.append(f"{claim_line}\nEvidence: " + " ".join(
                _premise_window(evidence[i]["text"], quotes_by_id.get(i, []), size=500)
                for i in rec["evidence_ids"] if i in evidence))
        if numeric:
            premises.append(f"{claim_line}\nComputed facts: {numeric}"[:1500])
        if premises:
            scorer = nli_scorer or nli_entailment_scorer()
            threshold = float(os.getenv("NLI_THRESHOLD", "0.5"))
            hypotheses = [_hypothesis(s) for s in rec["rationale"]]
            pairs = [(p, s) for s in hypotheses for p in premises]
            probs = scorer(pairs)
            per_sentence = [max(probs[j * len(premises):(j + 1) * len(premises)])
                            for j in range(len(rec["rationale"]))]
            rec["nli_entailment"] = [round(p, 3) for p in per_sentence]
            failing = [s for s, p in zip(rec["rationale"], per_sentence) if p < threshold]
            if failing and cfg.nli_arith:
                pool = [n for q in rec["quotes"] for n in _numbers(q["text"])] + _numbers(str(numeric or ""))
                passed = [s for s in failing if _arith_supported(s, pool)]
                if passed:
                    rec["guard_log"].append({"guard": "nli_arith", "action": "passed", "n": len(passed)})
                    failing = [s for s in failing if s not in passed]
            if failing:
                _demote(rec, "nli", f"{len(failing)} rationale sentence(s) not entailed by cited evidence")

    # ---- control 12: independent evidence (no restatement-only verdicts)
    if cfg.restatement and rec["verdict"] in ("Supported", "Contradicted"):
        quotes_by_id: Dict[str, List[str]] = {}
        for q in rec["quotes"]:
            quotes_by_id.setdefault(q["evidence_id"], []).append(q["text"])
        if not any(_independent(evidence[i], quotes_by_id.get(i, [])) for i in rec["evidence_ids"] if i in evidence):
            _demote(rec, "restate", "only company narrative restating the claim was cited (guideline §5.1)")

    # ---- control 10: abstention
    if cfg.abstain_threshold is not None and rec["confidence"] < cfg.abstain_threshold:
        _demote(rec, "abstain", f"confidence {rec['confidence']:.2f} < {cfg.abstain_threshold}")

    return _finalise(rec, claim)


def _finalise(rec: dict, claim) -> dict:
    """final_verdict: Vague when stage 3 flagged the claim vague, else the guarded verdict."""
    rec["vague_flag"] = bool(getattr(claim, "vague", False))
    rec["final_verdict"] = "Vague" if rec["vague_flag"] else rec["verdict"]
    return rec
