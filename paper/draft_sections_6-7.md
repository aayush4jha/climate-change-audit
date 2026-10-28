# Draft: Sections 6–7 (Results, Limitations and Ethics)

*Working draft, 2026-10-28. Every number below comes from a results file under `rag_app/results/`
(regenerated into `RESULTS.md` by `python -m eval.make_tables`). **[PENDING]** marks numbers that need the
corpus run or the human-annotated test set.*

---

## 6 Results

### 6.1 Stage-level components

| Stage | Dataset | Metric | Value [95% CI] |
|---|---|---|---|
| Claim detection | environmental_claims (test) | F1 | 0.756 [0.667, 0.835] |
| Claim type | netzero_reduction (seeded 150) | macro-F1, 3 classes | 0.893 [0.837, 0.941] |
| Vagueness: specificity feature | climate_specificity (test) | F1 (specific) | 0.673 [0.594, 0.734] |
| Vagueness: trained model | BRSR claims, held-out companies (n = 492), silver labels | F1 (vague) | 0.832 [0.793, 0.869] |
| Extraction coverage | 63 BRSRs | Scope 1+2 for the reporting year | 47 / 63 (75%; was 35); 22/22 spot-checked values correct **[PENDING: accuracy vs XBRL]** |

### 6.2 RQ1: Retrieval

On ClimRetrieve (99 test tasks), hybrid retrieval with cross-encoder reranking is best on every metric:

| Configuration | Recall@5 | Recall@10 | nDCG@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.177 | 0.321 | 0.223 | 0.301 |
| Dense (bge-m3) | 0.271 | 0.419 | 0.313 | 0.453 |
| Hybrid (RRF) | 0.277 | 0.418 | 0.327 | 0.457 |
| Hybrid + rerank | **0.311** | **0.475** | **0.355** | **0.463** |

Significance:

- Reranking beats BM25 (paired bootstrap on nDCG@10, p = 0.001) and dense retrieval (p = 0.022).
- Its gain over plain hybrid retrieval (+0.028) is not significant at n = 99 (p = 0.114).

Dense retrieval accounts for most of the improvement over lexical search. The reranker adds a smaller,
consistent gain, which matters most for recall at small k: the judge sees only the top items.

### 6.3 RQ2: Does external evidence help? (EmeraldData)

| Evidence setting | macro-F1 [95% CI] | accuracy | Unverifiable rate | McNemar p vs zero-shot |
|---|---|---|---|---|
| Zero-shot (no retrieval) | 0.681 [0.581, 0.767] | 0.69 | 0.52 | – |
| SBTi registry, controls on | 0.582 [0.487, 0.676] | 0.62 | 0.80 | 0.210 |
| SBTi registry, controls off | 0.619 [0.525, 0.714] | 0.63 | 0.66 | 0.362 |
| + news **[PENDING: collection in progress]** | | | | |
| ClimateBERT only **[PENDING]** | | | | |

No difference is significant. Two observations:

1. **The zero-shot score is confounded.** EmeraldData's companies are large multinationals whose
   controversies are likely in the model's training data. The zero-shot judge may be recalling rather than
   verifying (the confound flagged in our protocol).
2. **Evidence makes the judge more cautious.** With registry evidence it abstains more (Unverifiable 0.52
   → 0.80): a dated SBTi record rarely settles a marketing claim either way.

The setting EmeraldData does not cover is the one our system targets: numeric disclosure claims checked
against the company's own tables. That is tested on BRSR in §6.6.

### 6.4 RQ3: Python numeric checker vs LLM arithmetic

The tasks are 80 target-progress problems: 40 from real BRSR Scope 1+2 series and 40 synthetic, with 3–6
years each. The LLM receives the same numbers and the same formulas as the checker.

| Model | Status accuracy [95% CI] | No answer | change to date ≤1% | required annual rate ≤1% | observed annual rate ≤1% | projected change ≤1% |
|---|---|---|---|---|---|---|
| Python checker | 1.000 (by construction) | 0 | 100% | 100% | 100% | 100% |
| Nemotron-3.5 Super (120B, 12B active) | 0.975 [0.938, 1.000] | 2 (out of tokens) | 100% | 100% | 100% | 100% |
| Nemotron-3.5 Bolt E4B (8B total, 4B effective) | 0.500 [0.375, 0.613] | 0 | 30% | 2% | 14% | 0% |

- **The large model is reliable but not free.** When it finishes, its arithmetic is exact. Its failures are
  answers it never finished (2/80), not wrong numbers. It also spends thousands of reasoning tokens per
  task, against microseconds for the checker.
- **The small model fails outright.** Its on/off-track status is no better than chance.
  - Compound annual rates (89% more than 10% off) and least-squares projections (100% more than 10% off)
    are almost never right.
  - Its answers are always well-formed JSON, so nothing downstream would catch the errors.

Deterministic computation therefore removes a model-size dependence from the verdict, and that dependence
is invisible from the output format alone.

### 6.5 RQ4: Hallucination controls

The judge is called three times per claim and every control configuration is applied to the same outputs.

**EmeraldData** (100 claims, SBTi evidence):

| Configuration | accuracy [95% CI] | coverage | accusations | accusation precision |
|---|---|---|---|---|
| No controls | 0.57 [0.48, 0.66] | 0.08 | 7 | 0.29 |
| All (ID + quote + NLI) | 0.58 [0.49, 0.67] | 0.06 | 6 | 0.33 |
| All − NLI | 0.57 [0.48, 0.66] | 0.08 | 7 | 0.29 |
| All − ID / All − quote | 0.58 | 0.06 | 6 | 0.33 |
| All + self-consistency (3 runs) | 0.61 [0.52, 0.70] | 0.04 | 4 | 0.50 |

**CLIMATE-FEVER** (120 claims, 40 per label, Wikipedia evidence):

| Controls | macro-F1 [95% CI] | Contradicted precision | Contradicted predictions |
|---|---|---|---|
| Off | 0.483 [0.396, 0.573] | 0.66 | 29 |
| On | 0.425 [0.333, 0.511] | 0.81 | 16 |

What the ablation shows:

- **Which controls act.** In this judge, NLI and self-consistency are the controls that matter. The ID
  whitelist and the quote check never fired: with a strict output schema, the model cited real IDs and
  quoted verbatim.
- **What they trade.** The controls exchange coverage and macro-F1 for accusations that are more often
  right, which is the trade a screening tool should make: a false greenwashing accusation is the costly
  error.
- **How strong the evidence is.** On EmeraldData the counts are small (4–7 accusations), so this is
  directional evidence only. The CLIMATE-FEVER result (16 vs 29 accusations, precision 0.81 vs 0.66) is
  the larger sample.

**[PENDING: BRSR ablation and risk-coverage curve on the gold verdict set]**

### 6.6 End-to-end on the BRSR corpus

**Claims and verdicts.** The pipeline extracted 643 claims from 53 reports of 31 companies; every span
matches its source exactly. With controls `id+span+nli`, the verdicts were Vague 341, Unverifiable 272,
Supported 28 and Contradicted 2. The judge almost never accuses: most BRSR climate statements either are
not checkable or have no independent evidence.

**Verdict quality.** Scored against the silver gold set (146 claims labelled by an LLM annotator under
guideline v0.2; **silver**, see §7):

| Pipeline version | macro-F1 [95% CI] | accuracy | Supported F1 | Vague F1 |
|---|---|---|---|---|
| v1: controls 2/3/5, vagueness model v1 | 0.567 [0.503, 0.656] | 0.753 | 0.105 | 0.818 |
| + control 12 (independent evidence), vagueness v2 | 0.593 [0.517, 0.696] | 0.788 | 0.133 | 0.832 |
| + control 5a (arithmetic exemption) = **v2** | **0.627** [0.533, 0.730] | **0.788** | **0.235** | **0.832** |

Macro-F1 is averaged over the classes present. The gold set contains no Contradicted claim, and the
pipeline made no accusation on it in any version.

**Error analysis.** We labelled the cause of all 36 disagreements of v1 (`eval/error_analysis.py`; causes
assigned by an LLM annotator, so also silver):

| Primary cause | n |
|---|---|
| Vagueness flag overrode the judge | 24 (67%) |
| Judge trusted the company's own restatement | 5 |
| NLI rejected a correct derivation | 3 |
| Judge reasoning error | 2 |
| Judge produced no valid output | 1 |
| Pipeline right, label wrong | 1 |

Counting secondary causes as well: judge over-trust 11, retrieval missed the deciding table row 4,
NLI false rejection 5, genuine guideline ambiguity 5. Three findings follow.

1. **The vagueness labels and the gold labels came from different guideline versions.** The vagueness
   training labels were written under v0.1. The rule "a concrete action with no number is not vague" was
   added in v0.2, during the verdict-labelling round. Relabelling the vagueness set under v0.2 alone did
   *not* help (gold vague-F1 0.824 → 0.803), because the model's features describe only missing fields
   and cannot see an action. Two lexical cues from the guideline's own wording fixed this (§5.3). We did
   not tune the combination rule instead: overriding the flag less often, or dropping it, lowers macro-F1
   (to 0.36 when the flag is dropped), because the flag also catches many truly vague claims.
2. **The judge over-trusts restatements.** Paraphrased restatements survive the leakage rule, and the
   judge cites them as support. Control 12 demoted 10 verdicts on the gold set, and all 10 demotions were
   correct.
3. **NLI cannot verify arithmetic.** Control 5a restores correct table-derived Supported verdicts. Alone,
   it also promoted four restatement-based verdicts (all wrong), and control 12 catches those. This is why
   the two are only useful together.

**These fixes are post-hoc.** Each one is a rule taken from the guideline, not a fitted parameter, and each
was checked on held-out companies: on the 105 gold claims from companies outside the vagueness model's
training split, accuracy rises from 0.743 to 0.790. But all of them were *found* by inspecting this gold
set. The overall change, 12 claims fixed and 7 broken, is not significant (McNemar exact p = 0.36).
The v2 pipeline is therefore re-evaluated, unchanged, on the human-annotated pilot **[PENDING]**.

**Reported-figure evidence.** An ablation that adds the report's parsed Principle 6 figures to the gold
claims' bundles, holding everything else fixed, is **[PENDING]**.

**RQ4 on BRSR.** **[PENDING: ablation including controls 12 and 5a, 3 judge runs per claim]**

**Company ranking.** 31 companies are ranked. Under 1,000 Dirichlet draws of the weights, the mean
Kendall τ against the default ranking is 0.71 (5th percentile 0.31). The top of the ranking is stable, but
mid-ranking positions depend on the weights, which is one more reason not to present the ranking as a
rating.

---

## 7 Limitations and Ethics

**Silver labels.**

- The vagueness model reported here is trained and tested on labels written by an LLM annotator following
  our guideline, not by people.
- Those labels are as consistent as the guideline, and the annotator model's mistakes are shared between
  train and test.
- We report them as silver and replace them with the human-annotated test set for the final numbers.

**Coverage, not accuracy, limits the numeric checker.**

- The checker is exact, but only when emissions tables are parsed.
- Scope 1+2 was recovered from 75% of reports. The rest have no text layer (4), point to another report (2), or
  are deliberately left empty because a value would need summing or guessing (10).
- An opt-in OCR fallback (Tesseract, `OCR_FALLBACK=1`) recovers a text layer for all 4 image-only reports. In a
  dry run it adds complete Scope 1/2 rows for one report and prior-year rows for another; the other two read
  cleanly but their table layouts are not yet parsed **[PENDING: reprocess with OCR]**.
- Claims about the other reports cannot be numerically checked, and are left Unverifiable rather than
  guessed.

**Registries are partial and dated.**

- SBTi lists 11 and Net Zero Tracker 26 of our 35 companies. Climate TRACE covers only emission-heavy
  assets and reports calendar years.
- Absence from a registry is never treated as evidence against a claim.
- Every registry item carries its snapshot date.

**News.**

- GDELT rate limits restricted news collection.
- Headlines are short, and they are treated as untrusted input that cannot by itself produce a
  Contradicted verdict.

**Benchmark mismatch.**

- EmeraldData and CLIMATE-FEVER test general claims against general evidence.
- They do not test the numeric, disclosure-based checking our system is built for, so the BRSR evaluation
  is the main result.
- Our EmeraldData scores use our own evidence and are not comparable with EmeraldMind's published scores.

**Model-knowledge confound.** The zero-shot baseline may answer from memory about well-known companies.

**Single judge model.**

- The verdicts come from one judge model (Nemotron-3.5 Super, via NVIDIA NIM).
- RQ3 shows that model size matters a great deal for any arithmetic left to the model.
- Results with an open model run locally are left to future work **[or PENDING if run]**.

**Ethical use.**

- The output is a set of *risk flags for human review*, not a finding of greenwashing. Every page of the
  report and UI says so.
- A *Contradicted* verdict means the cited evidence conflicts with the claim as written. It can reflect a
  parsing error or a restatement, so every verdict links to the exact page and quote.
- Publishing rankings of named companies from an automated system could harm reputations. We release the
  method, code and per-claim evidence so that every flag can be checked, and we do not present the ranking
  as a rating.
