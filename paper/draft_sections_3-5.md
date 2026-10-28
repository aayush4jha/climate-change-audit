# Draft: Sections 3–5 (Problem formulation, Dataset, Method)

*Working draft, 2026-10-27. Numbers marked **[PENDING]** depend on runs or annotation not yet complete.
Every other number comes from a results file in `rag_app/results/`.*

---

## 3 Problem Formulation and Claim Taxonomy

We treat greenwashing screening as **claim verification against independent evidence**, rather than as a
classification of claim wording.

### 3.1 Inputs and outputs

- **Input:** a company's sustainability disclosure *D* for fiscal year *t*.
- **Claims:** the system first extracts a set of climate claims *C = {c₁, …, cₙ}* from *D*.
- **Verdict:** for each claim it assigns one verdict *y ∈ {Supported, Contradicted, Unverifiable, Vague}*.
- **Grounding:** each verdict comes with a rationale and the identifiers of the evidence items it rests on.
- **Company score:** claim-level outcomes are aggregated into a company-level risk score, used only to rank
  companies for human review.

### 3.2 Claim schema

Each claim is a typed record (Table X) with two kinds of field.

**Provenance fields,** filled by the pipeline, never by a model:

- company (ISIN);
- fiscal year;
- source document, page and chunk.

**Content fields,** filled by a constrained LLM decoder:

- **`verbatim_span`.** It must be a substring of the source text, which is checked mechanically.
- **`claim_type`:** `net_zero`, `pct_reduction`, `intensity`, `renewable_share`, `offset_based` or
  `generic`.
- **GHG `scope`,** `baseline_year`, `target_year`, `metric`, `value` and `unit`.
- **Three flags:** `is_quantified`, `is_conditional` and `relies_on_offsets`.

**Conventions.**

- **Fiscal years.** Indian fiscal years are recorded by their start year (FY 2019-20 → 2019). This keeps
  claims, reported figures and registry years on one axis, while recording which source uses calendar
  years.
- **Empty fields are informative.** A field the text does not state stays empty. The pattern of empty
  fields is itself a vagueness signal (§5.3).

### 3.3 Verdicts

| Verdict | Definition |
|---|---|
| Supported | Independent evidence confirms the claim on the same metric, scope and period (within ±1%), or a registry confirms a status claim. |
| Contradicted | Independent evidence conflicts directly on the same metric, scope and period, beyond tolerance. |
| Unverifiable | No evidence decides the claim. This includes evidence on a different metric definition, and evidence that only restates the claim. |
| Vague | The claim is too unspecific for any evidence to decide it. |

**Two design choices separate this from wording-based classification:**

1. **Restatements are not evidence.** A claim repeated elsewhere in the same report is not evidence for
   itself (§5.4).
2. **Definitional mismatches are not contradictions.** Evidence on a different metric definition (e.g. an
   intensity target versus an absolute reduction) yields *Unverifiable*, never *Contradicted*.

Both choices lower the rate of false accusations, which we treat as the costliest error (§9).

---

## 4 Dataset

### 4.1 Corpus

- **Disclosure type.** We study the **Business Responsibility and Sustainability Report (BRSR)**, which SEBI
  has required from India's largest listed companies since FY 2022-23. It has a fixed structure: general
  disclosures (Section A), management processes (Section B), and principle-wise performance (Section C,
  Principles 1–9). Principle 6 (Environment) holds the energy, emissions, water and waste indicators.
- **Companies.** 35 companies from the NIFTY 50: 18 in high-emission sectors (cement, steel and metals,
  power, coal, oil and gas, automobiles, ports, aviation, construction, paints) and 17 in low-emission
  sectors (IT services, banking, FMCG, telecom, pharmaceuticals, consumer goods).
- **Identifiers.** Names and ISINs come from NSE's official constituent and equity lists. They are never
  entered by hand, because the ISIN is the join key across report, registry and news.

**Reports collected:** 63 BRSR PDFs.

| Fiscal year | Companies covered | Gaps |
|---|---|---|
| FY 2023-24 | 34 of 35 | One company publishes no PDF. |
| FY 2022-23 | 29 of 35 | Not found: 4. Blocked: 2. One company changed fiscal-year end and has no FY 2022-23 report. |

**Collection checks.**

- **Sources.** Every file came from a public filing on NSE or BSE, or from the company's site.
- **Verification.** Every file was checked to open, to identify itself as a BRSR, and to report the target
  fiscal year. Search results pointing to the wrong company were caught by checking the Corporate
  Identity Number (CIN) and were discarded.
- **Embedded BRSRs.** Four BRSRs sit inside longer annual or sustainability reports. They were cut out at
  fixed, recorded page ranges.

**Provenance.** The source URL, page count and notes for every company-year are released with the data
(`SOURCES.csv`).

### 4.2 Evidence sources

- **SBTi Target Dashboard.** A dated export: 15,842 companies, 609 of them in India. Matching is by ISIN,
  then by exact normalised name. Of our 35 companies, 11 are listed under their own ISIN.
  - Group-level entries (e.g. a parent company or a subsidiary listed separately) are documented but
    deliberately **not** attributed to the listed company.
  - The evidence text for an unlisted company states that group entities may be listed separately.
- **Climate TRACE.** Plant-level emission estimates for Indian assets (API v6): 10,023 asset-years across 18
  emission-heavy subsectors, 2022–2024.
  - Assets are attributed by owner name. Wholly owned subsidiaries are included only where the company's
    operations sit in them (Coal India's eight coalfield subsidiaries). Joint ventures are excluded.
  - Eleven companies own tracked assets.
  - Climate TRACE reports calendar years and may not cover every plant, so it is never used on its own to
    contradict a fiscal-year disclosure.
- **Net Zero Tracker.** Company target records (end target and year, interim target, status, scope
  coverage, source document), CC BY 4.0, dated snapshot. It covers 26 of our 35 companies: 23 by exact
  ISIN and 3 by the same issuer's pre-split ISIN, hand-checked. It gives independent target records for
  more than twice as many companies as SBTi does. A company it does not track is stated as such, never as
  having no target.
- **News.** Headlines from the GDELT DOC 2.0 API, queried per company for FY 2022-23 to FY 2024-25 and
  filtered per claim to a time window: from one year before the reporting year to six months after it
  ends. Headlines are treated as untrusted input (§5.6). **[PENDING: coverage once collection completes]**

### 4.3 Annotation

- **Guideline.** Two annotators label each claim following a written guideline (released). The guideline
  is piloted on 50 claims and revised until Cohen's κ ≥ 0.6 on each of `is_claim`, `vague` and `verdict`.
- **Labels per claim:**
  1. whether the item is a climate claim;
  2. corrections to each extracted field;
  3. vagueness;
  4. the verdict, with cited evidence and a quote.
- **Split.** By company, never by claim: about 30% of companies for development and 70% for test. No
  company is tuned on and tested on. **[PENDING: claim counts, κ after pilot]**

### 4.4 Public benchmarks used per stage

| Stage | Dataset |
|---|---|
| Claim detection | environmental_claims (Stammbach et al. 2023) |
| Claim type | netzero_reduction (Schimanski et al. 2023) |
| Vagueness feature | climate_specificity |
| Retrieval | ClimRetrieve (Schimanski et al. 2024; report-level V1, commit `82d48919`; 32 reports, 16 core questions) |
| End-to-end greenwashing labels | EmeraldData (EmeraldMind) |
| Verifier sanity check | CLIMATE-FEVER |

EmeraldMind's evidence store is not public. Our EmeraldData settings therefore use our own evidence, and
are not directly comparable with EmeraldMind's published scores.

---

## 5 Method

The pipeline has six stages. Every stage is a separate function with its configuration recorded in each
results file (models, revisions, git commit, seed).

### 5.1 Ingestion

PDFs are parsed twice:

- **OpenDataLoader:** reading order and semantic elements.
- **PyMuPDF table detection:** rebuilds each table cell from the glyphs whose centre lies inside the cell.

**Why glyph-level cells.** On real BRSRs, both parsers' default text assembly detached decimal points from
their numbers (for example, 7,985,999.42 tCO2e came out as "798599942 ."), dropped word spaces, and
merged data rows into headers.

- The glyph-based rebuild recovers the values exactly.
- Where horizontal rules are missing, rows are re-detected from text alignment, and wrapped label lines are
  re-attached.

**Climate metrics from tables.** A rule-based extractor turns climate tables into rows of the form (metric,
scope, fiscal year, value, unit, page). It:

- normalises units: tCO2e; GJ; kL; intensities per ₹ crore; and per million USD for PPP-adjusted
  intensities;
- handles Indian notation ("1,20,345", "per INR Lacs") and keeps the case-sensitive "Mt" (megatonnes)
  apart from "MT" (metric tonnes);
- keeps three intensity kinds separate: per turnover, PPP-adjusted, and per unit of output;
- marks the first occurrence of each metric and year as entity-level, since BRSR places facility-level
  indicators later in the report.

**Sections and indexing.**

- BRSR sections and Principles 1–9 are tagged with a pass that follows the document's reading order. It
  ignores tables of contents and cross-references.
- Each chunk is indexed with its section as a prefix. The prefix can be switched off for the ablation.

**Extraction coverage.** On the 63-report corpus, entity-level Scope 1 and Scope 2 for the reporting year are
extracted from **47 reports (75%)**, up from 35 (56%) in the first version. Four fixes account for the gain:

- a layout fallback that rebuilds unruled GHG tables from word positions, which only fills missing values
  on Principle 6 pages;
- more fiscal-year header spellings ("FY'23", "FY-2024", "Fiscal 2024");
- glyph coordinates mapped through page rotation;
- decoding a shifted font encoding, and only when the decoded page reads as English.

The changes also corrected four values that were already wrong (e.g. a Scope 1 figure 100× too large,
caused by a footnote marker glued to the number). We checked 22 new or changed values against the PDFs and
found none wrong.

Of the 16 reports still without coverage:

- **5 have no text layer.** The glyphs are vector outlines, so OCR would be needed.
- **2 cross-refer to a separate integrated report.**
- **The remaining 9 are omitted deliberately,** because a value could only be produced by summing or
  guessing:
  - Scope 1 given only per gas or as gross/net, with no total;
  - standalone and consolidated columns whose headers are lost;
  - "MtCO2e" used to mean metric tonnes.
- **Guards:** values above 2 Gt (Scope 1/2) or above 10⁵ t per ₹ crore are rejected as implausible. A
  missing value leaves a claim Unverifiable, while a wrong one could produce a false accusation.

**[PENDING: accuracy against XBRL gold values]**

### 5.2 Claim detection and extraction

- **Detection.** A ClimateBERT classifier (`environmental-claims`) filters sentences. Its threshold, tuned
  on the classifier's validation split, is 0.0335; at that threshold test F1 is 0.756 (P 0.800, R 0.716).
- **Extraction.** Candidate sentences go to an LLM in one call per chunk. Decoding is constrained to the
  claim schema with a strict JSON schema, and output is validated with Pydantic, with one retry.
- **Span check.** Claims whose span is not a substring of the source are rejected.
- **Rule fill.** A deterministic parser may fill an empty year or scope, but only from the claim's own span.
  Every rule-filled field is recorded.
- **Deduplication.** Duplicates across pages are merged, and fragments of a longer claim from the same
  chunk are dropped.
- **Claim-type accuracy.** On a seeded 150-item sample of netzero_reduction, macro-F1 is 0.893 for three
  classes and 0.880 for net-zero vs reduction.

### 5.3 Vagueness

**Features:**

- ClimateBERT specificity and commitment probabilities;
- a hedging lexicon;
- the four empty-field indicators;
- `is_quantified` and `is_conditional`;
- two lexical cues taken from guideline §7: whether the span reports a completed action (installed,
  replaced, switched, piloted…) and whether it names a specific lever or technology (rooftop solar, VFD,
  LNG, alternative fuels…).

The two lexical cues were added after error analysis (§6.6). Without them, the model could only see
*missing fields*, so it flagged every concrete action that had no number, even though the guideline says
such actions are not vague.

**Model.** The features are combined by logistic regression trained on the development companies. The
threshold for *Vague* is chosen on development data, and calibration is reported as expected calibration
error (ECE) with reliability diagrams.

**Specificity component.** On climate_specificity, the specificity model reaches macro-F1 0.754 (ECE
0.097).

**Trained model.** The regression is trained on 643 corpus claims from 31 companies. Their vague /
not-vague labels are **silver**: written by an LLM annotator following our guideline, not by humans. It is
trained on 151 claims from development companies and tested on 492 claims from the held-out companies.

| Vague-class detector (test companies, n = 492, silver labels) | F1 [95% CI] |
|---|---|
| Rule-based fallback (unweighted features) | 0.632 [0.577, 0.684] |
| ClimateBERT specificity alone | 0.584 [0.530, 0.643] |
| Always *Vague* | 0.643 [0.600, 0.681] |
| **Logistic regression (ours)** | **0.832** [0.793, 0.869], ECE 0.073 |

*Labels v1 (guideline v0.1).* After the guideline revision (v0.2: "a concrete action with no number is not
vague"), the same 643 claims were relabelled. 43 labels changed y → n and none n → y. The final model is
trained on these v2 labels with the two lexical cues:

| Vague-class detector, v2 labels (test companies, n = 492) | F1 [95% CI] |
|---|---|
| Rule-based fallback | 0.636 |
| Always *Vague* | 0.588 |
| Logistic regression, 10 features | 0.778 |
| **Logistic regression + action/lever cues (final)** | **0.789** [0.749, 0.830], ECE 0.076 |

The v2 task is harder because the line between a concrete action and a pledge is semantic. The cues get
negative weights (−0.77 for an action, −1.12 for a named lever), as the guideline predicts.

The trained model beats every baseline with non-overlapping intervals. Specificity on its own is the
weakest signal: generic sustainability prose in BRSRs is often worded specifically. The silver labels
make this an upper-bound estimate until it is re-measured on the human-annotated test set **[PENDING]**.

**Before the trained model existed,** a transparent fallback was used. Every score it produced was marked
uncalibrated, and none of those scores is reported.

### 5.4 Evidence retrieval

**In-report evidence.** For each claim, the system builds two sets of queries from the structured fields:

- **supporting** queries (e.g. the stated scope and baseline);
- **refuting** queries (e.g. "emissions increased compared to previous year").

Retrieval is restricted to the claim's company and fiscal year, and uses hybrid BM25 + dense retrieval with
RRF fusion and cross-encoder reranking.

**The leakage rule** excludes the claim's own chunk **and every chunk that restates the claim**. Reports
repeat their headline claims (highlights pages, chairman's letters, duplicate tables), and without this
rule restatements produced most "Supported" verdicts in our development runs.

**Reported figures.** Retrieval can miss the one table row that settles a claim. Every energy or emissions
claim therefore also receives its report's parsed Principle 6 rows as a single deterministic evidence item
(scope 1/2/3, energy totals, renewable and non-renewable energy, intensities; values as printed, current
and previous year). The guideline ranks reported table figures as the strongest evidence, and stage 1
has already parsed them, so this costs no retrieval **[PENDING: ablation, §6.6]**.

**Registry evidence** comes from exact ISIN lookups. **News evidence** comes from a per-company hybrid index
filtered to the time window.

**Balance across directions.** Half of each source's slots are reserved for items found by refuting
queries, so counter-evidence is never crowded out.

**Retrieval comparison (RQ1, ClimRetrieve, 99 test tasks; tuned on 41 development tasks).**

| Configuration | nDCG@10 | Recall@10 |
|---|---|---|
| BM25 | 0.223 | 0.321 |
| Dense | 0.313 | 0.419 |
| Hybrid | 0.327 | 0.418 |
| Hybrid + rerank | 0.355 | 0.475 |

Reranking significantly beats BM25 (paired bootstrap p = 0.001) and dense retrieval (p = 0.022). Its gain
over plain hybrid retrieval is not significant at this size (p = 0.114).

### 5.5 Verification

**Numeric checker.** A deterministic Python checker computes target progress for quantified reduction
targets:

- change to date;
- the required and the observed compound annual rate;
- a least-squares projection to the target year.

It cites every number it uses. When the baseline year is not reported, it returns `insufficient_data` with
the reason. It also flags cross-year changes: moved targets, changed baselines, and restated figures.

**LLM judge.**

- **Inputs:** the claim, the evidence bundle (each item with its ID), and the checker's output, given as a
  computed fact the model must not recompute.
- **Output:** a verdict, a rationale, the evidence IDs, verbatim quotes, and a confidence, under a strict
  JSON schema.
- **Rationale form.** Rationale sentences must state facts plainly, so they can be checked automatically.
- **Vague claims** are judged as well. Both the judge's verdict and the final verdict (*Vague* when stage 3
  flags the claim) are stored.

### 5.6 Hallucination controls

| # | Control | Stage | Can be switched off |
|---|---|---|---|
| 1 | Constrained JSON decoding | extraction, judge | no |
| 2 | Verbatim-quote check: every quote must occur in its cited evidence | judge | yes |
| 3 | Evidence-ID whitelist | judge | yes |
| 4 | All arithmetic in Python | numeric checker | no (RQ3 compares) |
| 5 | NLI entailment of each rationale sentence (DeBERTa-v3 NLI), checked against the evidence prose around the quote with the claim stated first | after judge | yes |
| 6 | Self-consistency over shuffled evidence orders | judge | yes |
| 7 | Supporting + refuting retrieval | retrieval | no |
| 8 | Leakage rule (own chunk and restatements) | retrieval | no |
| 9 | Company and year filters | retrieval | no |
| 10 | Abstention below a development-tuned confidence | final | yes |
| 11 | News treated as untrusted, delimited input | judge prompt | no |
| 12 | Independent evidence: a decisive verdict must cite a reported table figure, a registry or a news item; company prose alone (the claim restated) cannot decide it | after judge | yes |
| 5a | Arithmetic exemption to control 5: a rationale sentence that NLI rejects still passes if every number in it is quoted in the evidence or follows from two quoted numbers in one step (a sum, difference, ratio or share), at the precision written | after judge | yes |

Controls 12 and 5a were added after error analysis of the BRSR verdicts (§6.6). Control 12 enforces
guideline §5.1, "the claim restated is not evidence", which the leakage rule (8) could not fully enforce:
restatements that paraphrase rather than repeat the claim survive retrieval. Control 5a addresses a
known blind spot of NLI. A sentence such as "renewables were 55.2% of energy" is a correct derivation
from two table rows, but it is not textually entailed by either row. Table rows that were flattened into
text chunks (a label followed by current- and previous-year values) count as tables for control 12.

**What happens on failure.** A failing control **demotes** a Supported or Contradicted verdict to
Unverifiable and logs the reason.

**How the ablation is run (RQ4).** The judge is called once per claim and every control configuration is
applied offline to the same outputs. Configurations therefore differ only in the controls, never in
sampling.

**Results so far** (full tables in §6.4):

- **EmeraldData** (100 claims, SBTi evidence, 3 judge runs per claim). The judge rarely commits: 6–8% of
  claims get a decisive verdict under any configuration.
  - With no controls it makes 7 accusations, and only 2 are correct (accusation precision 0.29).
  - The quote and ID checks never fire.
  - NLI removes one wrong accusation (precision 0.33).
  - Adding self-consistency over three shuffled runs leaves 4 accusations at precision 0.50.
- **CLIMATE-FEVER** (120 claims, Wikipedia evidence).
  - The controls raise Contradicted precision from 0.66 to 0.81, with 29 → 16 contradictions.
  - Macro-F1 falls from 0.483 to 0.425.

The pattern is consistent: the controls trade coverage for trustworthy accusations. **[PENDING: BRSR
ablation, which needs the gold verdict set]**

### 5.7 Aggregation

**Risk score.** The company risk score combines four terms:

risk = 0.3 · mean vagueness + 0.35 · share Contradicted + 0.15 · share Unverifiable + 0.2 · min(1,
cross-year flags / 3)

**Weight sensitivity.** We report the stability of the company ranking as Kendall's τ under 1,000
Dirichlet perturbations of the weights. **[PENDING]**

**Reports.** Per-company reports present each claim with its evidence, verdict and rationale, and are
labelled throughout as risk flags for human review.
