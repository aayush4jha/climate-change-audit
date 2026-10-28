# Draft: Title, Abstract, Sections 1–2 (Introduction, Related Work)

*Working draft, 2026-10-28.*
- **Citations:** checked against primary sources (2026-10-28); BibTeX entries are in `references.bib`.
- **Numbers:** the abstract's numbers come from §6; **[PENDING]** marks results that need human labels.

---

**Title (working):** Auditing Corporate Climate Claims in Indian Sustainability Reports with
Evidence-Grounded, Deterministically Checked LLM Verification

## Abstract

**Problem.** India's Business Responsibility and Sustainability Report (BRSR) is mandatory for the 1,000
largest listed companies. It puts structured emissions tables next to free-text climate claims, so many
claims can in principle be checked against the company's own numbers. Few are.

**System.** We present a pipeline that:

- extracts climate claims from BRSRs into a structured schema;
- scores their vagueness;
- retrieves supporting *and* refuting evidence from the report, three public registries (SBTi, Net Zero
  Tracker, Climate TRACE) and news;
- issues one of four verdicts (Supported, Contradicted, Unverifiable, Vague), with every target-progress
  calculation done in Python rather than by the LLM, and with layered hallucination controls.

**Corpus.** 63 BRSRs from 35 companies across ten sectors.

**Findings.**

1. **Retrieval:** hybrid retrieval with reranking improves nDCG@10 from 0.223 (BM25) to 0.355 on
   ClimRetrieve.
2. **Arithmetic:** a 120B reasoning model gets target-progress arithmetic right whenever it finishes, but a
   small model is no better than chance (status accuracy 0.50) while emitting well-formed answers. Python
   computation removes this hidden model-size dependence.
3. **Controls:** entailment checks and self-consistency trade coverage for more precise accusations (on
   CLIMATE-FEVER, Contradicted precision rises from 0.66 to 0.81).
4. **BRSR end to end:** on 643 claims from 53 reports, the system makes almost no accusations and abstains
   on most claims. Against a silver gold set, error analysis traced two thirds of the errors to the
   vagueness stage, and showed that guideline-derived controls (independent evidence, an arithmetic
   exemption to NLI) raise macro-F1 from 0.567 to 0.627. That gain is post-hoc and not yet significant,
   so the human-annotated evaluation is pending **[PENDING: human pilot]**.

**Release.** We release the code, the claim schema, the annotation guideline and the dated evidence
snapshots. The system is framed as a screening tool that produces risk flags for human review.

---

## 1 Introduction

**Why it matters.** Corporate climate claims are now part of mandatory disclosure in several
jurisdictions.

- Since FY 2022-23, the Securities and Exchange Board of India (SEBI) has required the top 1,000 listed
  companies to file a BRSR. Its Principle 6 contains tables of Scope 1 and Scope 2 emissions, energy use
  and intensities, alongside free-text descriptions of targets and initiatives.
- This creates an unusual opportunity: many claims a company makes ("we reduced our emission intensity by
  12%", "we are on track for our 2030 target") can be tested against numbers the same company files in
  the same document.
- It also creates a scale problem. Each report runs to dozens of pages, the tables are laid out
  inconsistently, and investors, regulators and civil society cannot read them all.

**Why a plain LLM is not enough.** Large language models (LLMs) can read reports at scale, but three
problems make naive use unsafe for this task:

1. **Unfaithful verdicts.** A model asked whether a claim is supported may answer from the claim's own
   wording, from restatements of the claim elsewhere in the report, or from its training-data impression of
   the company.
2. **Unreliable arithmetic.** Whether a company is on track for a reduction target is a computation:
   compound annual rates and a trend projection. LLMs are known to be unreliable at multi-step arithmetic,
   and their errors arrive in perfectly formatted output.
3. **Asymmetric costs.** A false accusation of greenwashing against a named company is far more harmful
   than a missed one, so an audit tool must prefer abstention to a confident wrong *Contradicted*.

**What we build.** A six-stage system designed around these failure modes (Figure 1):

1. Ingestion that rebuilds BRSR tables cell by cell from PDF glyphs, and normalises Indian units and fiscal
   years.
2. Claim detection and schema-constrained extraction, with every span checked against the source.
3. A calibrated vagueness score.
4. Evidence retrieval with supporting and refuting queries. A leakage rule excludes the claim's own chunk
   and every restatement of it, and registry and news evidence is dated.
5. Verification by an LLM judge that receives target progress as computed facts from a deterministic
   checker.
6. Layered hallucination controls: an evidence-ID whitelist, verbatim quotes, entailment checking of each
   rationale sentence, and self-consistency. Each can be switched off, so its effect can be measured.

**Research questions.**

- **RQ1:** Which retrieval configuration finds climate evidence in reports best?
- **RQ2:** Does external evidence (registries, news) improve verdicts over the report alone or no retrieval?
- **RQ3:** Does deterministic numeric checking beat LLM arithmetic on target-progress questions?
- **RQ4:** Do the hallucination controls improve the faithfulness of verdicts, and at what cost in
  coverage?

**Contributions.**

1. A BRSR claim-audit pipeline with a structured claim schema and a four-way verdict taxonomy that
   separates *Vague* from *Unverifiable*.
2. A 63-report, 35-company BRSR corpus with dated registry snapshots (SBTi, Net Zero Tracker, Climate
   TRACE), an annotation guideline with worked examples, and an annotated claim set **[PENDING: size, κ]**.
3. A controlled comparison of LLM and deterministic target-progress computation across model sizes (RQ3).
4. An offline ablation of hallucination controls in which every configuration is applied to the same judge
   outputs, so differences are due to the controls alone (RQ4).

---

## 2 Related Work

**Climate NLP and disclosure analysis.**

- ClimateBERT (Webersinke et al., 2022) adapted language models to climate text and underlies classifiers
  for climate-related disclosures. Bingler et al. (2022) used it to show that voluntary climate disclosures
  are often "cheap talk".
- Stammbach et al. (2023) introduced environmental-claim detection as a task, with an expert-annotated
  dataset.
- Schimanski et al. (2023) classified net-zero and reduction targets and extracted their properties
  (ClimateBERT-NetZero).
- We use these classifiers as stage components and evaluate on their datasets. Our contribution is what
  happens after detection: structuring, evidence gathering, and verification.

**Question answering over sustainability reports.**

- ChatReport (Ni et al., 2023) analyses sustainability reports with retrieval-augmented LLMs against the
  TCFD recommendations. ChatClimate (Vaghefi et al., 2023) grounds answers in IPCC reports.
- ClimRetrieve (Schimanski et al., 2024) provides expert relevance labels for retrieving climate
  information from corporate reports. We use it for RQ1.
- These systems answer questions about a report. We instead adjudicate the report's own claims, which
  requires counter-evidence and abstention.

**Greenwashing detection.**

- Greenwashing has been characterised in management research as selective disclosure and symbolic
  communication (Delmas and Burbano, 2011; Lyon and Maxwell, 2011).
- Computational work has framed it as classification of communications or as claim verification against
  external evidence.
- EmeraldMind (Kaoukis et al., 2026) and its EmeraldData benchmark pair corporate claims with greenwashing labels and a knowledge
  graph of evidence. Its evidence store is not public, so our
  EmeraldData numbers use our own evidence.
- Unlike prior work, we focus on mandatory, table-backed disclosures, where many claims can be checked
  numerically against the company's own filings.

**Fact verification.**

- FEVER-style verification classifies claims as supported, refuted or not-enough-information against
  retrieved evidence. CLIMATE-FEVER (Diggelmann et al., 2020) adapts this to climate claims with Wikipedia
  evidence. We use it as a sanity check of the verifier.
- Our verdict taxonomy adds *Vague*: claims that cannot be checked because of how they are worded, not for
  lack of evidence. Corporate claims often fall in this class.

**Faithfulness and hallucination control in RAG.**

- Retrieval-augmented generation (Lewis et al., 2020) reduces but does not remove unsupported generations
  (Ji et al., 2023, survey).
- Each of our controls draws on an established method:
  - entailment-based attribution checking with NLI models (Honovich et al., 2022, TRUE);
  - self-consistency across samples (Wang et al., 2023);
  - delegating computation to code, as in program-aided reasoning (Gao et al., 2023, PAL; Chen et al., 2023,
    Program of Thoughts).
- We combine these in one switchable configuration and measure each control's marginal effect on the same
  judge outputs. We report its effect on accusation precision, the error that matters most for an audit
  tool.

**Retrieval.**

- We use hybrid lexical and dense retrieval with reciprocal rank fusion (Cormack et al., 2009) and
  multilingual BGE-M3 embeddings (Chen et al., 2024), followed by a cross-encoder reranker.
- These are standard components. RQ1 measures their value on climate disclosures specifically.
