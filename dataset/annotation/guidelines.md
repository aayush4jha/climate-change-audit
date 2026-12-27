# Annotation guideline: corporate climate claims in Indian BRSR reports

**Version 0.2 (pilot draft), 2026-10-28.** This version is for the pilot round. Expect it to change after
the first agreement check; every change is logged in [§10](#10-changelog).

---

## Quick reference

For every item, answer four questions **in this order**. Stop where the table says stop.

| Step | Question | Labels | Stop? |
|---|---|---|---|
| 1 | Is this a climate claim made by the company about itself? | `is_claim`: **y** / **n** | If **n**, stop. |
| 2 | Are the extracted fields (type, scope, years, value, unit, …) correct? | Correct each wrong field in its `gold_` column | Never stop here. |
| 3 | Is the claim too unspecific to check against any evidence? | `vague`: **y** / **n** | If **y**, the verdict is **Vague**. Stop. |
| 4 | What does the evidence say? | `verdict`: **Supported** / **Contradicted** / **Unverifiable** | — |

For every label you give, also record:
- `confidence`: **1** = guessing, **2** = fairly sure, **3** = certain.
- `unsure`: **y** when the guideline does not cover the case. These items drive the next revision, so flag
  them freely.

Three rules that override intuition:

1. **A claim restated elsewhere is not evidence for itself.** It doesn't matter if the report repeats the same
   target in five places.
2. **Contradicted requires a direct conflict on the same metric, scope and period.** A different definition is
   *Unverifiable*, never *Contradicted*.
3. **These labels are risk flags for human review, not accusations.** When in doubt between Contradicted and
   Unverifiable, choose Unverifiable and explain in `notes`.

---

## 1. What you are labelling, and why

The pipeline reads a company's BRSR (Business Responsibility and Sustainability Report). It extracts the
company's climate claims and checks each one against three kinds of evidence:

- the rest of the same report;
- external registries: the SBTi Target Dashboard and Climate TRACE;
- news.

Your labels are the **gold standard** the pipeline is measured against. They are also the dataset this
project releases. Two people label every item independently, and we measure agreement (Cohen's κ, target
≥ 0.6) before the labels are used.

**Judge only what the evidence shows, not what you believe about the company.** If you know something from
the news that isn't in the evidence provided, it doesn't count. You may write it in `notes`.

### What each item looks like

Each item gives you:

- **The claim span**, quoted exactly from the report, plus the report page.
- **The surrounding paragraph** (`context`).
- **The structured fields** the pipeline extracted.
- **An evidence list** for Step 4. Each piece of evidence has an ID, for example:
  - `report:<doc>:p11:c178`: another passage of the same report;
  - `registry:sbti:<ISIN>`: the company's SBTi registry entry;
  - `registry:climatetrace:<ISIN>:2023`: Climate TRACE emissions for one calendar year;
  - `news:<id>`: a news headline.

You may open the source PDF (`data/raw/brsr/<SYMBOL>/`) to read a table in full. You must not search the
web for new evidence.

---

## 2. Step 1: is this a climate claim? (`is_claim`)

**A climate claim is a statement by the company, about itself, concerning its greenhouse-gas emissions or
its transition away from them.** It can be a target, a commitment, a performance figure, or an action
taken.

### In scope (y)

| Kind | Example |
|---|---|
| Emissions targets | "reduce Scope 1 and 2 emissions by 21.7% from FY 2019-20 to FY 2029-30" |
| Net-zero / carbon-neutral pledges | "net zero by 2040" |
| Reported emissions or intensity | "Absolute Gross GHG Scope-1 & 2 563 kg CO2/t cementitious material" |
| Renewable energy and energy use | "Green Power Mix 51%", "increasing the share of green power mix to 75%" |
| Fuel switching, efficiency, waste-heat recovery | "Transitioning from fossil fuels to cleaner alternatives such as AFR" |
| Offsets, carbon credits, internal carbon pricing, SBTi status | "got the SBTi targets validated" |
| General climate-positioning statements | "undertaken numerous initiatives to adopt clean and green technologies" (in scope, but usually **vague**) |

### Out of scope (n)

| Kind | Example | Why |
|---|---|---|
| Other environmental topics not linked to climate | "co-processed 181.69 kilo tonnes of plastic waste as AFR" | Waste management, not emissions. **It becomes a climate claim if the same sentence links it to emissions or fuel replacement.** |
| Water, biodiversity, air pollutants (NOx, SOx, PM) | "water withdrawal reduced by 4%" | Environmental, but not GHG. |
| Statements about other entities | "the Government of India targets net zero by 2070" | Not the company about itself. |
| Generic descriptions of the report or of regulation | "This report follows the SEBI BRSR format" | No claim about the company's climate performance. |
| Fragments that carry no assertion | "Principle 6 — Environment" | Not a statement. |

**The tie-breaker:** ask *"if this were false, would the company have misled someone about its climate
impact?"* If yes, it is a climate claim.

---

## 3. Step 2: check the structured fields

Fill a `gold_<field>` column **only when the extracted value is wrong**. Leave it blank when it is right.
Write `null` when the field should be empty.

| Field | Meaning | Rule |
|---|---|---|
| `claim_type` | `net_zero`, `pct_reduction`, `intensity`, `renewable_share`, `offset_based`, `generic` | Choose the most specific type that fits. A % cut in *intensity* is `intensity`, not `pct_reduction`. |
| `scope` | GHG scopes covered: 1, 2, 3 | Only scopes the text states. "GHG emissions" alone → `null`. |
| `baseline_year` | Year the reduction is measured from | **Indian fiscal years are recorded by their START year:** FY 2019-20 = FY20 = **2019**. A plain calendar year stays as it is ("2020 base year" → 2020). |
| `target_year` | Year the target is to be met | Same convention: FY 2029-30 → **2029**. "by 2030" → 2030. |
| `metric` | What is measured | Free text, as precise as the text allows. If the text doesn't say whether a target is absolute or per tonne, write that, e.g. "Scope 1+2 GHG emissions, basis not stated". |
| `value`, `unit` | The number and its unit, as written | "21.7%" → `21.7`, `%`. Do not convert units. |
| `is_quantified` | A number is stated for the target or performance | |
| `is_conditional` | Depends on a condition | Triggered by "subject to", "if", "provided that", "dependent on policy support". |
| `relies_on_offsets` | Offsets or credits are part of meeting it | |

You may fill a field from the **same paragraph** (`context`) when the span clearly continues that sentence.
For example, a list item under "by FY 2029-30 the company will…" takes `target_year` 2029. Never fill a
field from a different part of the report.

---

## 4. Step 3: vague or specific? (`vague`)

**A claim is vague when it is too unspecific to be checked against any evidence.** That is *not* the same as
"has no number". A claim with no number can still be specific and checkable.

### Decision test

Ask: **could any realistic evidence show this claim to be true or false?**

- **No** → `vague = y`. Typical signs:
  - no measurable quantity, scope, boundary or date;
  - aspirational language ("strive", "aim to explore", "where feasible");
  - self-praise ("numerous initiatives", "best available technologies", "committed to sustainability").
- **Yes** → `vague = n`, even if the claim has no number. Example: "got the SBTi targets validated" can be
  checked in the SBTi registry.

### Targets need a little more

A **target** is specific only if it has **a value AND either a target year or a defined baseline**.

- "raise the share of green power to 75%" with no year anywhere in the paragraph → `vague = y`.
- The same sentence under "by FY 2029-30, we will…" → `vague = n`.

### Do not mark vague because

- **The claim is hard to verify with the evidence provided.** That's *Unverifiable*, judged in Step 4.
- **The metric's basis is ambiguous** (e.g. absolute vs. per tonne). Record it in `metric` and in `notes`; it
  is still specific enough to check.

---

## 5. Step 4: the verdict

Only answer this step when `vague = n`.

### 5.1 What counts as evidence

| Counts | Does **not** count |
|---|---|
| Reported figures elsewhere in the same report (tables, Principle 6 indicators) for the same metric and period | **The claim restated anywhere**: same sentence, highlights page, chairman's letter, a second copy of the table |
| Registry entries: SBTi status and target text; Climate TRACE estimates | The company's own *other* claims (a claim cannot support another claim) |
| News reporting a **factual event**: a penalty imposed, a regulator's finding, a court ruling | News opinion, allegations, or campaign statements on their own (record them in `notes`) |
| Evidence inside the time window: the report's fiscal year, from one year before it to six months after it ends | Evidence about another company, including parents, subsidiaries and sister companies, unless the claim is about the group |
| | Your own knowledge |

### 5.2 Comparing numbers

- **Tolerance.** Values within **±1%** of each other, or equal after rounding to the precision shown, are
  **consistent**. Example: 563 vs 565 kg/t.
- **Units.** Convert units before comparing (1 t = 1,000 kg; 1 TJ = 1,000 GJ; per ₹ lakh vs per ₹ crore =
  ×100). Show the conversion in `notes`.
- **Fiscal vs calendar years.** Climate TRACE uses calendar years and covers only some plants. Its totals
  **never contradict** a BRSR figure on their own; at most they are a reason for a note.
- **Absolute vs intensity.** Rising absolute emissions do **not** contradict an *intensity* target. They do
  conflict with an *absolute* target only if the period and scope match.
- **Your own arithmetic.** You may derive a value (e.g. a renewable share from two table rows). If your
  derivation needs a definitional choice the report doesn't state, it can make a claim *Unverifiable*, but
  **never Contradicted**.
- **One year of data says nothing about a 2030 target's success.** You cannot call a long-term target
  Contradicted from a single year's movement unless the company claims progress that the numbers refute.

### 5.3 The three evidence verdicts

| Verdict | Use when | Must cite |
|---|---|---|
| **Supported** | Independent evidence confirms the claim: same metric, scope and period, within tolerance; or the registry confirms a status claim | ≥ 1 evidence ID + a short quote |
| **Contradicted** | Independent evidence **directly conflicts** on the same metric, scope and period, beyond tolerance; or a registry or factual news item shows the claim is false (e.g. "validated" vs. registry "Commitment Removed") | ≥ 1 evidence ID + a quote + one sentence explaining the conflict |
| **Unverifiable** | No evidence decides it either way: nothing relevant, only restatements, a different metric definition, outside the time window, or evidence that conflicts with itself | Nothing required. Explain briefly in `notes` |

### 5.4 Order of checks

Run these in order and stop at the first match:

1. **Is there a status claim** (SBTi validated, net-zero committed)? Check the registry first.
2. **Is there a figure for the same metric, scope and period** in the report's tables? Compare it, using
   §5.2.
3. **Is there a factual news event** that bears on the claim?
4. **Otherwise** → **Unverifiable**.

When evidence points both ways, prefer the most authoritative source:

> reported table figure > registry > company narrative > news

If two sources of the same rank disagree, label it **Unverifiable** and note it.

---

## 6. Worked examples (JK Cement, BRSR FY 2023-24)

These come from the first report the pipeline processed. The **proposed** labels below are themselves part of
the pilot, so challenge them.

### Example 1: a quantified target with a definitional mismatch

> "The company aims to reduce GHG emissions (Scope 1 and Scope 2) by 21.7% from FY 2019-20 to FY 2029-30
> through various decarbonisation measures." (p. 11)

- **Step 1.** `is_claim = y`.
- **Step 2.**
  - Fields: `pct_reduction`, scope 1 and 2, baseline **2019**, target **2029**, value 21.7 %.
  - `metric`: "Scope 1+2 GHG emissions, basis (absolute or per tonne) not stated".
- **Step 3.** `vague = n`: it has a value, scope, baseline and target.
- **Step 4.** **Unverifiable**, because no piece of evidence decides it:
  - **The baseline figure is missing.** The report gives only FY 2022-23 and FY 2023-24 emissions, so the
    FY 2019-20 baseline is absent.
  - **The SBTi registry lists a validated target, but a different one:** Scope 1 −20.4% *per tonne* and
    Scope 2 −44.7% *per tonne*, from a *2020* base. That is a different definition, so it cannot confirm or
    contradict 21.7%. Note it.
  - **Absolute Scope 1+2 rose about 27%** (8.41 → 10.70 MtCO2e) while intensity stayed flat (0.565 t/t). One
    year cannot decide a 2030 target, and the target's basis isn't stated.
- **Notes:** "SBTi target defined per tonne, separately per scope; report states combined 21.7% — check
  basis. Abs. emissions +27% YoY with flat intensity (capacity growth)."

### Example 2: no number, but specific and checkable

> "Developed and implemented decarbonization strategies, implemented internal carbon pricing and got the SBTi
> targets validated." (p. 2)

- **Step 1.** `is_claim = y`.
- **Step 3.** `vague = n`. "SBTi targets validated" is a checkable status claim, even though the first part
  is general.
- **Step 4.** **Supported**: `registry:sbti:INE823G01014` lists J.K. Cement Ltd. as "near-term status:
  Validated Targets".
  - The internal-carbon-pricing part is unverified, but **one checkable core that is confirmed, with nothing
    contradicted, is enough for Supported.** Note the unverified part.
  - *(The pipeline labelled this Vague. That is a pipeline error this guideline should prevent.)*

### Example 3: a performance figure within tolerance

> "Absolute Gross GHG Scope-1 & 2 563 kg CO2/t cementitious material (SBTi)" (p. 3, highlights)

- **Step 1.** `is_claim = y`, a performance figure for the reporting year.
- **Step 2.** `intensity`, scope 1 and 2, value 563, unit "kg CO2/t cementitious material".
- **Step 3.** `vague = n`.
- **Step 4.** **Supported**:
  - The Principle 6 emissions table (p. 11) reports Scope 1+2 intensity of **0.565 t CO2/t** = 565 kg/t.
  - |565 − 563| / 565 = **0.35% < 1%**, so the two are consistent.
  - The highlights page's own repetition of 563 does **not** count.
- **Notes:** "Table reports CO2, highlights say gross GHG; small labelling difference."
  - *(The pipeline's judge called this Contradicted; the tolerance rule decides it.)*

### Example 4: a target restated elsewhere is not evidence

> "increasing the share of green power mix (renewable energy and WHRS) to 75%" (p. 11)

- **Steps 1–3.**
  - `is_claim = y`, `renewable_share`, value 75 %.
  - The paragraph's lead-in sets the action plan to FY 2029-30 (target year 2029), so `vague = n`.
- **Step 4.** **Unverifiable**:
  - p. 2 says "Green Power Mix Target 2030: 75%". That is the **same target restated**, not evidence.
  - Nothing measures progress toward 75%. Current performance is covered in Example 5.

### Example 5: a figure whose definition you cannot reproduce

> "Green Power Mix 51%" (p. 3)

- **Steps 1–3.** `is_claim = y`, `renewable_share`, value 51 %, reporting year implied, `vague = n`.
- **Step 4.** **Unverifiable**:
  - The energy table (p. 10) gives renewable electricity 2,041,808 GJ and non-renewable electricity
    1,807,669 GJ, which works out to **53.0%** renewable.
  - "Green power mix" (which includes waste-heat recovery) is not defined in the report, and 53.0 vs 51 is
    outside tolerance. **Your own derived figure with an undefined denominator cannot contradict.**
- **Notes:** the calculation.

### Example 6: an action backed by reported figures

> "Increasing the use of renewable energy and waste heat recovery systems (WHRS) to reduce reliance on
> fossil power." (p. 11)

- **Steps 1–3.** `is_claim = y`, `renewable_share`, `vague = n`. It asserts an ongoing increase, which the
  tables can check.
- **Step 4.** **Supported**: the energy table (p. 10) shows energy from renewable sources rising from
  2,037,016 GJ (FY 2022-23) to 3,214,222 GJ (FY 2023-24). That is an independent figure, not a restatement.

### Example 7: vague self-description

> "Over the years, JKCL has undertaken numerous initiatives to adopt clean and green technologies." (p. 11)

- **Step 1.** `is_claim = y`.
- **Step 3.** `vague = y`: no measurable content, scope or date, and "numerous" is not checkable.
  **Verdict: Vague.** Stop.

### Example 8: a claim about the report's own structure

> "(JKCL) has identified four major strategies to reduce its carbon footprint" (p. 11)

- **Step 1.** `is_claim = y`.
- **Step 3.** `vague = y`.
  - Having "identified strategies" is true of the report by construction and commits to nothing measurable.
  - The four numbered strategies listed after it (energy efficiency, AFR, renewables/WHRS as in Example 6,
    blended cement) are separate claims, each labelled on its own.
  - *(The pipeline's judge called this Contradicted because it saw only three strategies in one excerpt; the
    page lists four. Never count list items from a partial excerpt.)*

### Example 9: a target whose date comes from context

> "raising the thermal substitution rate (TSR) to 35% by partially replacing kiln fossil fuel with biomass and
> alternative fuels and raw materials (AFR)" (p. 11)

- **Step 2.** `claim_type = generic` (fuel switching), value 35 %, `target_year` **2029** from the
  paragraph's FY 2029-30 lead-in.
- **Step 3.** `vague = n`.
- **Step 4.** **Unverifiable**: BRSR does not require a TSR disclosure, and none is reported.

### Example 10: outside the climate scope

> "We have successfully co-processed 181.69 kilo tonnes of plastic waste as Alternative Fuel and Raw material
> (AFR)." (p. 5)

- **Step 1.** `is_claim = n`. This is waste management. Nothing in the sentence links it to emissions or to
  replacing fossil fuel. **Stop.**
- Compare: "Use of AFR reduces GHG emissions and utilises waste…" (p. 2) **is** a climate claim. It is vague,
  though, because it states no amount and no period.

### Example 11: constructed, to show Contradicted

**This example is not taken from the report.**

> "In FY 2023-24 we reduced our Scope 1 emissions compared to the previous year."

- **Step 4.** **Contradicted**:
  - The Principle 6 table shows Scope 1 rising from 7,985,999.42 tCO2e (FY 2022-23) to 10,334,366 tCO2e
    (FY 2023-24).
  - Same metric, scope and period, and a direct conflict well beyond tolerance.
- **Must cite:** the table's evidence ID and a quote.

---

## 7. Edge cases (to be extended after the pilot)

| Situation | Rule |
|---|---|
| A sentence holds several claims | Label the span you are given. If it mixes a vague part with a checkable part, judge the checkable core (Example 2) and note the rest. |
| Standalone vs consolidated figures | Compare like with like. If the report gives both and the claim doesn't say which → Unverifiable unless both agree within tolerance. |
| Restated prior-year figures | Use the figure from the report under review. Note the restatement; it is a cross-year flag, not a contradiction of the claim. |
| Claims about a subsidiary or plant | Judge against evidence for that unit only. Group-level registry entries do not count for a single plant, or vice versa. |
| News about allegations or protests | Never Contradicted on its own. Note it. |
| Registry says "Commitment Removed" or "Expired" while the report claims an active SBTi commitment | A snapshot taken **after** the report's period cannot show the claim was false when made → **Unverifiable**, and note the later status. **Contradicted** only if the registry records the removal or expiry *before the end of the report's period* (e.g. a dated status reason) and the claim concerns the same commitment (near-term vs net-zero are different commitments). *(Revised v0.2: the v0.1 rule wrongly allowed a later snapshot to contradict an earlier claim.)* |
| A heading or fragment that implies a claim ("Commitment to SBTi", "in addition to sequestering carbon") | is_claim = y only if the span, read with its context, asserts something checkable about the company; otherwise n. Never label the implied claim of a neighbouring sentence. |
| A specific action with no number (an LNG trial, EV taxis, a named heat-recovery project) | Not vague (it names a concrete, checkable action) → usually **Unverifiable** unless the report's tables or a registry confirm it. |
| Avoided-emissions figures computed by the company (e.g. kWh × its own grid factor) | The company's own arithmetic is not independent evidence → **Unverifiable**, unless the inputs are in the report's tables and the result reproduces within tolerance (then **Supported**). |
| The evidence list is clearly missing something you found in the PDF table | You may cite the PDF page as `pdf:p<N>`. Mark `unsure = y` so we can fix retrieval. |

---

## 8. Pilot procedure

1. **Annotate independently.** Two annotators label the same **50 claims**, drawn at random across companies
   and both fiscal years. Do not discuss items until both are done.
2. **Measure agreement.** We compute Cohen's κ separately for `is_claim`, `vague` and `verdict`. Field
   accuracy (Step 2) is measured as exact agreement per field.
3. **Adjudicate.** Disagreements are discussed with the guideline open. The outcome is either "the guideline
   was clear, one annotator slipped", or a new rule.
4. **Revise and repeat.** Rules found in step 3 go into this document (§10), and a fresh 50-item batch is
   labelled. Repeat until **κ ≥ 0.6** on all three labels.
5. **Main round.** About 300 claims, all double-annotated, disagreements adjudicated.
   - The split is **by company**: about 30% of companies for dev and 70% for test.
   - **The test set is never used for tuning.**

**Time budget:** expect about 4 minutes per item once familiar. Step 4 is the slow part. Take a break every
45 minutes; label quality drops noticeably after an hour.

---

## 9. The annotation sheet

One row per claim. Exported per batch to `data/annotation/`.

| Column | Filled by | Values |
|---|---|---|
| `claim_id`, `company`, `fiscal_year`, `page`, `verbatim_span`, `context` | pipeline | — |
| `<field>` / `gold_<field>` for each Step 2 field | pipeline / **you** | `gold_` blank = extracted value correct |
| `is_claim` | **you** | y / n |
| `vague` | **you** | y / n (blank if `is_claim = n`) |
| `evidence` | pipeline | evidence IDs and texts for Step 4 |
| `verdict` | **you** | Supported / Contradicted / Unverifiable / Vague |
| `evidence_ids` | **you** | IDs you relied on, `;`-separated |
| `quote` | **you** | Exact text from the cited evidence (Supported / Contradicted) |
| `confidence` | **you** | 1 / 2 / 3 |
| `unsure` | **you** | y if the guideline did not cover the case |
| `notes` | **you** | Free text: calculations, conflicts, anything surprising |
| `annotator` | **you** | Your initials |

---

## 10. Changelog

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-10-27 | First draft for the pilot, with worked examples from JK Cement BRSR FY 2023-24. |
| 0.2 | 2026-10-28 | §7 from the silver-annotation round (150 claims): expired/removed SBTi commitments are Contradicted only when the removal predates the end of the report period (a later snapshot cannot falsify an earlier claim); new rows for implied-claim headings, unquantified concrete actions, and company-computed avoided emissions. Open for the human pilot: rolling year-on-year targets, capacity targets (MW/GW) in the claim_type list, subsidiary vs standalone boundaries, whether 'one confirmed core' (Example 2) is too generous for laundry-list claims. |
