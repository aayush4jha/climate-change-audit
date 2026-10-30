# Presentation Guide: Climate Claim Audit

*Prepared 2026-10-29. All numbers below are the current results in `rag_app/results/`, the same ones the pages show.*

**Plan for about 15 minutes plus questions:** 9 minutes on the research page, 4 minutes of live demo, 2 minutes on the ask.

---

## 1. Before the meeting

The demo runs from your laptop, so start the server 15 minutes early and open three tabs in this order.

- [ ] Laptop plugged in, lid open, sleep turned off (the server stops if the Mac sleeps)
- [ ] Server running: open http://127.0.0.1:8765/research.html. If it doesn't load, run in Terminal:
  ```
  cd ~/Desktop/AIFS-project/rag_app && .venv/bin/python -m uvicorn server:app --port 8765
  ```
- [ ] **Tab 1:** http://127.0.0.1:8765/research.html (the presentation)
- [ ] **Tab 2:** http://127.0.0.1:8765/audit.html (the live demo)
- [ ] **Tab 3:** http://127.0.0.1:8765/annotate.html (the request for annotators)
- [ ] Chrome at 100% zoom. Press **Present** on Tab 1 only when you start talking
- [ ] Connect to Wi-Fi: the pages work offline, but their styling loads from a CDN
- [ ] Backup: take full-page screenshots of Tab 1 and Tab 2 the evening before, in case the laptop or projector fails
- [ ] Have the paper drafts in `paper/` open in an editor in case your sir asks to read a section

| Page | What it is for | Time |
|---|---|---|
| research.html | The talk: problem, system, results, limits | 9 min |
| audit.html | Live proof: real claims, real evidence, real verdicts | 4 min |
| annotate.html | The ask: people to label the human test set | 2 min |

---

## 2. The story in one minute

Open with this, almost word for word:

> "Since FY 2022-23, SEBI requires India's top 1,000 listed companies to file a BRSR report. Each report puts emissions tables next to free-text climate claims, so many claims can be checked against the company's own numbers, but nobody has time to read them all. We built a system that pulls every climate claim out of these reports, gathers evidence for and against it, checks the arithmetic in Python instead of trusting the LLM, and flags claims for human review. We ran it on 63 reports from 35 companies."

Then land three messages. Everything else in the talk supports one of these:

1. **An LLM alone is not safe for this.** A small model gets target-progress arithmetic right only half the time (0.50), and its wrong answers look exactly like right ones. That's why our arithmetic is done in Python.
2. **The safety controls make accusations trustworthy.** On CLIMATE-FEVER, a "Contradicted" verdict is right 81% of the time with the controls on, against 66% without. On BRSR, the judge without controls made 3 accusations, all wrong; with controls it made none. We would rather say "Unverifiable" than wrongly accuse a named company.
3. **We found our own errors and fixed them.** Error analysis showed two thirds of mistakes came from one stage (vagueness). Rules taken from our own guideline raised accuracy from 0.753 to 0.788. We say plainly that this is not yet significant and needs human labels.

Use one phrase throughout: the output is **risk flags for human review, not a finding of greenwashing**.

---

## 3. Walking through the presentation page

The research page has 10 sections. Press **Present**, then move with the → and ← keys. Every number is read live from the results files, so it always matches the paper. Hover over any bar to see its exact value.

1. **Title (30 s).** Point at the four tiles: 64 reports, 34 companies, 668 claims, 57 of 57 verified. Say: "Everything you see is live output of the system on real BRSR reports."
2. **Problem (1 min).** Read the bold headline. Walk through the three cards: unfaithful verdicts, unreliable arithmetic, asymmetric costs. Then point at the four verdict cards and stress that *Vague* ("can't be checked at all") is different from *Unverifiable* ("checkable, but no evidence either way").
3. **System (1.5 min).** Go through the six stages. For each, read its "Guards against" line, because that's the design logic: every stage exists to stop one failure. End on the four hallucination controls in the box below.
4. **RQ1 Retrieval (1 min).** "Hybrid search with reranking beats keyword search by 0.13 nDCG, which is significant. Dense embeddings do most of the work, and the reranker matters because the judge only sees the top few items."
5. **RQ2 External evidence (1 min).** Be honest: registry evidence did not improve scores on EmeraldData. Give the two reasons on the page: the zero-shot model may be recalling famous companies from its training data, and this benchmark has no numeric claims, which are what we target.
6. **RQ3 Numeric checking (1.5 min). Your strongest slide.** Point at the three tiles: Python 1.00, large model 0.975, small model 0.500. Then the chart: the orange bars almost vanish on "Required annual rate" and "Projected change". Say: "Every one of those wrong answers was perfectly valid JSON. Nothing downstream would catch it. Python removes that risk entirely."
7. **RQ4 Controls (1 min).** Left chart: Contradicted precision rises from 0.66 to 0.81 with controls on. "We give up some coverage to make every accusation more reliable, which is the right trade for an audit tool." The EmeraldData chart has small counts, so call it directional only.
8. **Stage benchmarks (30 s).** Don't read the table aloud. Say each stage is tested on its own public benchmark, and explain the yellow *silver* tag: labels written by an LLM, not people.
9. **BRSR end to end (2 min).** The verdict bar: most claims come out Vague or Unverifiable and almost none are accused, which is the system being cautious. Then the error-analysis chart: 24 of 36 errors came from the vagueness flag. Then the before/after table. End with the line under it: 12 fixed, 7 broken, not yet significant.
10. **Limitations (1 min).** Read the left card quickly. Spend your time on the right card, Next steps: it's your bridge to the ask.

---

## 4. Live demo: the audit explorer

Demo one company, **Tata Consultancy Services (TCS)**. In four minutes it shows all three behaviours that matter: a correct Supported verdict, a control demoting a weak verdict, and an accusation flagged for review. Click "Open the audit explorer" at the end of the BRSR section, or switch to Tab 2.

1. **The ranking (30 s).** "32 companies, ranked for review, not rated. Risk combines vagueness, conflicts with evidence, unverifiable share and cross-year changes." Point at the yellow banner: risk flags for human review.
2. **Open TCS.** Point at its counts: 35 claims, 18 Unverifiable, 14 Vague, 2 Supported, 1 Contradicted. "Most claims can't be decided from evidence, and the system says so instead of guessing."
3. **Supported, done right.** Expand *"RE consumption … has increased from 55.2% in FY 2022-23 to 74% in FY 2023-24"*. Show the rationale: the judge took the renewable and total energy figures from the BRSR energy table, and the shares come out at 55.2% and 74%. "The evidence is the company's own reported table, not its marketing text." Click the **p.24** link to open the PDF at that page.
4. **A control at work.** Expand *"The renewable energy procurement has resulted in an increase in renewable energy use to 55.2%"*. The grey line under it says the judge said Supported but the verdict was demoted. "The judge wanted to say yes. The NLI control blocked it, because one sentence of its reasoning wasn't backed by the cited text. We prefer an honest 'Unverifiable' to an unproven 'Supported'."
5. **An accusation, for review.** Expand *"TCS has taken up the target to reduce its absolute Scope 1 and Scope 2 carbon footprint by 70% by 2025"* (Contradicted). Show the two cited sources: the report's own page 6 ties 70% to a 2016 baseline and net zero by 2030, and the SBTi registry lists 90% by FY2030. Point at the numeric-check box: insufficient data, because no baseline is stated. Say: "This isn't proof of greenwashing. It's a flag that the report describes this target inconsistently, and every source is cited so a person can check it in a minute."
6. **One Vague claim (optional).** *"Commitment to Science Based Targets initiative (SBTi)"* has nothing measurable to check, so it's Vague, not Unverifiable.

If asked for a second company: **Titan** ("177.68 lakh units of renewable energy used", confirmed exactly by the energy table) or **UltraTech** (targets confirmed by both the report and the SBTi registry).

---

## 5. The annotation tool and the ask

This is where you ask for help, so keep it short and concrete. Switch to Tab 3.

1. Type any initials (e.g. TEST) and pick **pilot_v1**: 50 claims from 31 companies.
2. Show one claim. Annotators follow the guideline's four steps: is it a climate claim, are the extracted fields right, is it vague, and what's the verdict from the evidence shown.
3. Point out that the pipeline's own verdict is **hidden**, so annotators can't be anchored by it. Labels save as they go, to a separate file per person.
4. Click **Guideline** in the top bar to show that the rules are written down, with worked examples.

Then make the ask:

> "Our BRSR results currently rest on labels written by an LLM following our guideline. For the paper we need two people to label these 50 claims independently. That takes about two to three hours each. The tool computes their agreement (Cohen's kappa, target 0.6 or higher) automatically, and then we rescore every result against human labels."

If your sir agrees, send each annotator their own link, with XX replaced by their initials:
`http://127.0.0.1:8765/annotate.html?batch=pilot_v1&annotator=XX`
The server runs on your laptop, so annotators need your laptop or the same network.

After the demo, delete the test labels you made: `rag_app/data/annotation/pilot_v1_TEST.csv`.

---

## 6. Numbers cheat sheet

| Result | Number | Note |
|---|---|---|
| Corpus | 63 BRSR reports, 35 companies, 668 claims | 57 reports have claims; 32 companies ranked |
| Corpus verdicts | Unverifiable 322 · Vague 308 · Supported 36 · Contradicted 2 | final pipeline |
| RQ1 retrieval, nDCG@10 | BM25 0.223 → hybrid + rerank **0.355** | ClimRetrieve, 99 tasks; p = 0.001 vs BM25 |
| RQ2 EmeraldData, macro-F1 | zero-shot 0.681 · registry 0.582 · registry, no controls 0.619 | none significant |
| RQ3 status accuracy | Python 1.00 · 120B model **0.975** · small model **0.500** | 80 problems; small model's projections never within 1% |
| RQ4 CLIMATE-FEVER | Contradicted precision **0.66 → 0.81** | 29 → 16 accusations |
| RQ4 EmeraldData | accusation precision 0.29 → 0.50 (with self-consistency) | 4–7 accusations, directional |
| RQ4 BRSR | no controls: 3 accusations, all wrong · controls on: 0 accusations | accuracy 0.651 → 0.788 |
| Claim detection | F1 0.756 | environmental_claims test set |
| Claim type | macro-F1 0.893 | netzero_reduction |
| Vagueness model | F1 0.789 | held-out companies, silver labels |
| Claim extraction | precision 0.973 | silver |
| Emissions extraction | Scope 1+2 recovered for 47 / 63 reports | before the OCR reprocessing |
| BRSR verdict quality | macro-F1 **0.567 → 0.627**, accuracy **0.753 → 0.788** | silver gold, n = 146; 12 fixed, 7 broken, p = 0.36 |
| Error analysis | 24 of 36 errors from the vagueness flag | silver |
| Ranking stability | Kendall τ 0.69 (5th percentile 0.32) | 1,000 random weightings |

---

## 7. Likely questions and answers

**"How do you know the verdicts are right?"**
Today, against 146 claims labelled by an LLM following our written guideline: accuracy 0.788. That's why we're asking for two human annotators. The tool and the guideline are ready, and every result will be rescored against human labels.

**"Why not just use GPT or a bigger model for everything?"**
RQ3 answers this. Even the 120B model ran out of tokens on 2 of 80 problems, and a small model is right only half the time while producing valid-looking output. Python is exact and instant, so the LLM only judges evidence, never computes.

**"Why do so few claims get a verdict? Isn't the system just saying 'don't know'?"**
Yes, on purpose. Most BRSR climate statements are either too vague to check or have no independent evidence. A false accusation against a named company is the costly error, so the system abstains rather than guesses. On BRSR without controls, all 3 accusations it made were wrong.

**"Isn't fixing errors you found on the test set cheating?"**
It would be if we reported it as a final result. We don't: the paper calls the fixes post-hoc, shows they also hold on companies the model never trained on (accuracy 0.743 → 0.790), and states the gain is not significant (p = 0.36). The human pilot is the real test, run on the frozen system.

**"What's the difference between Vague and Unverifiable?"**
Vague means no evidence could ever check it ("committed to sustainability"). Unverifiable means it's checkable, but we found no evidence either way ("EV taxis introduced at our campuses").

**"Why did external evidence not help on EmeraldData?"**
Two reasons: the companies are famous multinationals, so the zero-shot model may recall them from training, and the benchmark has no numeric claims. Our system is built for numeric disclosure claims, which is why the BRSR evaluation is the main one.

**"What's new compared with prior work?"**
Prior work detects or classifies climate claims, or answers questions about reports. We adjudicate a report's own claims against its own tables and public registries, with Python arithmetic and measurable controls, on India's mandatory BRSR filings.

**"Could this be used to publicly rank companies?"**
No, and we say so on every page: it produces flags for human review. Each flag cites its exact page and quote so it can be checked, and the ranking shifts when the weights change (τ 0.69), so it's not a rating.

**"What would you do with more time?"**
Human labels first, then a second judge model run locally, better table parsing for the remaining reports, and a larger news collection (GDELT kept rate-limiting us).

---

## 8. How to present the limitations

Say them before you're asked. It reads as rigour, not weakness. One sentence each:

- **Silver labels:** "Our BRSR evaluation uses labels written by an LLM following our guideline; human labels are the next step."
- **Not yet significant:** "The error-analysis fixes are a direction, not a proven gain: 12 claims fixed, 7 broken, p = 0.36."
- **Coverage:** "The numeric checker is exact, but only where emissions tables parse: 47 of 63 reports. We've added OCR for the 4 scanned ones."
- **Registries are partial:** "SBTi covers 11 of our 35 companies and Net Zero Tracker 26, and absence from a registry is never counted against a company."
- **News is thin:** "GDELT rate limits kept news coverage small, and a headline alone can never produce an accusation."
- **One judge model:** "All verdicts come from one model, Nemotron-3.5 Super; RQ3 shows model size matters a lot."

Avoid: "accuracy is 79%" without "on silver labels"; calling any company a greenwasher; "the model understands" (say "the judge cites").

---

## 9. If something goes wrong

| Problem | What to do |
|---|---|
| Page won't load | Run the server command from section 1; wait about 30 seconds for it to start |
| Port 8765 already in use | Use another port: `.venv/bin/python -m uvicorn server:app --port 8766`, then open the same pages on 8766 |
| Charts or styling missing | The CDN didn't load: check Wi-Fi, then reload |
| A number on the page differs from this guide | The page is live; trust the page and say it's updated from the latest run |
| The PDF link doesn't open | Say the evidence ID shows the page number, and move on |
| The projector fails | Use the backup screenshots from section 1 |
| You're running short of time | Skip RQ1 and the stage table; never skip RQ3, the demo or the ask |

---

## 10. Closing and the asks

End on the next steps, not on a thank-you slide. Say:

> "The system works end to end on real BRSR reports, three of the four research questions have clear results, and the paper draft is written. What it needs now is human labels."

Then make the asks, in order of importance:

1. **Two annotators** for the 50-claim pilot, about 2–3 hours each.
2. **Feedback on the target venue** for the workshop paper.
3. **Any contact for BRSR XBRL data**, to validate our table extraction against official numbers.

After the meeting, write down anything your sir questioned or asked to change, and we'll update the paper and the pages.
