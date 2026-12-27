"""Build the project presentation as a PowerPoint file.

    cd rag_app && .venv/bin/python ../paper/presentation/build_deck.py

Uses the paper's figures (paper/figures/*.png) and writes
paper/presentation/Climate_Claim_Verification_Yash_Ingle_Aayush_Jha_Krishna_Mehra.pptx
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
OUT = HERE / "Climate_Claim_Verification_Yash_Ingle_Aayush_Jha_Krishna_Mehra.pptx"

INK, LIGHT, ALT, CARD = "13232B", "F7F6F1", "ECEEE8", "FDFCF9"
TEAL, TEAL_LT, ORANGE, ORANGE_LT = "0F7A6B", "7FD8C4", "B5471B", "F0A070"
SOFT, MUTED, ON_DARK, ON_DARK_SOFT, BORDER = "45535A", "5E6B70", "EEF1EC", "B9C7C2", "DADFD9"
HEAD, BODY = "Georgia", "Arial"
W, H = 13.333, 7.5
MX = 0.65                                       # side margin, inches

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
_page = [0]


def rgb(h):
    return RGBColor.from_string(h)


def slide(bg=LIGHT):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)
    _page[0] += 1
    return s


def box(s, x, y, w, h, fill=None, line=None, radius=False, line_w=1.0):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = 0.06
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def text(s, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15, space_after=4):
    """paras: str | list of str | list of list of (text, {opts}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def header(s, eyebrow, title, dark=False, title_size=30):
    text(s, MX, 0.42, W - 2 * MX, 0.35, eyebrow.upper(), size=12, bold=True,
         color=TEAL_LT if dark else TEAL)
    text(s, MX, 0.72, W - 2 * MX, 1.2, title, size=title_size, font=HEAD, bold=True,
         color=ON_DARK if dark else INK, spacing=1.05)


def footer(s, dark=False):
    text(s, MX, H - 0.48, 8, 0.3, f"Climate Claim Verification  ·  {_page[0]}", size=10,
         color=ON_DARK_SOFT if dark else MUTED)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def picture(s, name, x, y, w=None, h=None):
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y),
                                width=Inches(w) if w else None, height=Inches(h) if h else None)


def table(s, x, y, col_w, rows, size=13, header_fill=TEAL, header_color="FFFFFF", row_h=0.42,
          fills=None, bold_first_col=True, aligns=None):
    t = s.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y),
                           Inches(sum(col_w)), Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(header_fill if i == 0 else (fills[i] if fills and fills[i] else
                                                                   (CARD if i % 2 else "F2F1EC")))
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = (aligns[j] if aligns else PP_ALIGN.LEFT) if i else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = BODY
            r.font.size = Pt(size)
            r.font.bold = i == 0 or (bold_first_col and j == 0)
            r.font.color.rgb = rgb(header_color if i == 0 else INK)
    return t


def card(s, x, y, w, h, title, body, num=None, accent=TEAL, title_size=20, body_size=15):
    box(s, x, y, w, h, fill=CARD, line=BORDER, radius=True)
    yy = y + 0.25
    if num:
        text(s, x + 0.3, yy, w - 0.6, 0.6, num, size=34, font=HEAD, bold=True, color=accent)
        yy += 0.7
    per_line = (w - 0.6) * 72 / (title_size * 0.56)
    lines = max(1, -(-len(title) // int(per_line)))
    th = lines * title_size * 1.25 / 72
    text(s, x + 0.3, yy, w - 0.6, th, title, size=title_size, bold=True, spacing=1.05)
    text(s, x + 0.3, yy + th + 0.12, w - 0.6, h - (yy - y) - th - 0.3, body, size=body_size, color=SOFT)


# ================================================================== slides
# 1 cover
s = slide(INK)
box(s, 0, 0, 0.18, H, fill=TEAL)
text(s, 1.0, 1.25, 11, 0.4, "AIFS PROJECT  ·  RESEARCH PRESENTATION", size=14, bold=True, color=TEAL_LT)
text(s, 1.0, 1.75, 11.3, 2.4, "Verifying Corporate Climate Claims in Indian Sustainability Reports",
     size=46, font=HEAD, bold=True, color=ON_DARK, spacing=1.0)
text(s, 1.0, 3.95, 11, 0.6, "Evidence retrieval, language models and Python arithmetic", size=22, color=ON_DARK_SOFT)
box(s, 1.0, 4.95, 5.5, 0.03, fill=TEAL_LT)
text(s, 1.0, 5.15, 11.3, 1.4, [
    [("Yash Ingle", {"bold": True, "color": ON_DARK}), ("   U23AI062", {"color": ON_DARK_SOFT})],
    [("Aayush Jha", {"bold": True, "color": ON_DARK}), ("   U23AI032", {"color": ON_DARK_SOFT})],
    [("Krishna Mehra", {"bold": True, "color": ON_DARK}), ("   U23AI064", {"color": ON_DARK_SOFT})],
], size=18, space_after=2)
notes(s, "Open with the one-minute story. Since FY 2022-23, SEBI requires India's top 1,000 listed companies to file a "
         "BRSR. Each report puts emissions tables next to written climate claims, so many claims can be checked against "
         "the company's own numbers, but nobody has time to read them all. We built a system that extracts every climate "
         "claim, gathers evidence for and against it, does the arithmetic in Python instead of trusting the language model, "
         "and tells an analyst which claims need a closer look. We tested it on 63 reports from 35 companies.")

# 2 problem
s = slide()
header(s, "The problem", "BRSR puts emissions tables next to climate claims, but nobody checks one against the other")
cw, gap = 3.85, 0.33
for i, (big, small) in enumerate([("1,000", "largest listed companies must file a BRSR every year (SEBI, since FY 2022-23)"),
                                  ("Principle 6", "tables report Scope 1 and 2 emissions, energy use and intensity"),
                                  ("Dozens", "of pages per report, with tables laid out differently by every company")]):
    x = MX + i * (cw + gap)
    box(s, x, 3.0, cw, 2.9, fill=CARD, line=BORDER, radius=True)
    text(s, x + 0.35, 3.3, cw - 0.7, 0.9, big, size=40, font=HEAD, bold=True, color=TEAL)
    text(s, x + 0.35, 4.25, cw - 0.7, 1.5, small, size=17, color=SOFT)
footer(s)
notes(s, "A sentence like 'we reduced our emission intensity by 12%' can often be tested against numbers the same company "
         "files a few pages later. The opportunity is real, but so is the scale problem.")

# 3 why not a plain LLM
s = slide()
header(s, "Why this is hard", "Three reasons a language model alone is not enough")
for i, (n, t, b, acc) in enumerate([
        ("1", "It trusts repetition", "A claim repeated elsewhere in the report can look like proof of itself.", TEAL),
        ("2", "It makes hidden arithmetic errors", "Checking a target needs growth rates and projections; wrong answers still look correct.", TEAL),
        ("3", "Wrong accusations are costly", "Falsely flagging a named company is worse than missing a case, so the tool must be able to say 'not enough evidence'.", ORANGE)]):
    card(s, MX + i * (cw + gap), 2.55, cw, 3.6, t, b, num=n, accent=acc)
footer(s)
notes(s, "Each of these three problems is handled by one part of the design: evidence that only repeats a claim never "
         "counts; all arithmetic is done in Python; and safety checks block any accusation the evidence cannot support.")

# 4 approach
s = slide(ALT)
header(s, "Our approach", "Check every claim against evidence, compute in Python, and verify the reasoning")
for i, (t, b) in enumerate([("Evidence", "Search the company's own report, three public climate registries and news for supporting and conflicting evidence."),
                            ("Python arithmetic", "Every calculation the verdict depends on is done in Python and given to the model as a fact."),
                            ("Safety checks", "Six checks reject any Supported or Contradicted verdict the cited evidence does not back.")]):
    card(s, MX + i * (cw + gap), 2.45, cw, 2.75, t, b)
box(s, MX, 5.5, W - 2 * MX, 0.95, fill=INK, radius=True)
text(s, MX + 0.4, 5.5, W - 2 * MX - 0.8, 0.95,
     [[("Output: ", {"bold": True, "color": TEAL_LT}),
       ("one of four verdicts per claim, with the evidence and page numbers behind it.", {"color": ON_DARK})]],
     size=19, anchor=MSO_ANCHOR.MIDDLE)
footer(s)
notes(s, "This is the whole idea in one slide. The language model reads and reasons; Python calculates; the safety checks "
         "make sure every verdict can be traced to real evidence.")

# 5 four verdict classes
s = slide()
header(s, "Comment 1  ·  The four verdict classes", "Vague is about the wording; Unverifiable is about the evidence", title_size=28)
rows = [["Verdict", "Rule", "Example", "Meaning for the analyst"],
        ["Supported", "Independent evidence confirms the claim (same metric, scope, period, within 1%)",
         "TCS: renewable share rose from 55.2% to 74%. The report's energy table gives 74.09% and 55.19%.", "Backed by the company's own figures"],
        ["Contradicted", "Independent evidence conflicts with the claim beyond the tolerance",
         "A claimed 15% cut in Scope 1 while the report's own Scope 1 table rises (illustrative)", "Review this claim first"],
        ["Unverifiable", "Specific enough to check, but no independent evidence settles it",
         "“We introduced electric vehicles in our logistics fleet”, with no table, registry or news item", "More evidence needed"],
        ["Vague", "No realistic evidence could show it true or false",
         "“We have undertaken numerous initiatives to reduce our carbon footprint”", "Commits to nothing measurable"]]
table(s, MX, 1.85, [1.75, 3.75, 4.6, 1.93], rows, size=13, row_h=0.72)
steps = [("1", "Could any evidence check it?", "No → Vague"), ("2", "Independent evidence on the same metric?", "No → Unverifiable"),
         ("3", "Does it agree within 1%?", "Yes → Supported, conflict → Contradicted")]
for i, (n, q, a) in enumerate(steps):
    x = MX + i * (cw + gap)
    box(s, x, 5.65, cw, 1.1, fill=INK, radius=True)
    text(s, x + 0.25, 5.72, cw - 0.4, 1.0, [[(f"{n}  ", {"bold": True, "color": TEAL_LT, "size": 18}), (q, {"color": ON_DARK, "bold": True})],
                                           [(a, {"color": ON_DARK_SOFT})]], size=14, space_after=2)
footer(s)
notes(s, "Reviewer comment 1. The three questions at the bottom are asked in order. Vague is decided by the wording alone: "
         "nothing could ever check the claim. Unverifiable means the claim is checkable but the evidence is missing. A "
         "restatement of the claim elsewhere in the report never counts as evidence. A target needs both a value and a year "
         "or baseline to be specific: '75% green power' with no year is Vague. If the evidence uses a different definition, "
         "for example an intensity figure against an absolute target, the verdict is Unverifiable, not Contradicted.")

# 6 QuantX foundation
s = slide()
header(s, "What we built on", "QuantX: our document engine, redrawn from the original design sketch", title_size=28)
picture(s, "quantx_architecture.png", (W - 5.15 * 7.3 / 4.46) / 2, 1.75, h=5.15)
footer(s)
notes(s, "This started as a hand-drawn design for QuantX, our document question-answering engine. On the left, each report "
         "is split into text, images and tables, each with its own parser, and stored in a three-level index: chunks, page "
         "summaries and document summaries, each with a meaning-based FAISS index and a keyword BM25 index. On the right, "
         "a question is split into simpler sub-questions; summary requests go to a Qwen3-4B summariser, everything else "
         "goes through hybrid search, reranking and an answer model. The verification system reuses the reading and search "
         "layers.")

# 7 pipeline + switchable checks
s = slide()
header(s, "Comment 7  ·  The system", "Six stages, and safety checks that can each be switched on or off", title_size=28)
picture(s, "pipeline.png", MX, 1.85, w=W - 2 * MX)
text(s, MX, 4.0, 6.0, 0.4, "The six safety checks", size=18, bold=True)
text(s, MX, 4.45, 6.0, 2.4, ["•  Evidence ID check: cited evidence must exist",
                            "•  Quote check: quotes must appear word for word",
                            "•  Entailment check: each reason must follow from the evidence (NLI)",
                            "•  Repeat check: three runs with shuffled evidence must agree",
                            "•  Independent-evidence check: not only the company's own wording",
                            "•  Arithmetic check: Python recomputes the numbers in a reason"], size=14, color=SOFT, space_after=3)
box(s, 7.05, 4.0, W - MX - 7.05, 2.75, fill=ALT, radius=True)
text(s, 7.35, 4.15, W - MX - 7.65, 2.5, [[("Why switchable?", {"bold": True, "size": 18})],
                                         "•  Measure what each check contributes (RQ4)",
                                         "•  Choose stricter settings when a wrong accusation would be costly",
                                         "•  A failed check changes the verdict to Unverifiable and logs why"], size=15, color=SOFT, space_after=6)
footer(s)
notes(s, "Reviewer comment 7. 'Switchable' means each safety check has an on/off flag in the configuration. That is required "
         "for two reasons. First, research: by turning checks off one at a time on the same model outputs we can measure "
         "exactly what each check contributes. Second, practice: a user can choose stricter settings where a wrong accusation "
         "would be costly, or looser settings when more coverage is wanted.")

# 8 evidence sources
s = slide()
header(s, "Comment 5  ·  Evidence sources", "The report, three public climate registries and news", title_size=28)
rows = [["Source", "What it provides", "Coverage of our 35 companies"],
        ["BRSR report", "Principle 6 tables (emissions, energy) and the report text", "All 35"],
        ["SBTi", "Science-based targets validated by the Science Based Targets initiative, with status", "11"],
        ["Net Zero Tracker", "Net-zero and interim targets, their status and scope coverage", "26"],
        ["Climate TRACE", "Independent plant-level emission estimates", "11"],
        ["GDELT news", "Factual news events in the report's time window", "Varies by company"]]
table(s, MX, 1.85, [2.4, 6.8, 2.83], rows, size=15, row_h=0.6)
text(s, MX, 5.75, W - 2 * MX, 1.0, ["Companies are matched by ISIN, the official security code, so evidence never attaches to the wrong company.",
                                     "Each source is saved as a dated snapshot. Missing from a registry never counts against a company."],
     size=15, color=SOFT)
footer(s)
notes(s, "Reviewer comment 5. The three registries are SBTi, Net Zero Tracker and Climate TRACE; the news comes from GDELT. "
         "Registry and news evidence is added to what the search finds in the report itself. On EmeraldData, registry "
         "evidence made the judge more careful: it left 80% of claims Unverifiable instead of 52%, because a dated registry "
         "record rarely settles a marketing statement. That is why the company's own reported tables are the main evidence.")

# 9 data and annotation
s = slide()
header(s, "Comment 2  ·  Data and annotation", "63 reports, 668 claims, and a 146-claim reference set", title_size=28)
for i, (big, small) in enumerate([("63", "BRSR reports"), ("35", "companies, 10 sectors"), ("668", "climate claims"), ("146", "reference claims")]):
    x, y = MX + (i % 2) * 2.15, 1.85 + (i // 2) * 1.0
    text(s, x, y, 2.05, 0.6, big, size=30, font=HEAD, bold=True, color=TEAL)
    text(s, x, y + 0.55, 2.05, 0.4, small, size=12, color=SOFT)
rows = [["Reference label", "Claims"], ["Unverifiable", "74"], ["Vague", "60"], ["Supported", "12"], ["Contradicted", "0"]]
table(s, MX, 3.95, [2.6, 1.3], rows, size=13, row_h=0.37, aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT])
text(s, MX, 5.95, 4.0, 0.9, "Claim types in the corpus: general 449, net zero 88, renewable share 65, % reduction 36, intensity 25, offsets 5",
     size=12, color=MUTED)
box(s, 5.1, 1.95, W - MX - 5.1, 4.9, fill=ALT, radius=True)
text(s, 5.4, 2.1, W - MX - 5.7, 4.7, [[("How the labels were made", {"bold": True, "size": 18})],
     "•  Written guideline with worked examples; four steps per claim: is it a climate claim, are the fields right, is it vague, what is the verdict (with evidence and an exact quote)",
     "•  150 claims drawn across 25 companies; 146 confirmed as climate claims",
     "•  Labels written by an LLM annotator that applies the guideline step by step",
     "•  Consistency: two independent labelling passes agree on 95.2% of Vague labels (Cohen's κ = 0.90, n = 146)",
     "•  Two human annotators are labelling a 50-claim pilot with a tool that hides the system's verdicts"],
     size=14, color=SOFT, space_after=6)
footer(s)
notes(s, "Reviewer comment 2. Be precise here. The reference labels were written by an LLM annotator following our written "
         "guideline, and the vagueness label was produced twice independently: the two passes agree with kappa 0.90. Human "
         "annotation is in progress on a 50-claim pilot, using our browser tool, which hides the system's verdicts so the "
         "annotators are not influenced. When it is complete we will report human inter-annotator agreement (target kappa at "
         "least 0.6). Extraction quality on the same set: claim precision 0.973, extracted fields 97-99% exact.")

# 10 worked example
s = slide()
header(s, "Comments 4 and 11  ·  Worked example", "One real claim, from extraction to verdict", title_size=28)
picture(s, "workflow.png", 0.95, 1.8, w=11.4)
footer(s)
notes(s, "Reviewer comments 4 and 11. TCS states in its FY 2023-24 BRSR that renewable energy rose from 55.2% to 74% of its "
         "energy use. Step 1: the extractor records a quantified renewable-share claim; vagueness score 0.03, so it is "
         "specific. Step 2: retrieval returns seven items, including the Principle 6 energy table on page 25. Step 3: Python "
         "recomputes the two shares from the table: 1,266,288,297 out of 1,709,182,976 MJ is 74.09%, and 830,543,637 out of "
         "1,505,016,079 is 55.19%, both within 1% of the claim. Step 4: the judge returns Supported with confidence 0.98 and "
         "cites the table. Step 5: all safety checks pass. Step 6: final verdict Supported, with links to pages 24, 25 and 28. "
         "You can also show this live in the audit explorer.")

# 11 RQ1
s = slide()
header(s, "RQ1  ·  Finding evidence", "Hybrid search with reranking finds climate evidence best", title_size=28)
picture(s, "fig_rq1_retrieval.png", MX, 1.85, w=6.9)
box(s, 7.95, 2.0, W - MX - 7.95, 4.6, fill=ALT, radius=True)
text(s, 8.25, 2.2, W - MX - 8.55, 4.3, [[("nDCG@10: 0.223 → 0.355", {"bold": True, "size": 22, "font": HEAD, "color": TEAL})],
     "•  Tested on ClimRetrieve, 99 expert-labelled tasks",
     "•  Best on all four metrics; significantly better than keyword search (p = 0.001) and meaning-based search alone (p = 0.022)",
     "•  Recall@5 rises from 0.177 to 0.311, which matters because the judge reads only the top results"],
     size=15, color=SOFT, space_after=8)
footer(s)
notes(s, "Hybrid search combines keyword search (BM25) and meaning-based search (bge-m3) with reciprocal rank fusion; the "
         "reranker then orders the results. Meaning-based search gives most of the gain, and the reranker helps most at the "
         "top of the list.")

# 12 RQ3
s = slide(INK)
header(s, "RQ3  ·  Python versus LLM arithmetic", "A small model gets target arithmetic right half the time, in perfectly valid JSON",
       dark=True, title_size=28)
for i, (big, lab, col) in enumerate([("1.00", "Python checker", TEAL_LT), ("0.975", "Large model, 120B (2 answers cut off)", ON_DARK),
                                     ("0.50", "Small model: a coin flip", ORANGE_LT)]):
    x = MX + i * (cw + gap)
    box(s, x, 2.35, cw, 0.04, fill=col)
    text(s, x, 2.5, cw, 0.9, big, size=46, font=HEAD, bold=True, color=col)
    text(s, x, 3.45, cw, 0.5, lab, size=15, color=ON_DARK_SOFT)
rows = [["Share of answers within 1%", "Python", "120B", "Small"], ["Change to date", "100%", "100%", "30%"],
        ["Required yearly rate", "100%", "100%", "2.5%"], ["Achieved yearly rate", "100%", "100%", "13.8%"],
        ["Projected change", "100%", "100%", "0%"]]
table(s, MX, 4.25, [5.2, 2.2, 2.2, 2.43], rows, size=14, row_h=0.44, header_fill="1E3540",
      fills=[None, "21343E", "1A2C35", "21343E", "1A2C35"], aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 3)
for row in prs.slides[-1].shapes[-1].table.rows:
    for c in row.cells:
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.color.rgb = rgb(ON_DARK)
footer(s, dark=True)
notes(s, "This is the strongest result. 80 target-progress tasks: 40 use two years of real Scope 1+2 emissions from our "
         "corpus with an assigned target, 40 are synthetic series of three to six years. Each model gets exactly the same "
         "numbers and formulas as Python. The small model's wrong answers are all well-formed JSON, so nothing downstream "
         "would catch them. Doing the arithmetic in Python removes this risk entirely.")

# 13 RQ4
s = slide()
header(s, "Comment 3  ·  RQ4 safety checks", "Accusation precision rises from 0.66 to 0.81; the entailment check matters most", title_size=26)
picture(s, "fig_rq4_controls.png", (W - 11.2) / 2, 1.95, w=11.2)
text(s, MX, 5.75, 6.0, 1.2, [[("CLIMATE-FEVER: ", {"bold": True, "color": INK}),
                             ("without checks, 29 accusations (10 wrong). The checks removed 13: 7 of the 10 wrong ones and 6 correct ones.", {})]],
     size=14, color=SOFT)
text(s, 7.0, 5.75, W - MX - 7.0, 1.2, [[("Most effective: ", {"bold": True, "color": INK}),
                                       ("entailment (NLI) removed the last wrong accusation on BRSR; repeat runs add precision; independent evidence fixed 10 of 10 verdicts it changed.", {})]],
     size=14, color=SOFT)
footer(s)
notes(s, "Reviewer comment 3. Every combination of checks is applied to the same judge outputs, so differences come from the "
         "checks alone. On CLIMATE-FEVER, precision of Contradicted verdicts rose from 0.66 (19 of 29 correct) to 0.81 (13 of "
         "16 correct). The entailment check is the most effective single check: on BRSR it removed the last wrong accusation "
         "(accuracy 0.699 to 0.767); on EmeraldData it raised accusation precision from 0.29 to 0.33, and adding the repeat "
         "check took it to 0.50. The independent-evidence check changed 10 verdicts on BRSR and all 10 changes agreed with "
         "the reference labels. The ID and quote checks never fired, because the judge always cited real evidence and quoted "
         "it exactly. On BRSR, without checks the judge made 3 accusations, all wrong; with the checks, none.")

# 14 four-class results
s = slide()
header(s, "Comment 11  ·  Four-class results", "Accuracy 78.8% across the four verdict classes (146 claims)", title_size=28)
rows = [["Class", "Precision", "Recall", "F1", "n"], ["Supported", "0.400", "0.167", "0.235", "12"],
        ["Contradicted", "–", "–", "–", "0"], ["Unverifiable", "0.831", "0.797", "0.814", "74"],
        ["Vague", "0.771", "0.900", "0.831", "60"], ["Accuracy", "", "", "0.788", "146"], ["Macro-F1", "", "", "0.627", ""]]
table(s, MX, 1.9, [1.95, 1.2, 1.0, 1.0, 0.7], rows, size=14, row_h=0.5,
      fills=[None, None, None, None, None, "E3F1EE", "E3F1EE"], aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 4)
picture(s, "fig_confusion.png", 6.75, 1.9, w=W - MX - 6.75)
text(s, MX, 5.6, 5.9, 1.3, ["Unverifiable and Vague, 92% of the set, both reach F1 above 0.81.",
                           "No reference claim is Contradicted, so that class has no score."], size=14, color=SOFT)
text(s, 6.75, 5.45, W - MX - 6.75, 1.4, "Confusion matrix: rows are reference labels, columns are the system's verdicts; the diagonal is correct.",
     size=12, color=MUTED)
footer(s)
notes(s, "Reviewer comment 11. Accuracy 0.788 and macro-F1 0.627 over the classes present. Unverifiable: precision 0.83, "
         "recall 0.80, F1 0.81. Vague: 0.77, 0.90, 0.83. Supported is the hardest class because the system is cautious: of "
         "the 12 Supported claims, 6 were marked Unverifiable and 4 Vague, often because the confirming table row was not "
         "retrieved. There is no Contradicted claim in the reference set and the system predicted none there. Across the "
         "whole corpus of 668 claims: 322 Unverifiable, 308 Vague, 36 Supported, 2 Contradicted.")

# 15 ranking weights
s = slide()
header(s, "Comment 6  ·  How the weights are assigned", "Company risk score: four signals, weighted by importance to a reviewer", title_size=26)
weights = [("Share of Contradicted claims", 0.35, "strongest warning sign: evidence conflicts with the claim"),
           ("Average vagueness", 0.30, "vague language is a common greenwashing pattern"),
           ("Changes between years", 0.20, "moved targets or restated baselines"),
           ("Share of Unverifiable claims", 0.15, "often just missing evidence, so weighted lowest")]
for i, (name, wgt, why) in enumerate(weights):
    y = 2.05 + i * 0.95
    text(s, MX, y, 3.6, 0.5, name, size=15, bold=True)
    box(s, 4.3, y + 0.05, wgt / 0.35 * 3.6, 0.42, fill=TEAL if i == 0 else "4FA393")
    text(s, 4.3 + wgt / 0.35 * 3.6 + 0.15, y + 0.03, 0.8, 0.45, f"{wgt:.2f}", size=15, bold=True)
    text(s, MX, y + 0.45, 7.4, 0.4, why, size=12, color=MUTED)
box(s, 9.0, 2.0, W - MX - 9.0, 3.85, fill=ALT, radius=True)
text(s, 9.3, 2.15, W - MX - 9.6, 3.6, [[("Two kinds of weights", {"bold": True, "size": 17})],
     [("Risk score: ", {"bold": True, "color": INK}), ("set by us by importance; they sum to 1.", {})],
     [("Vagueness model: ", {"bold": True, "color": INK}), ("learned from labelled data by logistic regression.", {})],
     [("Robustness: ", {"bold": True, "color": INK}), ("1,000 random weight sets keep the ranking largely the same (Kendall's τ = 0.69).", {})]],
     size=14, color=SOFT, space_after=8)
footer(s)
notes(s, "Reviewer comment 6. There are two kinds of weights. The risk-score weights were set by us to reflect how serious "
         "each signal is for a reviewer: a conflict with evidence matters most, then vague wording, then year-to-year "
         "changes, and unverifiable claims least, since they often mean missing evidence. To check that the ranking does not "
         "depend on these exact numbers, we drew 1,000 random weight sets from a Dirichlet distribution centred on them: "
         "the mean Kendall's tau with the default ranking is 0.69. The vagueness model's feature weights are not set by "
         "hand; they are learned by logistic regression from labelled claims.")

# 16 responsible use
s = slide(ALT)
header(s, "Comment 9  ·  Responsible use", "The system tells an analyst where to look; it does not decide who is greenwashing", title_size=26)
for i, (t, b) in enumerate([("What a verdict is", "A pointer to a claim that needs attention, with the evidence and page numbers behind it."),
                            ("What it is not", "A legal or final judgement about a company. A conflict may also come from a restated figure or a parsing error."),
                            ("Why it matters", "Wrongly accusing a named company causes real harm, so every flag can be checked by a person in a minute.")]):
    card(s, MX + i * (cw + gap), 2.4, cw, 3.0, t, b)
footer(s)
notes(s, "Reviewer comment 9 asked what 'flags for human review, not findings of greenwashing' means. In plain words: the "
         "system ranks and highlights claims for a person to examine. It does not itself conclude that a company is "
         "greenwashing. A Contradicted verdict only says the cited evidence conflicts with the claim as written.")

# 17 conclusion
s = slide(TEAL)
text(s, MX, 0.45, W - 2 * MX, 0.35, "COMMENT 10  ·  CONCLUSION", size=12, bold=True, color="D8F0EA")
text(s, MX, 0.75, W - 2 * MX, 1.2, "Climate claims in BRSR reports can be checked automatically, with evidence for every verdict",
     size=30, font=HEAD, bold=True, color=LIGHT, spacing=1.05)
for i, (n, t) in enumerate([("1", "Hybrid search with reranking finds climate evidence best (nDCG@10 0.355)"),
                            ("2", "Python arithmetic removes errors a language model hides behind valid output"),
                            ("3", "Safety checks, entailment above all, make accusations reliable (precision 0.66 → 0.81)"),
                            ("4", "78.8% accuracy across four verdict classes on 146 reference claims")]):
    y = 2.35 + i * 0.85
    text(s, MX, y, 0.6, 0.7, n, size=30, font=HEAD, bold=True, color="D8F0EA")
    text(s, MX + 0.7, y + 0.08, W - 2 * MX - 0.7, 0.7, t, size=20, color=LIGHT)
text(s, MX, 5.95, W - 2 * MX, 0.9, [[("Next: ", {"bold": True, "color": "D8F0EA"}),
     ("complete the human-labelled test set, add more report years to track targets over time, extend registry and news coverage.", {"color": LIGHT})]],
     size=16)
notes(s, "Reviewer comment 10. End on the four findings and the next steps. Then invite questions.")

# 18 thank you
s = slide(INK)
box(s, 0, 0, 0.18, H, fill=TEAL)
text(s, 1.0, 2.2, 11, 1.2, "Thank you", size=54, font=HEAD, bold=True, color=ON_DARK)
text(s, 1.0, 3.35, 11, 0.6, "Questions are welcome", size=22, color=ON_DARK_SOFT)
text(s, 1.0, 4.65, 11.3, 1.4, [
    [("Yash Ingle", {"bold": True, "color": ON_DARK}), ("   U23AI062", {"color": ON_DARK_SOFT})],
    [("Aayush Jha", {"bold": True, "color": ON_DARK}), ("   U23AI032", {"color": ON_DARK_SOFT})],
    [("Krishna Mehra", {"bold": True, "color": ON_DARK}), ("   U23AI064", {"color": ON_DARK_SOFT})],
], size=18, space_after=2)
notes(s, "Keep the audit explorer open in a browser tab in case you are asked to show another company live.")

prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
