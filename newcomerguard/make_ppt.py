"""Builds the final presentation from YOUR real results:  python make_ppt.py   ->  outputs/NewcomerGuard_Final.pptx
   Uses outputs/metrics.json, graph_stats.json, data_summary.json, agent_log.jsonl and outputs/figures/*.png. Missing parts are skipped."""
import json
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from config import *
from common import load_json

NAVY, TEAL, LIGHT, INK, GREY, WHITE = (RGBColor.from_string(c) for c in ("14213D", "0F9D8A", "EEF3F7", "1F2933", "5B6770", "FFFFFF"))
TEAM = "G Jathin Vamsi | B N Jayesh | Chirag R K | Athish Jayanth B"
M, GS, DS = load_json("metrics.json", {}), load_json("graph_stats.json", {}), load_json("data_summary.json", {})
CH, MM, LL = M.get("churn", {}), M.get("mentors", {}), M.get("llm")
AG = load_json("agent_summary_langgraph.json", {}) or load_json("agent_summary.json", {})
SIM = load_json("mentor_similarity_comparison.json", {})
SFT = load_json("sft_summary.json", {})
CMP = load_json("model_comparison.json", {})
P = Presentation(); P.slide_width, P.slide_height = Inches(13.333), Inches(7.5)

def box(s, x, y, w, h, fill=None, shape=MSO_SHAPE.RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h)); b.line.fill.background()
    if fill is None: b.fill.background()
    else: b.fill.solid(); b.fill.fore_color.rgb = fill
    return b

def text(s, x, y, w, h, lines, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, bullets=False, anchor=MSO_ANCHOR.TOP, space=8):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = t.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, l in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; p.space_after = Pt(space)
        r = p.add_run(); r.text = ("\u2022  " + l) if bullets else l; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    return t

def slide(title):
    s = P.slides.add_slide(P.slide_layouts[6]); text(s, 0.6, 0.35, 12, 0.8, title, 32, True, NAVY); box(s, 0.6, 1.15, 1.2, 0.08, TEAL); return s

def image(s, name, x, y, mw, mh):
    p = FIG / name
    if not p.exists(): return False
    w, h = Image.open(p).size; k = min(mw / w, mh / h); s.shapes.add_picture(str(p), Inches(x + (mw - w * k) / 2), Inches(y + (mh - h * k) / 2), Inches(w * k), Inches(h * k)); return True

def table(s, rows, colw, x, y, rowh, size=12, header=NAVY):
    sh = s.shapes.add_table(len(rows), len(colw), Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * len(rows))); t = sh.table
    for j, w in enumerate(colw): t.columns[j].width = Inches(w)
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v); c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.fill.solid(); c.fill.fore_color.rgb = header if i == 0 else (LIGHT if i % 2 == 0 else WHITE)
            for p in c.text_frame.paragraphs:
                for r_ in p.runs: r_.font.size = Pt(size); r_.font.bold = i == 0; r_.font.color.rgb = WHITE if i == 0 else INK; r_.font.name = "Calibri"

pc = lambda v: f"{100 * v:.0f}%"
n3 = lambda v: f"{v:.3f}"
main = CH.get("XGBoost + network features"); act = CH.get("XGBoost (activity only)")

# 1 Title
s = P.slides.add_slide(P.slide_layouts[6]); box(s, 0, 0, 13.333, 7.5, NAVY)
text(s, 1, 1.5, 11.3, 2.4, "NewcomerGuard: An Agentic Framework for Early Churn Prediction and Network-Aware Mentor Matching of New Members in Online Communities", 36, True, WHITE, PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
box(s, 5.9, 4.1, 1.5, 0.08, TEAL); text(s, 1, 4.5, 11.3, 0.8, "Team Members: " + TEAM, 20, False, RGBColor.from_string("D6E4EE"), PP_ALIGN.CENTER)
text(s, 1, 6.4, 11.3, 0.5, "Social Network Analysis | CAT 2", 14, False, RGBColor.from_string("8FB3C9"), PP_ALIGN.CENTER)

# 2 Content
s = slide("Content"); items = ["Abstract", "Introduction", "Dataset Collection", "Literature Survey", "Problem Statement (Gap Identified)", "Implementation", "Results and Analysis", "Limitations, Future Work and Conclusion"]
text(s, 1, 1.6, 11, 5, [f"{i + 1}.  {t}" for i, t in enumerate(items)], 24, space=12)

# 3 Abstract
ab = ("Many newcomers to online communities post a few times, receive little response and quietly leave. NewcomerGuard predicts at-risk newcomers from their first "
      f"{OBS_DAYS} days using social network features and machine learning, picks suitable mentors from the interaction graph, and uses Qwen2.5-1.5B Instruct with a LoRA adapter, orchestrated by LangGraph, to draft a personalized welcome. ")
if DS: ab += f"It is built on the public Stack Exchange data ({DS['site']}, {DS['n_newcomers']:,} newcomers) with NetworkX and Gephi. "
if main and act: ab += f"On unseen newest users, XGBoost with network features reached AUC {main['auc']:.2f} and F1 {main['f1']:.2f}, compared with AUC {act['auc']:.2f} using activity features alone. "
if MM.get("hit@10") is not None: ab += f"The mentor score places the member who actually replied in its top 10 for {pc(MM['hit@10'])} of newcomers, versus {pc(MM['random_hit@10'])} by chance."
s = slide("Abstract"); text(s, 0.8, 1.6, 11.7, 5.2, ab, 20)

# 4 Introduction
s = slide("Introduction"); text(s, 0.8, 1.6, 11.7, 5.2, [
    "Online communities depend on a steady flow of new members to stay active.", "Most newcomers leave after their first few interactions, often because nobody responds.",
    "Existing work predicts churn or recommends experts, but treats them as separate tasks.", "Social network structure (who replies to whom) shows which newcomers are isolated and who can help.",
    "Agentic AI lets a small model observe, decide and act: predict risk, pick a mentor, write the outreach."], 22, bullets=True, space=14)

# 5 Dataset
s = slide("Dataset Collection")
rows = [["Item", "Details"], ["Name and source", f"Stack Exchange Data Dump (archive.org), site: {DS.get('site', '')}"],
        ["Description", "Public XML files: Posts (questions and answers), Comments, Users, with timestamps"],
        ["Nodes and edges", f"{GS.get('nodes', 0):,} users (nodes) and {GS.get('edges', 0):,} interaction links (edges: answers and comments)"],
        ["Attributes", "Join date, reputation, tags, activity dates, text of questions and replies"],
        ["Newcomers and churn", f"{DS.get('n_newcomers', 0):,} newcomers; {pc(DS.get('churn_rate', 0))} churned (inactive days {CHURN_FROM}-{CHURN_TO}); period {DS.get('start', '')} to {DS.get('end', '')}"],
        ["Relevance", "The reply graph shows who responds to newcomers; activity dates give the churn labels"]]
table(s, rows, [3.0, 9.2], 0.6, 1.6, 0.75, 16, TEAL)

# 6-8 Literature
H = ["Title, Authors (Year)", "Methodology and Dataset", "Advantage", "Disadvantage", "Future Work"]; W_ = [3.0, 3.6, 2.0, 2.0, 1.9]
LIT = [
 [["Prediction of Churning Game Users Based on Social Activity and Churn GNNs. Han, Moon, Woo (2024)", "GCN with correct-and-smooth label propagation on a player interaction graph. Dataset: Blade & Soul player data", "Uses neighbours' influence, not only a user's own data", "Single game dataset; predicts churn but takes no action", "Test on other platforms; link churn prediction to retention actions"],
  ["ConDyGNN: Context-Aware Dynamic GNN for Developer Churn. Qi et al. (2025)", "Temporal convolution + GCN with multi-head attention for community context", "Captures time dynamics and community-level context", "Open-source developers only; no intervention step", "Apply to newcomers in Q&A communities; add recommendations"]],
 [["Expert Finding for CQA by Fusing GNNs. Wu, Wang, Su, Li (2024)", "Expert-question relationship graph, lightweight GCN, multi-granularity semantic matching", "Combines graph links with text matching", "Matches on expertise only; ignores newcomer fit and mentor load", "Add reciprocity, responsiveness and workload"],
  ["Identifying Experts in CQA Based on GCN. Liu, Hao, Shan, Dai (2020)", "Semi-supervised GCN-Doc and GCN-LSTM on a co-answering network. Dataset: Zhihu", "Works with few labels; uses network, profile and text", "Static network; one Chinese platform", "Dynamic graphs; other communities"]],
 [["TSAR-based Expert Recommendation for CQA. Song, Xu, Wang (2021)", "Semantic model (DSSM) + topic-sensitive answerer rank", "Joins semantic relevance with link analysis", "Recommends answerers to questions, not mentors to newcomers", "Personalize for newcomers; generate outreach"],
  ["Churn Prediction in MMORPGs: A Social Influence Based Approach. Kawale, Pal, Srivastava (2009)", "Social-influence features from a player's network neighbours", "Showed that social ties help predict churn", "Early, game-specific; no modern GNN or agent", "Learned graph models; extend beyond games"]]]
for k, rows in enumerate(LIT): s = slide(f"Literature Survey ({k + 1}/3)"); table(s, [H] + rows, W_, 0.6, 1.5, 0.5, 13)
# fix table row heights (the 3 literature slides need taller rows)
for sl in list(P.slides)[5:8]:
    for sh in sl.shapes:
        if sh.has_table:
            sh.table.rows[0].height = Inches(0.5)
            for r in list(sh.table.rows)[1:]: r.height = Inches(2.3)

# 9 Problem
s = slide("Problem Statement")
box(s, 0.6, 1.6, 5.9, 5.2, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 0.9, 1.75, 5.4, 0.5, "Gap identified from the literature", 20, True, TEAL)
text(s, 0.9, 2.4, 5.4, 4.3, ["Churn prediction and mentor or expert matching are studied separately.", "Churn work focuses on games and developers, not newcomers in Q&A communities.", "No system closes the loop: predict, match, then act with a small LLM agent."], 17, bullets=True)
box(s, 6.8, 1.6, 5.9, 5.2, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 7.1, 1.75, 5.4, 0.5, "Problem statement", 20, True, RGBColor.from_string("7FE3D3"))
text(s, 7.1, 2.4, 5.4, 4.3, "Design an agentic framework that detects newcomers likely to leave an online community in their first days, finds suitable mentors using network structure, and drafts a personalized welcome with Qwen2.5-1.5B Instruct and a LoRA adapter orchestrated by LangGraph, evaluated on public Stack Exchange data.", 18, color=WHITE)

# 10 Pipeline
s = slide("Implementation: Pipeline"); steps = ["Stack Exchange data", "NetworkX + Gephi", "SNA features", "XGBoost + GraphSAGE", "TF-IDF mentors", "Qwen 1.5B + LangGraph"]
for i, t in enumerate(steps):
    b = box(s, 0.6 + i * 2.07, 1.6, 1.95, 1.1, NAVY if i % 2 == 0 else TEAL, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 0.6 + i * 2.07, 1.6, 1.95, 1.1, t, 15, True, WHITE, PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 3.1, 6, 0.5, "Tools and models", 20, True, TEAL)
text(s, 0.6, 3.7, 6, 3.4, ["NetworkX: degree, PageRank, k-core, clustering, reciprocity", "Gephi: layout, Louvain communities, graph visuals", "XGBoost (baseline) and GraphSAGE", "Qwen2.5-1.5B Instruct + LoRA (PEFT) with LangGraph orchestration", "Streamlit dashboard to demo the full flow"], 16, bullets=True)
text(s, 6.9, 3.1, 6, 0.5, "How the agent works", 20, True, TEAL)
text(s, 6.9, 3.7, 6, 3.4, ["Observe the newcomer and predict churn risk", "Decide: act only if risk is above the threshold", "Find mentors: topic, reciprocity, speed, minus overload", "Draft a welcome message, then run a safety check", "Log the outcome; a human reviews before posting"], 16, bullets=True)

# 11 Network
s = slide("Implementation: Interaction Network")
image(s, "network.png", 0.6, 1.5, 7.4, 5.5)
text(s, 8.3, 1.7, 4.6, 5, [f"{GS.get('nodes', 0):,} users, {GS.get('edges', 0):,} links", f"{GS.get('communities', 0)} communities (Louvain), modularity {GS.get('modularity', 0):.2f}", f"Average degree {GS.get('avg_degree', 0):.1f}",
    "Graph exported as GEXF for Gephi desktop exploration", "Per-newcomer features use only data from their first 14 days"], 17, bullets=True)

# 12 Results churn
s = slide("Results: Churn Prediction")
if CH:
    rows = [["Model", "AUC", "PR-AUC", "F1", "Precision", "Recall"]] + [[k, n3(v["auc"]), n3(v["pr_auc"]), n3(v["f1"]), n3(v["precision"]), n3(v["recall"])] for k, v in CH.items()]
    table(s, rows, [3.0, 0.8, 0.9, 0.7, 1.0, 0.8], 0.5, 1.6, 0.6, 12)
    text(s, 0.6, 1.6 + 0.6 * len(rows) + 0.2, 7.2, 2.2, [
        f"Tested on {M.get('n_test', 0):,} newest newcomers, held out by time",
        f"Test churn prevalence: {pc(M.get('test_churn_rate', 0))}",
        "Thresholds selected using validation data, not the test set",
        f"Balanced accuracy: XGBoost {CMP.get('models', {}).get('XGBoost + network features', {}).get('balanced_accuracy', float('nan')):.3f}; GraphSAGE {CMP.get('models', {}).get('GraphSAGE', {}).get('balanced_accuracy', float('nan')):.3f}"
    ], 13, bullets=True)
if not image(s, "roc_all_models.png", 8.0, 1.5, 4.9, 5.5): image(s, "roc_curves.png", 8.0, 1.5, 4.9, 5.5)

# 13 Drivers
s = slide("Results: What Drives Churn"); image(s, "feature_importance.png", 0.5, 1.5, 6.2, 5.5); image(s, "churn_by_reply_time.png", 6.8, 1.5, 6.0, 5.5)
# 14 Ablation
s = slide("Results: Do Network Features Help?"); image(s, "ablation.png", 0.5, 1.5, 6.2, 5.5); image(s, "confusion_matrix.png", 6.9, 1.5, 3.2, 3.0); image(s, "risk_distribution.png", 10.0, 1.5, 3.0, 3.0)
if main and act: text(s, 6.9, 4.7, 6.0, 2.4, [f"AUC {act['auc']:.3f} (activity only) vs {main['auc']:.3f} (with network features)", f"PR-AUC {act['pr_auc']:.3f} vs {main['pr_auc']:.3f}"], 15, bullets=True)

# 15 Mentors
if MM:
    s = slide("Results: Mentor Matching"); image(s, "mentor_eval.png", 0.5, 1.5, 8.0, 4.0)
    L_ = [f"Hit@1 / @3 / @10: {pc(MM['hit@1'])} / {pc(MM['hit@3'])} / {pc(MM['hit@10'])}", f"Random baseline: {pc(MM['random_hit@1'])} / {pc(MM['random_hit@3'])} / {pc(MM['random_hit@10'])}"]
    if "odds_ratio" in MM: L_.append(f"Odds of staying with a recommended mentor: x{MM['odds_ratio']:.2f} (95% CI {MM['or_lo']:.2f} to {MM['or_hi']:.2f})")
    L_.append("Past data: shows association, not proven cause"); text(s, 8.7, 1.7, 4.3, 5, L_, 15, bullets=True)


# 16 Automatic topic inference and supported-domain gate
s = slide("Automatic Topic Inference and Domain Gate")
text(s, 0.7, 1.55, 5.8, 0.55, "How the live topic detector works", 20, True, TEAL)
text(s, 0.7, 2.15, 5.8, 4.7, [
    "Newcomer supplies a problem description; no manual title or tags are required.",
    "MiniLM encodes the description into a 384-dimensional embedding.",
    "The embedding is compared with 36,775 historical Data Science questions.",
    "Tags are inferred from the most similar historical questions.",
    "A provisional cosine-similarity gate of 0.53 rejects clearly unrelated questions."
], 16, bullets=True)
box(s, 6.9, 1.55, 5.8, 4.95, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.2, 1.8, 5.2, 0.55, "Preliminary manual sanity check", 20, True, TEAL)
text(s, 7.2, 2.55, 5.0, 3.7, [
    "Five in-domain Data Science examples were accepted.",
    "Five unrelated examples were rejected.",
    "Examples included pandas and machine learning, plus hemoglobin, home networking, cooking and cricket.",
    "This is a small hand-built check, not a validated domain-classification benchmark."
], 16, bullets=True)

# 17 Mentor semantic ablation
if SIM and SIM.get("results"):
    s = slide("Mentor Matching: TF-IDF vs MiniLM")
    sr = SIM["results"]
    rows = [["Method", "Hit@1", "Hit@3", "Hit@10", "MRR"]]
    for name in ["TF-IDF", "MiniLM"]:
        if name in sr:
            d = sr[name]
            rows.append([
                name,
                f"{d['hit@1']:.3f}",
                f"{d['hit@3']:.3f}",
                f"{d['hit@10']:.3f}",
                f"{d['mrr']:.3f}"
            ])
    table(s, rows, [2.2, 1.15, 1.15, 1.15, 1.15], 0.7, 1.65, 0.72, 16, TEAL)
    text(s, 0.8, 5.5, 11.7, 1.2, [
        "Same 1,500 held-out newcomers; 1,053 had an observed first responder.",
        "TF-IDF leads Hit@1 and Hit@3; MiniLM slightly improves Hit@10 and MRR.",
        "Decision: retain TF-IDF for the current top-3 mentor workflow; keep MiniLM as the topic detector and comparison."
    ], 15, bullets=True)

# 18 Qwen LoRA and LangGraph design
s = slide("Agent Architecture: Qwen2.5-1.5B + LoRA + LangGraph")
text(s, 0.7, 1.55, 5.8, 0.55, "Model and orchestration", 20, True, TEAL)
text(s, 0.7, 2.15, 5.8, 4.7, [
    "Base model: Qwen/Qwen2.5-1.5B-Instruct.",
    f"LoRA/PEFT dataset: {SFT.get('n_train', 437):,} training examples and {SFT.get('n_val', 116):,} validation examples.",
    "Qwen generates one focused clarifying question; the application adds the greeting, topic and mentor context.",
    "LangGraph nodes: observe/risk → decide → find mentors → draft → safety check/retry → log.",
    "Rule-based safety validation, template fallback and human review before posting."
], 16, bullets=True)
box(s, 6.9, 1.55, 5.8, 4.95, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.2, 1.8, 5.2, 0.55, "Implementation status", 20, True, RGBColor.from_string("7FE3D3"))
text(s, 7.2, 2.55, 5.0, 3.7, [
    "Existing 1.5B LoRA adapter loaded successfully on the laptop.",
    "One-user Qwen/LangGraph smoke test passed.",
    "Ten-user smoke test: 6 flagged, 6 drafts, 100% first-try safety pass.",
    "This small run verifies workflow execution only; it does not establish retention uplift or general message quality."
], 16, color=WHITE, bullets=True)


# 19 Results: LangGraph agent smoke test
if AG:
    s = slide("Results: LangGraph Agent Smoke Test")
    L_ = [
        f"{AG.get('n_processed', 0)} newcomers processed; "
        f"{AG.get('n_flagged', 0)} flagged; "
        f"{AG.get('n_messages', 0)} welcome drafts generated.",
        f"First-try safety pass rate: {pc(AG.get('safety_passed_first_try', 0) or 0)}.",
        f"Average draft length: {AG.get('avg_words', 0) or 0:.1f} words.",
        f"{AG.get('distinct_mentors', 0)} distinct mentors; busiest mentor received {AG.get('max_mentor_load', 0)} assignments.",
        "Ten-user functional smoke test only; not evidence of causal retention impact."
    ]
    text(s, 0.6, 1.6, 6.2, 5.2, L_, 16, bullets=True)

    log_path = OUT / "agent_log_langgraph.jsonl"
    if not log_path.exists():
        log_path = OUT / "agent_log.jsonl"

    ex = None
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                item = json.loads(line)
                if item.get("message"):
                    ex = item
                    break
            except Exception:
                pass

    if ex:
        mentor_name = (
            ex["mentors"][0]["name"]
            if ex.get("mentors") else "not assigned"
        )
        box(s, 7.1, 1.6, 5.8, 4.6, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, 7.35, 1.75, 5.3, 0.6,
             f"Example draft (risk {ex['risk']:.0%}, mentor @{mentor_name})",
             14, True, TEAL)
        text(s, 7.35, 2.5, 5.3, 3.4, ex["message"], 16)
        text(s, 7.1, 6.3, 5.8, 0.5,
             "Draft only: human mentor review required", 13, False, GREY)


# 20 Limitations and future work
s = slide("Limitations and Future Work")
text(s, 0.6, 1.6, 6.0, 0.5, "Limitations", 22, True, TEAL)
text(s, 0.6, 2.2, 6.0, 4.9, [
    "Single community: Data Science Stack Exchange, 2014–2024.",
    "Churn is a proxy: no observed activity during days 14–44 after the initial 14-day observation window.",
    f"High class imbalance: {pc(DS.get('churn_rate', 0))} churn overall and {pc(M.get('test_churn_rate', 0))} in the test split; F1/PR-AUC can be misleading.",
    "Cold-start live demo uses training-data defaults for unobserved behaviour and network features.",
    "Historical mentor/retention results are observational, not causal."
], 14, bullets=True)
text(s, 6.9, 1.6, 6.0, 0.5, "Future work", 22, True, TEAL)
text(s, 6.9, 2.2, 6.0, 4.9, [
    "Validate the 0.53 topic-domain gate on a larger, independently labelled sample.",
    "Improve minority-class churn detection and probability calibration.",
    "Run prospective trials with real community moderators and newcomers.",
    "Measure retention uplift using a controlled A/B test.",
    "Expand beyond Data Science Stack Exchange only after adding and validating new domain data."
], 14, bullets=True)

# 21 Conclusion
s = slide("Conclusion")
C = [
    "NewcomerGuard connects social-network analysis, churn modelling, mentor ranking and an AI-assisted welcome workflow.",
    f"XGBoost + network features achieved test ROC-AUC {main['auc']:.3f}; GraphSAGE achieved {CH.get('GraphSAGE', {}).get('auc', float('nan')):.3f}.",
    f"Network features improved XGBoost ROC-AUC from {act['auc']:.3f} to {main['auc']:.3f} on the time-held-out test set." if main and act else "Network features were evaluated alongside activity features.",
    f"TF-IDF mentor matching achieved Hit@10 {pc(MM['hit@10'])}, compared with {pc(MM['random_hit@10'])} for its random baseline." if MM.get("hit@10") is not None else "Mentor matching was evaluated against a random baseline.",
    "Qwen2.5-1.5B + LoRA is orchestrated through LangGraph; human review remains required.",
    "The system is a research prototype. Predictive discrimination and real-world retention impact require further validation."
]
text(s, 0.8, 1.6, 11.7, 5.5, C, 17, bullets=True, space=12)

out = OUT / "NewcomerGuard_Final.pptx"; P.save(str(out)); print("saved", out, "-", len(P.slides), "slides")
