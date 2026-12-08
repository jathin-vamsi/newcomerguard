"""NewcomerGuard dashboard - shows the whole flow step by step.   Run:  streamlit run app.py"""
import json, pandas as pd, numpy as np, streamlit as st
from config import *
from common import load_json, read

st.set_page_config(page_title="NewcomerGuard", layout="wide")
st.title("NewcomerGuard")
st.caption("Predict which newcomers are about to leave an online community, find the best mentor from the social network, and let an AI agent draft a friendly welcome.")
need = [OUT / "xgb_full.json"]
feature_ready = any((WORK / name).exists() for name in ("features_scored.pkl", "features_scored.parquet"))
if not all(p.exists() for p in need) or not feature_ready:
    st.error("Run the pipeline first:  python s1_prepare.py  ->  python s2_graph.py  ->  python s3_train.py   (see README.md)"); st.stop()

M, GS, DS, META = load_json("metrics.json", {}), load_json("graph_stats.json", {}), load_json("data_summary.json", {}), load_json("model_meta.json", {})
F = read("features_scored.pkl")
val_risk = F.loc[F["split"] == "val", "risk"].dropna()
LIVE_THRESHOLD = (
    float(val_risk.quantile(0.80))
    if len(val_risk)
    else float(META.get("threshold", 0.41))
)

def fig(name, note=""):
    p = FIG / name
    if p.exists(): st.image(str(p), caption=note or None)
    else: st.info(f"{name} not created yet (run the matching step).")

@st.cache_resource
def get_agent(kind, model, adapter, threshold=None):
    from s6_agent import Agent, LLM
    return Agent(
        LLM(kind, model or None, adapter or None),
        thr=threshold
    )

@st.cache_resource
def get_langgraph_agent(kind, model, adapter, threshold=None):
    from s6_agent import Agent, LLM
    from s6_langgraph import LangGraphAgent
    base = Agent(LLM(kind, model or None, adapter or None), thr=threshold)
    return LangGraphAgent(base)



@st.cache_resource
def get_topic_inferencer():
    from topic_inference import TopicInferencer
    return TopicInferencer()

tabs = st.tabs(["1 Data", "2 Network", "3 Churn model", "4 Mentors", "5 Agent", "6 Try it live"])

with tabs[0]:
    st.subheader("Step 1 - Data: who is a newcomer, who churned?")
    c = st.columns(4); c[0].metric("Newcomers", f"{DS.get('n_newcomers', 0):,}"); c[1].metric("Churn rate", f"{DS.get('churn_rate', 0):.0%}")
    c[2].metric("Users", f"{DS.get('n_users', 0):,}"); c[3].metric("Period", f"{DS.get('start', '')} to {DS.get('end', '')}")
    st.write(f"A **newcomer** is a user whose first activity is a question. We watch their first **{OBS_DAYS} days**. "
             f"**Churned** = no activity at all from day {CHURN_FROM} to day {CHURN_TO}. Split by time: train on older users, test on the newest.")
    st.dataframe(F[["user", "title", "tags", "split", "churn", "risk"]].sort_values("risk", ascending=False).head(200), height=300)

with tabs[1]:
    st.subheader("Step 2 - Network: who talks to whom (NetworkX + Gephi)")
    c = st.columns(5); 
    for col, (k, lab) in zip(c, [("nodes", "Users (nodes)"), ("edges", "Interactions (edges)"), ("communities", "Communities"), ("modularity", "Modularity"), ("avg_degree", "Avg degree")]):
        v = GS.get(k, 0); col.metric(lab, f"{v:,.2f}" if isinstance(v, float) else f"{v:,}")
    a, b = st.columns([3, 2])
    with a: fig("network.png", "Each dot is a user, colour = community (Louvain), size = PageRank")
    with b:
        st.write("**Most central helpers (PageRank)**"); st.dataframe(pd.DataFrame(GS.get("top_pagerank", [])), height=300)
        st.write("**Features computed for every newcomer:** degree, reciprocity, clustering, PageRank / k-core of the people they interact with, time to first reply.")
        if (OUT / "graph.gexf").exists(): st.download_button("Download graph.gexf (open in Gephi)", open(OUT / "graph.gexf", "rb"), "graph.gexf")

with tabs[2]:
    st.subheader("Step 3 - Churn model: how well does it predict who leaves?")
    ch = M.get("churn", {})
    if ch: st.dataframe(pd.DataFrame(ch).T[["auc", "pr_auc", "f1", "precision", "recall"]].round(3))
    if DS.get("churn_rate", 0) >= 0.80:
        st.warning(
            "The churn labels are highly imbalanced. Interpret F1 and PR-AUC "
            "alongside balanced accuracy, specificity and retention-class metrics."
        )
    a, b, c = st.columns(3)
    with a: fig("roc_curves.png"); fig("confusion_matrix.png")
    with b: fig("ablation.png"); fig("risk_distribution.png")
    with c: fig("feature_importance.png"); fig("churn_by_reply_time.png")
    if (FIG / "roc_all_models.png").exists(): fig("roc_all_models.png")

with tabs[3]:
    st.subheader("Step 4 - Mentor matching")
    st.write("Score = topic match + reciprocity + reply speed + activity - overload penalty. Evaluated on past data: does the score find who really replied?")
    fig("mentor_eval.png"); mm = M.get("mentors", {})
    sim_path = OUT / "mentor_similarity_comparison.json"
    if sim_path.exists():
        sim = json.loads(sim_path.read_text())
        if sim.get("results"):
            st.markdown("**TF-IDF vs MiniLM mentor-matching experiment**")
            st.dataframe(pd.DataFrame(sim["results"]).T.round(3))
            st.caption("Historical comparison on the same newcomer evaluation sample. TF-IDF remains the production method.")
    if mm: st.write({k: (round(v, 3) if isinstance(v, float) else v) for k, v in mm.items() if k.startswith(("hit", "random", "odds", "coverage"))})
    try:
        ag = get_agent("none", "", ""); pick = st.selectbox("Pick a newcomer to see their ranked mentors", F[F.split != "live"].sort_values("risk", ascending=False).user.head(100).tolist(), key="m4")
        row = F[F.user == pick].iloc[0]; st.write(f"**{row.title}**  (tags: {row.tags})  -  risk {row.risk:.2f}")
        rk = ag.find_mentors(row, 5); st.dataframe(rk.round(3)); st.bar_chart(rk.set_index("name")[["topic", "recip", "speed", "act", "load"]])
    except Exception as e: st.warning(f"Mentor demo unavailable: {e}")

with tabs[4]:
    st.subheader("Step 5 - Agent: LangGraph orchestration")
    c = st.columns(3); kind = c[0].selectbox("Writer", ["none", "ollama", "hf"], index=2, format_func=lambda k: {"none": "Template (no AI model)", "ollama": "Ollama (local model)", "hf": "Qwen2.5-1.5B LoRA + LangGraph"}[k])
    model = c[1].text_input("Model name", "qwen2.5:7b" if kind == "ollama" else ("Qwen/Qwen2.5-1.5B-Instruct" if kind == "hf" else "")); adapter = c[2].text_input("LoRA adapter folder", str(OUT / "qwen_1.5B_smoke") if kind == "hf" else "")
    pool = F[F.split.isin(["test", "live"])].sort_values("risk", ascending=False).user.head(100).tolist(); pick = st.selectbox("Newcomer", pool, key="m5")
    if st.button("Run agent"):
        try:
            ag = get_langgraph_agent(kind, model, adapter, LIVE_THRESHOLD); rec, trace = ag.run(F[F.user == pick].iloc[0])
            for t in trace:
                with st.expander(t["step"], expanded=True): st.write(t["detail"])
            if rec.get("message"): st.success(rec["message"]); st.caption("Draft only - a human mentor reviews it before posting.")
            if rec.get("true_churn") == rec.get("true_churn") and rec.get("true_churn") is not None: st.caption(f"What really happened: {'churned' if rec['true_churn'] == 1 else 'stayed'}")
        except Exception as e: st.error(f"Agent failed: {e}")
    s = load_json("agent_summary_langgraph.json") or load_json("agent_summary.json")
    if s: st.write("**Batch run summary**"); st.json(s)



with tabs[5]:
    st.subheader("NewcomerGuard — Describe your problem")
    st.write(
        "Simply describe your technical problem. "
        "NewcomerGuard automatically identifies the topic and prepares assistance."
    )

    with st.form("newcomer_assessment"):
        problem = st.text_area(
            "What problem are you facing?",
            "I have a dataset with missing values in pandas. "
            "I want to clean the data before training a machine learning model. "
            "What is the best approach?",
            height=180,
            placeholder="Describe your technical problem..."
        )
        submitted = st.form_submit_button("Assess my problem")

    if submitted:
        try:
            if len(problem.strip().split()) < 8:
                st.warning("Please describe your problem in a little more detail.")
            else:
                # Generate an internal title automatically.
                first_line = next(
                    (line.strip() for line in problem.splitlines() if line.strip()),
                    problem.strip()
                )
                title = " ".join(first_line.split()[:12])
                if len(title) > 120:
                    title = title[:117].rsplit(" ", 1)[0] + "..."

                # Infer topics from the full description.
                topic_result = get_topic_inferencer().predict(title, problem)

                if not topic_result["in_domain"]:
                    st.warning(
                        "This question appears outside our supported "
                        "Data Science domain."
                    )
                    st.caption(
                        f"Best historical similarity: "
                        f"{topic_result['max_similarity']:.3f}; "
                        f"acceptance threshold: {topic_result['threshold']:.2f}."
                    )
                    st.info(
                        "NewcomerGuard currently supports Data Science topics "
                        "such as machine learning, Python, statistics, pandas "
                        "and data analysis."
                    )
                    st.stop()

                detected_tags = topic_result["tags"]
                tags = "|" + "|".join(detected_tags) + "|"

                st.markdown("**Automatically identified topics**")
                st.write(" · ".join(detected_tags))

                with st.expander("View similar historical questions"):
                    st.dataframe(pd.DataFrame(topic_result["neighbors"]))

                # Run existing models and LangGraph.
                ag = get_langgraph_agent(
                    "hf",
                    "Qwen/Qwen2.5-1.5B-Instruct",
                    str(OUT / "qwen_1.5B_smoke"),
                    LIVE_THRESHOLD
                )

                # Demo assumption: one new question and no replies.
                row = dict(META["medians"])
                row.update(
                    n_replies_received=0,
                    in_degree=0,
                    out_degree=0,
                    got_reply=0,
                    ttfr_h=OBS_DAYS * 24.0,
                    n_events=1,
                    n_comments=0,
                    n_answers=0,
                    n_questions=1,
                    active_days=1,
                    q_len=len(problem.split()),
                    title_len=len(title.split()),
                    q_n_tags=len(detected_tags)
                )

                asof = ag.agent.idx.ev.time.max() + pd.Timedelta(seconds=1)

                row = pd.Series(dict(
                    row,
                    user=-1,
                    tags=tags,
                    title=title,
                    text=problem,
                    W=asof,
                    churn=None
                ))

                rec, trace = ag.run(row)

                st.metric(
                    "Illustrative cold-start churn score",
                    f"{rec['risk']:.1%}",
                    delta="High risk" if rec["risk"] >= ag.thr else "Low risk"
                )

                st.caption(
                    "Cold-start demonstration: behavioural and network "
                    "features use training-data defaults because no real "
                    "interaction history has been supplied. This is not a "
                    "personalised real-world churn prediction."
                )

                if rec.get("mentors"):
                    st.markdown("**Recommended mentors**")
                    st.dataframe(pd.DataFrame(rec["mentors"]))

                for item in trace:
                    with st.expander(item["step"]):
                        st.write(item["detail"])

                if rec.get("message"):
                    st.success(rec["message"])
                    st.caption(
                        "AI-generated draft. Human review is required before posting."
                    )
                elif rec.get("action") == "escalate_to_moderator":
                    st.warning("No suitable mentor found. Moderator review required.")

                st.info(
                    "Demo assumption: one initial question and no replies. "
                    "Behavioural features use training-data defaults. "
                    "A real deployment requires actual interaction history."
                )

        except Exception as e:
            st.error(f"Assessment failed: {e}")
