"""NewcomerGuard: LangGraph orchestration around the existing agent."""
import argparse
import json
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import StateGraph, END

from config import *
from common import *
from s6_agent import Agent, LLM, safety_check


class WorkflowState(TypedDict, total=False):
    row: Any
    risk: float
    rec: dict
    trace: list
    has_mentor: bool
    retried: bool
    message: str
    templated: bool
    safe: bool


class LangGraphAgent:
    def __init__(self, agent):
        self.agent = agent
        self.thr = agent.thr
        self.graph = self._build_graph()

    def _build_graph(self):
        a = self.agent
        workflow = StateGraph(WorkflowState)

        def observe(state):
            row = state["row"]
            risk = a.predict_risk(row)
            rec = {
                "user": int(row["user"]),
                "name": str(a.names.get(row["user"], row["user"])),
                "true_churn": row.get("churn"),
                "risk": risk,
            }
            return {
                "risk": risk,
                "rec": rec,
                "trace": [
                    {"step": "OBSERVE + predict_risk",
                     "detail": f"risk = {risk:.2f} (threshold {a.thr:.2f})"}
                ],
            }

        def decide(state):
            rec = dict(state["rec"])
            trace = list(state["trace"])

            if state["risk"] < a.thr:
                rec.update(action="no_action", mentors=[], message=None)
                trace.append({
                    "step": "DECIDE",
                    "detail": "Risk is low -> do nothing",
                })
            else:
                trace.append({
                    "step": "DECIDE",
                    "detail": "Risk is high -> reach out",
                })

            return {"rec": rec, "trace": trace}

        def route_decision(state):
            return "stop" if state["risk"] < a.thr else "continue"

        def find_mentors(state):
            row = state["row"]
            rec = dict(state["rec"])
            trace = list(state["trace"])

            mentors = a.find_mentors(row)
            if mentors.empty:
                rec.update(
                    action="escalate_to_moderator",
                    mentors=[],
                    message=None,
                )
                trace.append({
                    "step": "find_mentors",
                    "detail": "No suitable mentor found -> ask a moderator",
                })
                return {"rec": rec, "trace": trace, "has_mentor": False}

            rec["mentors"] = mentors[
                ["user", "name", "score", "topic", "recip", "speed", "load"]
            ].round(3).to_dict("records")

            trace.append({
                "step": "find_mentors",
                "detail": ", ".join(
                    f"@{m['name']} ({m['score']:.2f})"
                    for m in rec["mentors"]
                ),
            })
            return {"rec": rec, "trace": trace, "has_mentor": True}

        def route_mentors(state):
            return "draft" if state["has_mentor"] else "stop"

        def draft_message(state):
            best = state["rec"]["mentors"][0]
            message, templated = a.draft(
                state["row"], best["name"], strict=False
            )
            return {"message": message, "templated": templated}

        def check_safety(state):
            ok, reasons = safety_check(state["message"])
            trace = list(state["trace"])
            if ok:
                trace.append({
                    "step": "safety_check",
                    "detail": "passed",
                })
            else:
                trace.append({
                    "step": "safety_check",
                    "detail": (
                        f"failed: {', '.join(reasons)} -> strict retry"
                    ),
                })
            return {
                "safe": ok,
                "retried": not ok,
                "trace": trace,
            }

        def route_safety(state):
            return "log" if state["safe"] else "retry"

        def strict_retry(state):
            best = state["rec"]["mentors"][0]
            message, templated = a.draft(
                state["row"], best["name"], strict=True
            )
            ok, reasons = safety_check(message)
            trace = list(state["trace"])

            if not ok:
                message = a.template(state["row"], best["name"])
                templated = True
                trace.append({
                    "step": "fallback",
                    "detail": (
                        f"strict retry failed: {', '.join(reasons)} "
                        "-> safe template used"
                    ),
                })
            else:
                trace.append({
                    "step": "safety_check",
                    "detail": "passed after strict retry",
                })

            return {
                "message": message,
                "templated": templated,
                "trace": trace,
            }

        def log_outcome(state):
            rec = dict(state["rec"])
            trace = list(state["trace"])
            best = rec["mentors"][0]

            a.assigned[best["user"]] += 1
            load = a.assigned[best["user"]]

            rec.update(
                action="send_welcome",
                message=state["message"],
                passed_first_try=not state.get("retried", False),
                template=bool(state["templated"]),
                needs_human_review=True,
            )
            trace.append({
                "step": "log_outcome",
                "detail": (
                    f"saved; mentor @{best['name']} now has "
                    f"{load} assigned this run"
                ),
            })
            return {"rec": rec, "trace": trace}

        workflow.add_node("observe", observe)
        workflow.add_node("decide", decide)
        workflow.add_node("find_mentors", find_mentors)
        workflow.add_node("draft_message", draft_message)
        workflow.add_node("safety_check", check_safety)
        workflow.add_node("strict_retry", strict_retry)
        workflow.add_node("log_outcome", log_outcome)

        workflow.set_entry_point("observe")
        workflow.add_edge("observe", "decide")

        workflow.add_conditional_edges(
            "decide", route_decision,
            {"stop": END, "continue": "find_mentors"},
        )
        workflow.add_conditional_edges(
            "find_mentors", route_mentors,
            {"stop": END, "draft": "draft_message"},
        )
        workflow.add_edge("draft_message", "safety_check")

        workflow.add_conditional_edges(
            "safety_check", route_safety,
            {"log": "log_outcome", "retry": "strict_retry"},
        )
        workflow.add_edge("strict_retry", "log_outcome")
        workflow.add_edge("log_outcome", END)

        return workflow.compile()

    def run(self, row):
        result = self.graph.invoke({"row": row, "trace": []})
        return result["rec"], result["trace"]


def main(split, n, llm_kind, model, adapter, threshold):
    ensure()

    F = read("features_scored.pkl")
    F = F[F.split == split].sort_values("t0").tail(n)

    base = Agent(LLM(llm_kind, model, adapter), threshold)
    agent = LangGraphAgent(base)

    records = []
    log_path = OUT / "agent_log_langgraph.jsonl"

    with open(log_path, "w") as log:
        for i, (_, row) in enumerate(F.iterrows(), 1):
            rec, trace = agent.run(row)
            records.append(rec)
            log.write(json.dumps(rec, default=str) + "\n")

            if i % 10 == 0:
                print(f"Processed {i}/{len(F)}")

    R = pd.DataFrame(records)
    flagged = R[R.action != "no_action"]
    labelled = R.dropna(subset=["true_churn"])

    summary = {
        "orchestration": "LangGraph",
        "n_processed": len(R),
        "n_flagged": len(flagged),
        "n_messages": int((R.action == "send_welcome").sum()),
        "n_escalated": int((R.action == "escalate_to_moderator").sum()),
        "safety_passed_first_try": (
            float(flagged["passed_first_try"].mean())
            if "passed_first_try" in flagged and
               flagged["passed_first_try"].notna().any()
            else None
        ),
        "avg_words": (
            float(np.mean([
                len(m.split()) for m in R.message.dropna()
            ]))
            if R.message.notna().any() else None
        ),
        "max_mentor_load": (
            int(max(base.assigned.values()))
            if base.assigned else 0
        ),
        "distinct_mentors": len(base.assigned),
        "llm": llm_kind,
        "threshold": base.thr,
    }

    if len(labelled):
        selected = labelled.action != "no_action"
        summary["churn_rate_flagged"] = (
            float(labelled[selected].true_churn.mean())
            if selected.any() else None
        )
        summary["churn_rate_not_flagged"] = (
            float(labelled[~selected].true_churn.mean())
            if (~selected).any() else None
        )

    save_json("agent_summary_langgraph.json", summary)
    print(json.dumps(summary, indent=2))

    example = next((r for r in records if r.get("message")), None)
    if example:
        print("\nExample:", example["name"])
        print(example["message"])

    print("\nSaved:", log_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--llm", choices=["none", "ollama", "hf"], default="none")
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--thr", type=float, default=None)
    args = parser.parse_args()

    main(
        args.split, args.n, args.llm,
        args.model, args.adapter, args.thr
    )
