"""STEP 6: the agent. For each newcomer it runs:  OBSERVE -> predict_risk -> DECIDE -> find_mentors -> draft_message -> safety_check -> LOG
   It remembers who it already assigned (so no mentor gets overloaded). LLM backends: none (template), ollama, hf (your LoRA model)."""
import re, json, argparse, collections
import numpy as np, pandas as pd, xgboost as xgb
from config import *
from common import *
from mentors import MentorIndex, qdoc

class LLM:
    def __init__(self, kind="none", model=None, adapter=None):
        self.kind, self.model = kind, model
        if kind == "hf":
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(model or BASE_LLM)
            self.m = AutoModelForCausalLM.from_pretrained(model or BASE_LLM, torch_dtype="auto", device_map="auto")
            if adapter:
                from peft import PeftModel
                self.m = PeftModel.from_pretrained(self.m, adapter)
            self.m.eval()

    def chat(self, messages, max_new_tokens=140):
        if self.kind == "none": return None
        if self.kind == "ollama":
            import requests
            r = requests.post("http://localhost:11434/api/chat", timeout=300, json=dict(model=self.model or "qwen2.5:7b", messages=messages, stream=False,
                              options=dict(temperature=0.4, num_predict=max_new_tokens)))
            return r.json()["message"]["content"].strip()
        import torch
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.m.device)
        with torch.no_grad():
            out = self.m.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.4, top_p=0.9)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def safety_check(t):
    n = len(t.split()); bad = []
    if not 8 <= n <= 80: bad.append(f"length {n} words")
    if re.search(r"https?://|www\.|@\w+\.\w+", t): bad.append("contains link/email")
    if re.search(r"guarantee|promise|100%", t, re.I): bad.append("over-promising")
    if not re.search(r"\b(hi|hello|welcome|thanks|thank)\b", t, re.I): bad.append("not friendly")
    return not bad, bad

class Agent:
    def __init__(self, llm=None, thr=None):
        meta = load_json("model_meta.json"); self.feats = meta["features"]; self.thr = thr if thr is not None else meta["threshold"]
        self.model = xgb.XGBClassifier(); self.model.load_model(str(OUT / "xgb_full.json"))
        self.idx = MentorIndex(); self.llm = llm or LLM("none"); self.assigned = collections.Counter()
        self.names = self.idx.names

    # ---- tools ----
    def predict_risk(self, row): return float(self.model.predict_proba(pd.DataFrame([row[self.feats]]).astype(float).fillna(0))[:, 1][0])
    def find_mentors(self, row, k=TOP_K):
        question_text = " ".join([
            str(row.get("title") or ""),
            str(row.get("text") or "")
        ]).strip()
        rk = self.idx.recommend(
            qdoc(row["tags"], question_text),
            row["W"],
            exclude=row["user"],
            assigned=self.assigned
        )
        return rk.head(k)
    def template(self, row, mentor):
        topic = (row["tags"] or "").split()[:1]; topic = topic[0] if topic else "your question"; who = self.names.get(row["user"], "there")
        return (f"Hi {who}, welcome to the community! Thanks for asking about {topic}. @{mentor} knows this area well and may be able to help. "
                f"Could you share a little more about what you have already tried? We are glad you are here.")
    def draft(self, row, mentor, strict=False):
        who = str(self.names.get(row["user"], "there"))
        tags = str(row.get("tags") or "").replace("|", " ").split()
        topic = tags[0] if tags else "your question"

        if self.llm.kind != "none":
            msgs = [
                dict(
                    role="system",
                    content=(
                        ("STRICT RETRY: Ask one focused, concise question. Avoid links, promises, multiple questions, or unsupported claims. " if strict else "")
                        + "Generate exactly ONE useful clarifying question "
                        "about the newcomer's technical problem. "
                        "Do not answer the problem. Do not give code. "
                        "Do not write a greeting. Return only one question."
                    )
                ),
                dict(
                    role="user",
                    content=(
                        f"Title: {row['title']}\n"
                        f"Tags: {row['tags']}\n"
                        f"Question: {str(row.get('text', ''))[:300]}\n"
                        "Write one natural question that helps understand "
                        "the problem better."
                    )
                )
            ]

            out = self.llm.chat(msgs, max_new_tokens=60)

            if out:
                out = " ".join(out.split())
                match = re.search(r"([^?]{5,180}\?)", out)

                if match:
                    question = match.group(1).strip().strip('"\' ')

                    words = question.split()
                    safe_question = (
                        5 <= len(words) <= 22
                        and not re.search(
                            r"https?://|www\.|@\w+\.\w+|"
                            r"guarantee|promise|100%",
                            question,
                            re.I
                        )
                    )

                    if safe_question:
                        message = (
                            f"Hi {who}, welcome to the community! "
                            f"Thanks for asking about {topic}. "
                            f"@{mentor} may be able to help. "
                            f"{question} "
                            "We're glad you're here."
                        )

                        if safety_check(message)[0]:
                            return message, False

        # Reliable fallback
        return self.template(row, mentor), True

    # ---- the loop ----
    def run(self, row):
        trace = []; rec = dict(user=int(row["user"]), name=str(self.names.get(row["user"], row["user"])), true_churn=row.get("churn"))
        risk = self.predict_risk(row); trace.append(dict(step="OBSERVE + predict_risk", detail=f"risk = {risk:.2f} (threshold {self.thr:.2f})")); rec["risk"] = risk
        if risk < self.thr:
            rec.update(action="no_action", mentors=[], message=None); trace.append(dict(step="DECIDE", detail="Risk is low -> do nothing")); return rec, trace
        trace.append(dict(step="DECIDE", detail="Risk is high -> reach out"))
        mentors = self.find_mentors(row)
        if mentors.empty:
            rec.update(action="escalate_to_moderator", mentors=[], message=None); trace.append(dict(step="find_mentors", detail="No suitable mentor found -> ask a moderator")); return rec, trace
        rec["mentors"] = mentors[["user", "name", "score", "topic", "recip", "speed", "load"]].round(3).to_dict("records")
        trace.append(dict(step="find_mentors", detail=", ".join(f"@{m['name']} ({m['score']:.2f})" for m in rec["mentors"])))
        best = rec["mentors"][0]; msg, templated = self.draft(row, best["name"]); ok, why = safety_check(msg); retried = False
        trace.append(dict(step="draft_message", detail=msg))
        if not ok:
            retried = True; trace.append(dict(step="safety_check", detail=f"failed: {', '.join(why)} -> retry with stricter prompt"))
            msg, templated = self.draft(row, best["name"], strict=True)
            if not safety_check(msg)[0]:
                msg, templated = self.template(row, best["name"]), True; trace.append(dict(step="fallback", detail="still unsafe -> used safe template"))
        else: trace.append(dict(step="safety_check", detail="passed"))
        self.assigned[best["user"]] += 1
        rec.update(action="send_welcome", message=msg, passed_first_try=not retried, template=bool(templated), needs_human_review=True)
        trace.append(dict(step="log_outcome", detail=f"saved; mentor @{best['name']} now has {self.assigned[best['user']]} assigned this run"))
        return rec, trace

def main(split, n, llm_kind, model, adapter, thr):
    F = read("features_scored.pkl"); F = F[F.split == split]; F = F.sort_values("t0").tail(n)
    ag = Agent(LLM(llm_kind, model, adapter), thr); recs = []
    with open(OUT / "agent_log.jsonl", "w") as f:
        for _, row in F.iterrows():
            rec, _ = ag.run(row); recs.append(rec); f.write(json.dumps(rec, default=str) + "\n")
    R = pd.DataFrame(recs); fl = R[R.action != "no_action"]; lab = R.dropna(subset=["true_churn"])
    s = dict(n_processed=len(R), n_flagged=len(fl), n_messages=int((R.action == "send_welcome").sum()), n_escalated=int((R.action == "escalate_to_moderator").sum()),
             safety_passed_first_try=float(fl.get("passed_first_try", pd.Series(dtype=float)).mean()) if len(fl) else None,
             avg_words=float(np.mean([len(m.split()) for m in R.message.dropna()])) if R.message.notna().any() else None,
             max_mentor_load=int(max(ag.assigned.values())) if ag.assigned else 0, distinct_mentors=len(ag.assigned), llm=llm_kind, threshold=ag.thr)
    if len(lab):
        flg = lab.action != "no_action"; s.update(churn_rate_flagged=float(lab[flg].true_churn.mean()) if flg.any() else None,
                                                  churn_rate_not_flagged=float(lab[~flg].true_churn.mean()) if (~flg).any() else None)
    save_json("agent_summary.json", s); print(json.dumps(s, indent=1))
    ex = next((r for r in recs if r.get("message")), None)
    if ex: print("\nExample:", ex["name"], f"risk={ex['risk']:.2f}\n", ex["message"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--llm", default="none", choices=["none", "ollama", "hf"]); ap.add_argument("--model", default=None); ap.add_argument("--adapter", default=None)
    ap.add_argument("--thr", type=float, default=None); a = ap.parse_args(); ensure(); main(a.split, a.n, a.llm, a.model, a.adapter, a.thr)
