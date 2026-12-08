"""STEP 1: read Stack Exchange XML -> events table, newcomers table, churn labels."""
import re, html, argparse, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from config import *
from common import *

def rows(path, keep):
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "row":
            yield {k: el.attrib.get(k) for k in keep}
            el.clear()

def clean(s, n=600):
    s = html.unescape(re.sub(r"<[^>]+>", " ", s or ""))
    return re.sub(r"\s+", " ", s).strip()[:n]

def find_raw(p):
    p = Path(p)
    for d in [p] + [x for x in p.glob("*") if x.is_dir()]:
        if (d / "Posts.xml").exists(): return d
    raise SystemExit(f"Posts.xml not found in {p}. Put Users.xml, Posts.xml, Comments.xml there.")

def main(raw):
    ensure(); d = find_raw(raw); print("reading", d)
    users = pd.DataFrame(rows(d / "Users.xml", ["Id", "Reputation", "CreationDate", "DisplayName"]))
    users["Id"] = users.Id.astype(int); users["Reputation"] = pd.to_numeric(users.Reputation, errors="coerce")
    P = pd.DataFrame(rows(d / "Posts.xml", ["Id", "PostTypeId", "ParentId", "OwnerUserId", "CreationDate", "Tags", "Title", "Body"]))
    P = P[P.PostTypeId.isin(["1", "2"])].copy()
    P["Id"] = P.Id.astype(int); P["kind"] = np.where(P.PostTypeId == "1", "question", "answer")
    P["ParentId"] = pd.to_numeric(P.ParentId, errors="coerce"); P["owner"] = pd.to_numeric(P.OwnerUserId, errors="coerce")
    P["time"] = pd.to_datetime(P.CreationDate); P["root"] = np.where(P.kind == "question", P.Id, P.ParentId)
    P["has_code"] = P.Body.fillna("").str.contains("<code>").astype(int)
    P["tags"] = P.Tags.fillna("").str.replace("><", " ").str.replace("<", "").str.replace(">", "")
    P["text"] = P.Body.map(clean); P["title"] = P.Title.fillna("")
    C = pd.DataFrame(rows(d / "Comments.xml", ["Id", "PostId", "UserId", "CreationDate", "Text"]))
    C["PostId"] = C.PostId.astype(int); C["user"] = pd.to_numeric(C.UserId, errors="coerce")
    C["time"] = pd.to_datetime(C.CreationDate); C["text"] = C.Text.map(clean)
    owner = P.set_index("Id").owner; root = P.set_index("Id").root
    # events: question / answer / comment, with "who is being replied to" (target)
    q = P[P.kind == "question"]
    a = P[P.kind == "answer"]
    ev_q = pd.DataFrame(dict(user=q.owner, time=q.time, kind="question", target=np.nan, root=q.Id, text=""))
    ev_a = pd.DataFrame(dict(user=a.owner, time=a.time, kind="answer", target=a.ParentId.map(owner), root=a.ParentId, text=a.text))
    ev_c = pd.DataFrame(dict(user=C.user, time=C.time, kind="comment", target=C.PostId.map(owner), root=C.PostId.map(root), text=C.text))
    ev = pd.concat([ev_q, ev_a, ev_c]).dropna(subset=["user", "root"])
    ev = ev[ev.user > 0].copy(); ev["user"] = ev.user.astype(int); ev["root"] = ev.root.astype(int)
    ev["is_edge"] = ev.target.notna() & (ev.target != ev.user) & (ev.target > 0)
    ev = ev.sort_values("time").reset_index(drop=True)
    # newcomers = users whose very first activity is a question
    first = ev.groupby("user").time.min().rename("t0")
    fq = ev[ev.kind == "question"].merge(first, left_on="user", right_index=True)
    fq = fq[fq.time == fq.t0].drop_duplicates("user")
    qinfo = P.set_index("Id")[["title", "tags", "text", "has_code"]]
    nc = fq[["user", "t0", "root"]].rename(columns={"root": "q_root"}).join(qinfo, on="q_root")
    nc["W"] = nc.t0 + pd.Timedelta(days=OBS_DAYS)
    start, end = ev.time.min(), ev.time.max()
    nc = nc[nc.t0 >= start + pd.Timedelta(days=WARMUP_DAYS)].copy()
    m = ev[["user", "time"]].merge(nc[["user", "t0"]], on="user")
    m["day"] = (m.time - m.t0).dt.total_seconds() / 86400
    late = m[(m.day > CHURN_FROM) & (m.day <= CHURN_TO)].groupby("user").size()
    nc["late"] = nc.user.map(late).fillna(0)
    nc["churn"] = (nc.late == 0).astype(float)
    live = nc.t0 + pd.Timedelta(days=CHURN_TO) > end            # label not observable yet
    nc.loc[live, "churn"] = np.nan
    lab = nc[~live].sort_values("t0")
    cut1, cut2 = lab.t0.quantile(0.6), lab.t0.quantile(0.8)
    nc["split"] = np.where(live, "live", np.where(nc.t0 <= cut1, "train", np.where(nc.t0 <= cut2, "val", "test")))
    nc = nc[nc.W <= end].copy()                                  # need a complete 14-day window
    write(ev, "events.pkl"); write(nc.drop(columns=["late"]).reset_index(drop=True), "newcomers.pkl")
    write(users, "users.pkl"); write(q[["Id", "owner", "time", "title", "tags"]].rename(columns={"Id": "root"}), "questions.pkl")
    s = dict(site=Path(d).name, n_users=int(ev.user.nunique()), n_events=len(ev), n_edges_raw=int(ev.is_edge.sum()),
             n_newcomers=len(nc), n_labeled=int((nc.split != "live").sum()), n_live=int((nc.split == "live").sum()),
             churn_rate=float(nc.churn.mean()), start=str(start.date()), end=str(end.date()),
             split_counts=nc.split.value_counts().to_dict())
    save_json("data_summary.json", s); print(s)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=str(RAW)); main(ap.parse_args().raw)
