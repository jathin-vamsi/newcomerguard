"""Mentor scoring: who is the best existing member to help a given newcomer question?
   score = topic match + reciprocity + reply speed + activity - overload penalty (past data only)."""
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from config import *
from common import *

def qdoc(tags, title): return ((tags or "") + " ") * 3 + (title or "")

class MentorIndex:
    def __init__(self):
        self.ev = read("events.pkl"); self.q = read("questions.pkl").reset_index(drop=True)
        self.names = read("users.pkl").set_index("Id").DisplayName.to_dict()
        self.vec = TfidfVectorizer(sublinear_tf=True)
        self.Q = self.vec.fit_transform([qdoc(a, b) for a, b in zip(self.q.tags, self.q.title)])
        self.qidx = pd.Series(np.arange(len(self.q)), index=self.q.root.values)
        self.qtime = pd.Series(self.q.time.values, index=self.q.root.values)
        self.newcomers = set(read("newcomers.pkl").user); self.times = self.ev.time.values

    def recommend(self, qtext, t, exclude=None, assigned=None, n_pool=300):
        """Returns all candidates ranked best-first (take .head(TOP_K))."""
        t = pd.Timestamp(t); W = MENTOR_W
        lo = np.searchsorted(self.times, np.datetime64(t - pd.Timedelta(days=90)), "left")
        hi = np.searchsorted(self.times, np.datetime64(t), "left")
        s = self.ev.iloc[lo:hi]; r = s[(s.kind != "question") & (s.user != exclude)]
        cnt30 = r[r.time >= t - pd.Timedelta(days=30)].groupby("user").size().sort_values(ascending=False).head(n_pool)
        if cnt30.empty: return pd.DataFrame()
        pool = cnt30.index; r = r[r.user.isin(pool)]; ci = pd.Series(np.arange(len(pool)), index=pool)
        rr = r[r.root.isin(self.qidx.index)]
        Mx = sparse.csr_matrix((np.ones(len(rr)), (ci[rr.user].values, self.qidx[rr.root].values)), shape=(len(pool), self.Q.shape[0]))
        prof = Mx @ self.Q; qv = self.vec.transform([qtext])
        den = np.sqrt(prof.multiply(prof).sum(1)).A1 * np.sqrt(qv.multiply(qv).sum()) + 1e-9
        topic = (prof @ qv.T).toarray().ravel() / den
        se = s[s.is_edge][["user", "target"]].drop_duplicates(); se["target"] = se.target.astype(int)
        both = se.merge(se.rename(columns={"user": "target", "target": "user"}), on=["user", "target"])
        recip = (both.groupby("user").size() / se.groupby("user").size()).reindex(pool).fillna(0).values
        d = rr.assign(h=(rr.time.values - self.qtime[rr.root].values) / np.timedelta64(1, "h")); d = d[d.h >= 0]
        speed = (1 / (1 + d.groupby("user").h.median() / 6)).reindex(pool).fillna(0).values
        act = np.log1p(cnt30.values) / np.log1p(cnt30.max())
        r7 = r[(r.time >= t - pd.Timedelta(days=7)) & r.target.isin(self.newcomers)].groupby("user").size().reindex(pool).fillna(0)
        if assigned: r7 = r7 + pd.Series({u: assigned.get(u, 0) for u in pool})
        load = (r7 / (r7 + 5)).values
        score = W["topic"] * topic + W["recip"] * recip + W["speed"] * speed + W["act"] * act - W["load"] * load
        out = pd.DataFrame(dict(user=pool, name=[str(self.names.get(u, u)) for u in pool], score=score, topic=topic, recip=recip, speed=speed, act=act, load=load))
        return out.sort_values("score", ascending=False).reset_index(drop=True)
