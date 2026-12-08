"""STEP 4: evaluate mentor matching on the held-out newest users (test split).
   (a) Does our score rank the people who ACTUALLY replied near the top?  (b) Do newcomers answered by a recommended mentor stay more?"""
import numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import *
from common import *
from mentors import MentorIndex, qdoc

def boot(x, n=1000, rng=np.random.default_rng(SEED)):
    x = np.asarray(x, float)
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]; return (x.mean(), *np.percentile(b, [2.5, 97.5]))

def main(max_n=1500):
    F = read("features_scored.pkl"); F = F[F.split == "test"]; idx = MentorIndex(); ev = idx.ev
    F = F.sample(min(max_n, len(F)), random_state=SEED)
    rep = ev[(ev.kind != "question") & ev.is_edge].copy(); rep["target"] = rep.target.astype(int)
    rep = rep.merge(F[["user", "q_root", "W"]].rename(columns={"user": "target"}), on="target")
    rep = rep[(rep.root == rep.q_root) & (rep.time <= rep.W)].sort_values("time").drop_duplicates("target")
    first = rep.set_index("target")[["user", "time"]].rename(columns={"user": "responder", "time": "rtime"})
    rows = []
    for r in F.itertuples():
        rk = idx.recommend(qdoc(r.tags, r.title), r.t0, exclude=r.user)
        resp = first.responder.get(r.user, np.nan); pos = np.nan; pool = len(rk)
        if resp == resp and pool: 
            hit = np.where(rk.user.values == resp)[0]; pos = hit[0] + 1 if len(hit) else np.nan
        rows.append(dict(user=r.user, answered=resp == resp, pool=pool, pos=pos, churn=r.churn, q_len=r.q_len, title_len=r.title_len,
                         q_n_tags=r.q_n_tags, has_code=r.has_code, delay=r.ttfr_h))
    D = pd.DataFrame(rows); A = D[D.answered & (D.pool > 0)].copy()
    res = dict(n_eval=len(D), n_answered=int(len(A)), coverage=float(A.pos.notna().mean()) if len(A) else 0.0)
    ks = [1, 3, 10]; ours, rand = [], []
    for k in ks:
        ours.append(float((A.pos <= k).mean())); rand.append(float(np.where(A.pos.notna(), np.minimum(k, A.pool) / A.pool, 0).mean()))
        res[f"hit@{k}"] = ours[-1]; res[f"random_hit@{k}"] = rand[-1]
    A["matched"] = (A.pos <= TOP_K).astype(int); A["retained"] = 1 - A.churn
    groups = {"No reply": 1 - D[~D.answered].churn, "Replied by other member": A[A.matched == 0].retained, "Replied by recommended mentor": A[A.matched == 1].retained}
    res["retention"] = {k: dict(zip(["rate", "lo", "hi"], map(float, boot(v))), n=int(len(v))) for k, v in groups.items()}
    try:
        X = pd.DataFrame(dict(matched=A.matched, q_len=np.log1p(A.q_len), title_len=A.title_len, tags=A.q_n_tags, code=A.has_code, delay=np.log1p(A.delay)))
        m = sm.Logit(A.retained, sm.add_constant(X)).fit(disp=0); ci = m.conf_int().loc["matched"]
        res.update(odds_ratio=float(np.exp(m.params["matched"])), or_lo=float(np.exp(ci[0])), or_hi=float(np.exp(ci[1])))
    except Exception as e:
        res["odds_ratio_error"] = str(e)[:80]
    save_json("metrics.json", dict(mentors=res))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); x = np.arange(3)
    ax[0].bar(x - .2, ours, .4, color="#0f9d8a", label="Our mentor score"); ax[0].bar(x + .2, rand, .4, color="#9aa5b1", label="Random")
    ax[0].set_xticks(x, [f"Hit@{k}" for k in ks]); ax[0].set_ylim(0, max(ours + rand + [.1]) * 1.25); ax[0].legend(); ax[0].set_title("Does the score find who really replies?")
    for i, v in enumerate(ours): ax[0].text(i - .2, v + .005, f"{v:.2f}", ha="center", fontsize=8)
    g = res["retention"]; names = list(g); rate = [g[n]["rate"] for n in names]
    err = [[g[n]["rate"] - g[n]["lo"] for n in names], [g[n]["hi"] - g[n]["rate"] for n in names]]
    ax[1].bar(range(3), rate, yerr=err, color=["#9aa5b1", "#e0a030", "#0f9d8a"], capsize=4); ax[1].set_xticks(range(3), [n.replace(" by ", "\nby ") for n in names], fontsize=8)
    for i, n in enumerate(names): ax[1].text(i, 0.02, f"n={g[n]['n']}", ha="center", color="white", fontsize=8)
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("Share who stayed"); ax[1].set_title("Retention (past data, not proof of cause)")
    plt.tight_layout(); plt.savefig(FIG / "mentor_eval.png", dpi=160); plt.close(); print(res)

if __name__ == "__main__":
    ensure(); main()
