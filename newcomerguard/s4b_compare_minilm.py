import json, time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse
from sentence_transformers import SentenceTransformer
from config import *
from common import *
from mentors import MentorIndex, qdoc

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path("data/work/question_embeddings_minilm.npz")
MAX_EVAL = 1500
N_POOL = 300

def clean(x):
    return "" if pd.isna(x) else str(x)

def minilm_recommend(idx, E, query_vec, t, exclude=None):
    t = pd.Timestamp(t)
    lo = np.searchsorted(
        idx.times, np.datetime64(t - pd.Timedelta(days=90)), "left"
    )
    hi = np.searchsorted(idx.times, np.datetime64(t), "left")

    s = idx.ev.iloc[lo:hi]
    r = s[(s.kind != "question") & (s.user != exclude)]

    cnt30 = (
        r[r.time >= t - pd.Timedelta(days=30)]
        .groupby("user").size()
        .sort_values(ascending=False).head(N_POOL)
    )
    if cnt30.empty:
        return pd.DataFrame()

    pool = cnt30.index
    r = r[r.user.isin(pool)]
    ci = pd.Series(np.arange(len(pool)), index=pool)

    rr = r[r.root.isin(idx.qidx.index)]
    if len(rr):
        row_ids = ci.loc[rr.user].to_numpy(dtype=np.int64)
        col_ids = idx.qidx.loc[rr.root].to_numpy(dtype=np.int64)

        Mx = sparse.csr_matrix(
            (np.ones(len(rr), dtype=np.float32), (row_ids, col_ids)),
            shape=(len(pool), E.shape[0]),
            dtype=np.float32
        )
        profiles = np.asarray(Mx @ E, dtype=np.float32)
    else:
        profiles = np.zeros((len(pool), E.shape[1]), dtype=np.float32)

    qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    den = np.linalg.norm(profiles, axis=1) * np.linalg.norm(qv)
    topic = (profiles @ qv) / (den + 1e-9)

    # Same non-semantic mentor features as the existing TF-IDF system
    se = s[s.is_edge][["user", "target"]].drop_duplicates()
    se["target"] = se.target.astype(int)
    both = se.merge(
        se.rename(columns={"user": "target", "target": "user"}),
        on=["user", "target"]
    )
    recip = (
        both.groupby("user").size() / se.groupby("user").size()
    ).reindex(pool).fillna(0).values

    d = rr.assign(
        h=(rr.time.values - idx.qtime[rr.root].values)
        / np.timedelta64(1, "h")
    )
    d = d[d.h >= 0]
    speed = (
        1 / (1 + d.groupby("user").h.median() / 6)
    ).reindex(pool).fillna(0).values

    act = np.log1p(cnt30.values) / np.log1p(cnt30.max())

    r7 = (
        r[(r.time >= t - pd.Timedelta(days=7))
          & r.target.isin(idx.newcomers)]
        .groupby("user").size()
        .reindex(pool).fillna(0)
    )
    load = (r7 / (r7 + 5)).values

    W = MENTOR_W
    score = (
        W["topic"] * topic
        + W["recip"] * recip
        + W["speed"] * speed
        + W["act"] * act
        - W["load"] * load
    )

    return pd.DataFrame({
        "user": pool,
        "score": score,
        "topic": topic,
        "recip": recip,
        "speed": speed,
        "act": act,
        "load": load,
    }).sort_values("score", ascending=False).reset_index(drop=True)


def summarize(D, method):
    A = D[D.answered & (D.pool > 0)].copy()
    result = {
        "n_eval": int(len(D)),
        "n_answered": int(len(A)),
        "coverage": float(A.pos.notna().mean()) if len(A) else 0.0,
    }

    for k in [1, 3, 10]:
        result[f"hit@{k}"] = float((A.pos <= k).mean()) if len(A) else 0.0
        random_hit = (
            np.where(
                A.pos.notna(),
                np.minimum(k, A.pool) / A.pool,
                0
            ).mean() if len(A) else 0.0
        )
        result[f"random_hit@{k}"] = float(random_hit)

    result["mrr"] = float(
        (1 / A.pos).fillna(0).mean()
    ) if len(A) else 0.0

    return result


def main():
    start = time.perf_counter()
    ensure()

    print("Loading existing TF-IDF mentor index...")
    idx = MentorIndex()

    # Align saved question embeddings with MentorIndex question order
    cache = np.load(CACHE)
    cache_roots = cache["roots"].astype(np.int64)
    cache_E = cache["embeddings"].astype(np.float32)

    root_to_row = {int(root): i for i, root in enumerate(cache_roots)}
    q_roots = idx.q.root.astype(np.int64).to_numpy()

    missing = [int(root) for root in q_roots if int(root) not in root_to_row]
    if missing:
        raise ValueError(f"{len(missing)} question roots missing from embedding cache")

    E = cache_E[[root_to_row[int(root)] for root in q_roots]]
    if not np.isfinite(E).all():
        raise ValueError("Embedding cache contains invalid values")

    F = read("features_scored.pkl")
    F = F[F.split == "test"].sample(
        min(MAX_EVAL, len(F[F.split == "test"])),
        random_state=SEED
    ).reset_index(drop=True)

    # Identify the actual first responder, exactly as in s4_mentors.py
    ev = idx.ev
    rep = ev[(ev.kind != "question") & ev.is_edge].copy()
    rep["target"] = rep.target.astype(int)
    rep = rep.merge(
        F[["user", "q_root", "W"]].rename(columns={"user": "target"}),
        on="target"
    )
    rep = rep[
        (rep.root == rep.q_root) & (rep.time <= rep.W)
    ].sort_values("time").drop_duplicates("target")

    first = rep.set_index("target")[
        ["user", "time"]
    ].rename(columns={"user": "responder", "time": "rtime"})

    query_docs = [
        qdoc(clean(row.tags), clean(row.title))
        for row in F.itertuples()
    ]

    print("Encoding newcomer queries with MiniLM...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    query_vectors = model.encode(
        query_docs,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype(np.float32)

    rows = {"TF-IDF": [], "MiniLM": []}

    for i, row in enumerate(F.itertuples()):
        text = query_docs[i]
        actual = first.responder.get(row.user, np.nan)
        answered = pd.notna(actual)

        tfidf_rank = idx.recommend(text, row.t0, exclude=row.user)
        mini_rank = minilm_recommend(
            idx, E, query_vectors[i], row.t0, exclude=row.user
        )

        for method, ranking in [
            ("TF-IDF", tfidf_rank),
            ("MiniLM", mini_rank)
        ]:
            pos = np.nan
            if answered and len(ranking):
                found = np.where(ranking.user.to_numpy() == actual)[0]
                if len(found):
                    pos = int(found[0] + 1)

            rows[method].append({
                "user": int(row.user),
                "answered": bool(answered),
                "pool": int(len(ranking)),
                "pos": pos,
                "churn": int(row.churn),
            })

        if (i + 1) % 100 == 0:
            print(f"Evaluated {i+1}/{len(F)} newcomers")

    details = []
    results = {}

    for method, data in rows.items():
        D = pd.DataFrame(data)
        results[method] = summarize(D, method)
        D["method"] = method
        details.append(D)

    details = pd.concat(details, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    details.to_csv(OUT / "mentor_similarity_ranks.csv", index=False)

    result = {
        "embedding_model": MODEL_NAME,
        "evaluation_users": int(len(F)),
        "candidate_pool": N_POOL,
        "mentor_weights": MENTOR_W,
        "results": results,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }

    with open(OUT / "mentor_similarity_comparison.json", "w") as f:
        json.dump(result, f, indent=2, default=float)

    print("\n========== TF-IDF vs MINILM ==========")
    print(pd.DataFrame(results).T.round(4).to_string())
    print("\nElapsed:", result["elapsed_seconds"], "seconds")
    print("Saved: outputs/mentor_similarity_comparison.json")
    print("Saved: outputs/mentor_similarity_ranks.csv")
    print("Existing metrics.json was not modified.")


if __name__ == "__main__":
    main()
