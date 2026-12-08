"""STEP 2: build the interaction network with NetworkX, compute SNA features for every newcomer
   (using only past data), and export the full graph for Gephi."""
import numpy as np, pandas as pd, networkx as nx
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import *
from common import *

def main():
    ev, nc, users = read("events.pkl"), read("newcomers.pkl"), read("users.pkl")
    ed = ev[ev.is_edge].copy(); ed["target"] = ed.target.astype(int)
    start, end = ev.time.min(), ev.time.max()
    # ---- activity features (first 14 days) ----
    own = ev.merge(nc[["user", "t0", "W"]], on="user"); own = own[own.time <= own.W]
    kinds = own.groupby(["user", "kind"]).size().unstack(fill_value=0)
    f = pd.DataFrame(index=nc.user)
    f["n_events"] = own.groupby("user").size()
    for k, c in [("question", "n_questions"), ("answer", "n_answers"), ("comment", "n_comments")]:
        f[c] = kinds[k] if k in kinds else 0
    f["active_days"] = own.groupby("user").time.apply(lambda s: s.dt.normalize().nunique())
    # ---- who replied to the newcomer / whom the newcomer replied to ----
    recv = ed.rename(columns={"user": "resp", "target": "user"}).merge(nc[["user", "t0", "W"]], on="user")
    recv = recv[recv.time <= recv.W]
    resp_sets = recv.groupby("user").resp.apply(set)
    f["n_replies_received"] = recv.groupby("user").size()
    first_reply = recv.groupby("user").time.min()
    sent = own[own.is_edge]; tgt_sets = sent.groupby("user").target.apply(lambda s: set(s.astype(int)))
    f = f.fillna(0)
    nc = nc.set_index("user"); f = f.join(nc[["t0", "W", "title", "tags", "text", "has_code"]])
    f["got_reply"] = f.index.map(lambda u: int(u in first_reply.index))
    f["ttfr_h"] = [((first_reply[u] - f.t0[u]).total_seconds() / 3600) if u in first_reply.index else OBS_DAYS * 24.0 for u in f.index]
    f["q_len"] = f.text.str.split().str.len(); f["title_len"] = f.title.str.split().str.len(); f["q_n_tags"] = f.tags.str.split().str.len()
    f["has_code"] = f.has_code.astype(int)
    R = {u: resp_sets.get(u, set()) for u in f.index}; T = {u: tgt_sets.get(u, set()) for u in f.index}
    f["in_degree"] = [len(R[u]) for u in f.index]; f["out_degree"] = [len(T[u]) for u in f.index]
    f["reciprocity"] = [len(R[u] & T[u]) / max(1, len(R[u] | T[u])) for u in f.index]
    # ---- network features from monthly snapshots (strictly before the observation window ends) ----
    snap_idx = ((f.W - start).dt.total_seconds() // (SNAP_DAYS * 86400)).astype(int)
    cols = {c: [0.0] * len(f) for c in ["ego_clustering", "nbr_pr_mean", "nbr_pr_max", "nbr_core_mean", "nbr_core_max", "nbr_deg_mean"]}
    pos = {u: i for i, u in enumerate(f.index)}
    G, U = nx.DiGraph(), nx.Graph(); ed = ed.sort_values("time"); ptr = 0; times = ed.time.values
    for j in range(int(snap_idx.max()) + 1):
        B = np.datetime64(start + pd.Timedelta(days=SNAP_DAYS * j))
        nxt = np.searchsorted(times, B, side="right")
        for u, t in zip(ed.user.values[ptr:nxt], ed.target.values[ptr:nxt]):
            if G.has_edge(u, t): G[u][t]["weight"] += 1
            else: G.add_edge(u, t, weight=1)
            U.add_edge(u, t)
        ptr = nxt
        who = f.index[snap_idx.values == j]
        if len(who) == 0 or G.number_of_nodes() == 0: continue
        pr = nx.pagerank(G, weight="weight", max_iter=100); core = nx.core_number(U); N = G.number_of_nodes()
        for u in who:
            nb = [n for n in (R[u] | T[u]) if n in U]; i = pos[u]
            if not nb: continue
            p = [pr[n] * N for n in nb]; c = [core[n] for n in nb]; dg = [U.degree(n) for n in nb]
            k = len(nb); dens = U.subgraph(nb).number_of_edges() / (k * (k - 1) / 2) if k > 1 else 0.0
            cols["ego_clustering"][i] = dens; cols["nbr_pr_mean"][i] = np.mean(p); cols["nbr_pr_max"][i] = max(p)
            cols["nbr_core_mean"][i] = np.mean(c); cols["nbr_core_max"][i] = max(c); cols["nbr_deg_mean"][i] = np.mean(dg)
    for c, v in cols.items(): f[c] = v
    out = f[ACTIVITY + SOCIAL].copy().astype(float)
    out = out.join(nc[["t0", "W", "q_root", "title", "tags", "text", "churn", "split"]]).reset_index()
    write(out, "features.pkl"); print("features:", out.shape)
    # ---- full graph for Gephi + statistics ----
    G, U = nx.DiGraph(), nx.Graph()
    for u, t in zip(ed.user.values, ed.target.values):
        if G.has_edge(u, t): G[u][t]["weight"] += 1
        else: G.add_edge(u, t, weight=1)
        U.add_edge(u, t)
    pr = nx.pagerank(G, weight="weight"); core = nx.core_number(U)
    comms = nx.community.louvain_communities(U, seed=SEED); mod = nx.community.modularity(U, comms)
    cid = {n: i for i, c in enumerate(sorted(comms, key=len, reverse=True)) for n in c}
    names = users.set_index("Id").DisplayName.to_dict(); ch = nc.churn.to_dict()
    for n in G.nodes:
        G.nodes[n].update(label=str(names.get(n, n)), pagerank=float(pr[n]), kcore=int(core.get(n, 0)), community=int(cid.get(n, -1)),
                          is_newcomer=int(n in ch), churn=float(ch[n]) if n in ch and ch[n] == ch[n] else -1.0)
    nx.write_gexf(G, str(OUT / "graph.gexf"))
    pd.DataFrame([dict(Id=n, **{k: v for k, v in d.items()}) for n, d in G.nodes(data=True)]).to_csv(OUT / "nodes.csv", index=False)
    pd.DataFrame([dict(Source=a, Target=b, Weight=d["weight"]) for a, b, d in G.edges(data=True)]).to_csv(OUT / "edges.csv", index=False)
    cc = max(nx.connected_components(U), key=len)
    top = sorted(pr.items(), key=lambda x: -x[1])[:10]
    stats = dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(), density=nx.density(G), avg_degree=2 * U.number_of_edges() / U.number_of_nodes(),
                 largest_component=len(cc), communities=len(comms), modularity=mod,
                 top_pagerank=[dict(user=int(n), name=str(names.get(n, n)), pagerank=float(s)) for n, s in top])
    save_json("graph_stats.json", stats); print({k: v for k, v in stats.items() if k != "top_pagerank"})
    # ---- picture of the network ----
    top_nodes = sorted(cc, key=lambda n: -U.degree(n))[:300]; S = U.subgraph(top_nodes)
    pos_ = nx.spring_layout(S, seed=SEED, k=0.25); cm = plt.get_cmap("tab20")
    plt.figure(figsize=(8, 6)); nx.draw_networkx_edges(S, pos_, alpha=0.12, width=0.5)
    nx.draw_networkx_nodes(S, pos_, node_size=[20 + 4000 * pr[n] for n in S], node_color=[cm(cid[n] % 20) for n in S], linewidths=0)
    plt.title(f"Interaction network (top 300 users) - {len(comms)} communities, node size = PageRank"); plt.axis("off"); plt.tight_layout()
    plt.savefig(FIG / "network.png", dpi=160); plt.close()

if __name__ == "__main__":
    ensure(); main()
