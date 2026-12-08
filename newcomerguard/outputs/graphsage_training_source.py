"""OPTIONAL STEP 3b (needs torch + torch_geometric): GraphSAGE churn model.
   The graph only contains interactions that happened inside each newcomer's first 14 days (no label leakage)."""
import argparse, copy, numpy as np, pandas as pd, torch, torch.nn as nn
from torch_geometric.nn import SAGEConv
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, accuracy_score, roc_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import *
from common import *

class SAGE(nn.Module):
    def __init__(s, d, h=64):
        super().__init__(); s.c1, s.c2, s.out, s.dp = SAGEConv(d, h), SAGEConv(h, h), nn.Linear(h, 1), nn.Dropout(0.3)
    def forward(s, x, e):
        x = s.dp(torch.relu(s.c1(x, e))); x = s.dp(torch.relu(s.c2(x, e))); return s.out(x).squeeze(-1)

def main(epochs, hidden):
    torch.manual_seed(SEED); np.random.seed(SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F, ev = read("features_scored.pkl"), read("events.pkl"); ALL = ACTIVITY + SOCIAL
    ids = sorted(set(ev.user) | set(ev.target.dropna().astype(int))); uid = {u: i for i, u in enumerate(ids)}; N = len(ids)
    ed = ev[ev.is_edge].copy(); ed["target"] = ed.target.astype(int); far = pd.Timestamp("2262-01-01")
    Wmap = F.set_index("user").W.to_dict()
    ed["bound"] = np.minimum(ed.user.map(Wmap).fillna(far).values, ed.target.map(Wmap).fillna(far).values)
    ed = ed[ed.time <= ed.bound]
    L = F[F.split != "live"]; mu, sd = L[L.split == "train"][ALL].mean(), L[L.split == "train"][ALL].std().replace(0, 1)
    Z = ((F[ALL] - mu) / sd).fillna(0).values.astype(np.float32); pos = np.array([uid[u] for u in F.user])
    def graph(split):
        cap = F[F.split == split].W.max(); e = ed[ed.time <= cap]
        a = np.array([uid[u] for u in e.user]); b = np.array([uid[u] for u in e.target])
        ei = torch.tensor(np.vstack([np.r_[a, b], np.r_[b, a]]), dtype=torch.long)
        deg = np.bincount(np.r_[a, b], minlength=N).astype(np.float32)
        X = np.zeros((N, len(ALL) + 2), np.float32); X[pos, :len(ALL)] = Z; X[pos, len(ALL)] = 1; X[:, len(ALL) + 1] = np.log1p(deg)
        return torch.tensor(X).to(dev), ei.to(dev)
    G = {s: graph(s) for s in ("train", "val", "test")}
    nodes = {s: torch.tensor([uid[u] for u in L[L.split == s].user]).to(dev) for s in G}
    y = {s: torch.tensor(L[L.split == s].churn.values, dtype=torch.float32).to(dev) for s in G}
    m = SAGE(len(ALL) + 2, hidden).to(dev); opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=5e-4)
    pw = torch.tensor((y["train"] == 0).sum().item() / max(1, (y["train"] == 1).sum().item())).to(dev); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, bad, state, best_epoch = 0, 0, None, -1
    def prob(s):
        m.eval()
        with torch.no_grad(): return torch.sigmoid(m(*G[s])[nodes[s]]).cpu().numpy()
    for ep in range(epochs):
        m.train(); opt.zero_grad(); loss = lossf(m(*G["train"])[nodes["train"]], y["train"]); loss.backward(); opt.step()
        auc = roc_auc_score(y["val"].cpu().numpy(), prob("val"))
        if auc > best:
            best, bad, state = auc, 0, copy.deepcopy(m.state_dict())
            best_epoch = ep
        else:
            bad += 1
        if ep % 10 == 0: print(f"epoch {ep:3d} loss {loss.item():.3f} val AUC {auc:.3f}")
        if bad >= 30: break
    m.load_state_dict(state); yv, pv, yt, pt = y["val"].cpu().numpy(), prob("val"), y["test"].cpu().numpy(), prob("test")
    ts = np.linspace(0.05, 0.95, 91); thr = float(ts[np.argmax([f1_score(yv, pv >= t) for t in ts])]); b = pt >= thr
    res = dict(auc=roc_auc_score(yt, pt), pr_auc=average_precision_score(yt, pt), f1=f1_score(yt, b), precision=precision_score(yt, b, zero_division=0),
               recall=recall_score(yt, b), accuracy=accuracy_score(yt, b), threshold=thr)
    checkpoint = {
        "state_dict": m.state_dict(),
        "best_validation_auc": float(best),
        "best_epoch": int(best_epoch + 1),
        "hidden_dim": int(hidden),
        "input_dim": int(len(ALL) + 2),
        "feature_columns": list(ALL),
        "feature_mean": {str(k): float(v) for k, v in mu.items()},
        "feature_std": {str(k): float(v) for k, v in sd.items()},
        "node_ids": [int(u) for u in ids],
        "threshold": float(thr),
        "seed": int(SEED),
    }
    torch.save(checkpoint, OUT / "graphsage_best_state.pt")
    metrics = load_json("metrics.json", {})
    metrics.setdefault("churn", {})["GraphSAGE"] = res
    save_json("metrics.json", metrics)
    print(res)
    P = read("test_preds.pkl"); P["GraphSAGE"] = pd.Series(pt, index=L[L.split == "test"].user.values).reindex(P.user).values; write(P, "test_preds.pkl")
    plt.figure(figsize=(5.5, 4.5))
    for n, c in zip([k for k in P.columns if k not in ("user", "y")], ["#9aa5b1", "#e0a030", "#0f9d8a", "#14213d"]):
        fp, tp, _ = roc_curve(P.y, P[n]); plt.plot(fp, tp, color=c, lw=2, label=f"{n} (AUC {roc_auc_score(P.y, P[n]):.2f})")
    plt.plot([0, 1], [0, 1], "--", color="#9aa5b1"); plt.legend(fontsize=7, loc="lower right"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC: all models incl. GraphSAGE"); plt.tight_layout(); plt.savefig(FIG / "roc_all_models.png", dpi=160)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--hidden", type=int, default=64)
    a = ap.parse_args(); ensure(); main(a.epochs, a.hidden)
