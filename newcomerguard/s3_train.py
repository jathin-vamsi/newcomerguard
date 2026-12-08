"""STEP 3: train the churn models (LogReg, XGBoost activity-only, XGBoost + network features),
   evaluate on the newest users (chronological split) and draw all result graphs."""
import numpy as np, pandas as pd, xgboost as xgb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score, recall_score,
                             accuracy_score, roc_curve, precision_recall_curve, confusion_matrix)
from config import *
from common import *

def best_thr(y, p):
    ts = np.linspace(0.05, 0.95, 91); return float(ts[np.argmax([f1_score(y, p >= t) for t in ts])])

def scores(y, p, thr):
    b = p >= thr
    return dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), f1=f1_score(y, b),
                precision=precision_score(y, b, zero_division=0), recall=recall_score(y, b), accuracy=accuracy_score(y, b), threshold=thr)

def make_xgb(y):
    return xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                             early_stopping_rounds=30, scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()), random_state=SEED)

def main():
    F = read("features.pkl"); L = F[F.split != "live"].copy()
    tr, va, te = (L[L.split == s] for s in ("train", "val", "test"))
    Y = lambda d: d.churn.values.astype(int)
    ALL = ACTIVITY + SOCIAL; preds = {"user": te.user.values, "y": Y(te)}; M = {}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(tr[ALL].fillna(0), Y(tr))
    models = {"Logistic Regression (all features)": (lr, ALL)}
    for name, cols in [("XGBoost (activity only)", ACTIVITY), ("XGBoost + network features", ALL)]:
        m = make_xgb(Y(tr)); m.fit(tr[cols], Y(tr), eval_set=[(va[cols], Y(va))], verbose=False); models[name] = (m, cols)
    for name, (m, cols) in models.items():
        thr = best_thr(Y(va), m.predict_proba(va[cols].fillna(0))[:, 1]); p = m.predict_proba(te[cols].fillna(0))[:, 1]
        M[name] = scores(Y(te), p, thr); preds[name] = p
    main_name = "XGBoost + network features"; main_m = models[main_name][0]; thr = M[main_name]["threshold"]
    F["risk"] = main_m.predict_proba(F[ALL].fillna(0))[:, 1]; write(F, "features_scored.pkl")
    main_m.save_model(str(OUT / "xgb_full.json")); write(pd.DataFrame(preds), "test_preds.pkl")
    save_json("model_meta.json", dict(features=ALL, threshold=thr, medians=L[ALL].median().to_dict(), maxes=L[ALL].max().to_dict()))
    save_json("metrics.json", dict(churn=M, n_train=len(tr), n_val=len(va), n_test=len(te), test_churn_rate=float(Y(te).mean())))
    # ---------- graphs ----------
    cols_c = ["#9aa5b1", "#e0a030", "#0f9d8a", "#14213d"]; names = list(models)
    plt.figure(figsize=(5.5, 4.5))
    for n, c in zip(names, cols_c[1:]):
        fpr, tpr, _ = roc_curve(preds["y"], preds[n]); plt.plot(fpr, tpr, color=c, lw=2, label=f"{n} (AUC {M[n]['auc']:.2f})")
    plt.plot([0, 1], [0, 1], "--", color="#9aa5b1"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves on unseen newest users"); plt.legend(fontsize=7, loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "roc_curves.png", dpi=160); plt.close()
    plt.figure(figsize=(5.5, 4.5))
    for n, c in zip(names, cols_c[1:]):
        p_, r_, _ = precision_recall_curve(preds["y"], preds[n]); plt.plot(r_, p_, color=c, lw=2, label=f"{n} (AP {M[n]['pr_auc']:.2f})")
    plt.axhline(preds["y"].mean(), ls="--", color="#9aa5b1"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curves")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "pr_curves.png", dpi=160); plt.close()
    sh = main_m.get_booster().predict(xgb.DMatrix(te[ALL], feature_names=ALL), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(sh).mean(0), index=ALL).sort_values().tail(12)
    plt.figure(figsize=(6, 4.5)); plt.barh(imp.index, imp.values, color=["#0f9d8a" if i in SOCIAL else "#14213d" for i in imp.index])
    plt.title("What drives churn risk (mean |SHAP|)\nteal = network feature, navy = activity feature", fontsize=10); plt.tight_layout(); plt.savefig(FIG / "feature_importance.png", dpi=160); plt.close()
    cm = confusion_matrix(preds["y"], preds[main_name] >= thr); plt.figure(figsize=(4, 3.6)); plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): plt.text(j, i, int(v), ha="center", va="center", fontsize=14, color="black")
    plt.xticks([0, 1], ["Stayed", "Churned"]); plt.yticks([0, 1], ["Stayed", "Churned"]); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"Confusion matrix (threshold {thr:.2f})", fontsize=10); plt.tight_layout(); plt.savefig(FIG / "confusion_matrix.png", dpi=160); plt.close()
    plt.figure(figsize=(5.5, 4)); a = [M[n]["auc"] for n in names]; b = [M[n]["pr_auc"] for n in names]; x = np.arange(3)
    plt.bar(x - .2, a, .4, label="AUC", color="#14213d"); plt.bar(x + .2, b, .4, label="PR-AUC", color="#0f9d8a")
    plt.xticks(x, ["LogReg\n(all)", "XGB\nactivity only", "XGB +\nnetwork"], fontsize=8); plt.ylim(0, 1); plt.legend(); plt.title("Do network features help? (ablation)")
    for i, v in enumerate(a): plt.text(i - .2, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(b): plt.text(i + .2, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "ablation.png", dpi=160); plt.close()
    plt.figure(figsize=(5.5, 4)); p = preds[main_name]
    plt.hist(p[preds["y"] == 0], bins=25, alpha=.7, label="Stayed", color="#0f9d8a"); plt.hist(p[preds["y"] == 1], bins=25, alpha=.7, label="Churned", color="#e0603a")
    plt.axvline(thr, color="k", ls="--"); plt.xlabel("Predicted churn risk"); plt.ylabel("Newcomers"); plt.legend(); plt.title("Risk scores separate the two groups")
    plt.tight_layout(); plt.savefig(FIG / "risk_distribution.png", dpi=160); plt.close()
    bins = [-1, 0, 1, 6, 24, 72, 1e9]; lab = ["No reply", "<1h", "1-6h", "6-24h", "1-3d", ">3d"]
    L["bucket"] = pd.cut(np.where(L.got_reply == 0, -0.5, L.ttfr_h), bins=bins, labels=lab)
    g = L.groupby("bucket", observed=True).churn.agg(["mean", "size"]).reindex(lab).dropna()
    plt.figure(figsize=(5.5, 4)); plt.bar(g.index.astype(str), g["mean"], color="#14213d")
    for i, (m_, n_) in enumerate(zip(g["mean"], g["size"])): plt.text(i, m_ + .01, f"n={n_}", ha="center", fontsize=8)
    plt.ylim(0, 1.05); plt.ylabel("Churn rate"); plt.xlabel("Time until first reply"); plt.title("Slow or no reply -> newcomers leave")
    plt.tight_layout(); plt.savefig(FIG / "churn_by_reply_time.png", dpi=160); plt.close()
    for n, v in M.items(): print(f"{n:38s} AUC {v['auc']:.3f}  PR-AUC {v['pr_auc']:.3f}  F1 {v['f1']:.3f}  P {v['precision']:.2f}  R {v['recall']:.2f}")

if __name__ == "__main__":
    ensure(); main()
