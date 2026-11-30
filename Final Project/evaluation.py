"""Multiple ways to evaluate a set of probabilistic win predictors on the same games."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

EPS = 1e-7
clip = lambda p: np.clip(np.asarray(p, float), EPS, 1 - EPS)


def ece(y, p, bins=10):
    p = clip(p); idx = np.minimum((p * bins).astype(int), bins - 1); tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return tot


def metrics(y, p):
    y = np.asarray(y, float); p = clip(p); pred = p >= 0.5
    tpr = pred[y == 1].mean() if (y == 1).any() else np.nan
    tnr = (~pred)[y == 0].mean() if (y == 0).any() else np.nan
    return {"log_loss": float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean()), "brier": float(((p-y)**2).mean()),
            "accuracy": float((pred == y).mean()), "balanced_accuracy": float((tpr+tnr)/2),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan, "ece": float(ece(y, p))}


def per_game(metric, y, p):
    p = clip(p)
    if metric == "log_loss": return -(y*np.log(p)+(1-y)*np.log(1-p))
    if metric == "brier": return (p-y)**2
    return ((p >= 0.5) == (y == 1)).astype(float)


def paired_bootstrap(y, pa, pb, metric="log_loss", n_boot=2000, seed=0):
    """Mean of (A - B) per-game metric with a 95% bootstrap CI over games. Negative log loss/brier = A better; positive accuracy = A better."""
    d = per_game(metric, y, pa) - per_game(metric, y, pb)
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_p(y, pa, pb):
    ca = (np.asarray(pa) >= 0.5) == (y == 1); cb = (np.asarray(pb) >= 0.5) == (y == 1)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)


def class_balance(ys):
    rows = []
    for name, y in ys.items():
        y = np.asarray(y); r = y.mean()
        rows.append({"split": name, "n": len(y), "home_win_rate": r, "majority_class_accuracy": max(r, 1 - r)})
    return pd.DataFrame(rows)


def metrics_table(y, probs):
    return pd.DataFrame({k: metrics(y, p) for k, p in probs.items()}).T.rename_axis("model").reset_index()


def pairwise_table(y, probs, reference):
    rows = []
    for k, p in probs.items():
        if k == reference: continue
        r = {"model": k, "reference": reference, "mcnemar_p_accuracy": mcnemar_p(y, p, probs[reference])}
        for m in ("log_loss", "brier", "accuracy"):
            d, lo, hi = paired_bootstrap(y, p, probs[reference], m)
            r.update({f"{m}_diff": d, f"{m}_ci_low": lo, f"{m}_ci_high": hi, f"{m}_ci_excludes_0": bool(lo > 0 or hi < 0)})
        rows.append(r)
    return pd.DataFrame(rows)


def phase_table(y, probs, min_gp):
    ph = pd.cut(pd.Series(min_gp).reset_index(drop=True), [-1, 14, 44, 1000], labels=["early(<15g)", "mid(15-44g)", "late(45g+)"])
    rows = []
    for lab in ph.cat.categories:
        m = (ph == lab).to_numpy()
        if m.sum() < 20: continue
        for k, p in probs.items():
            mm = metrics(y[m], np.asarray(p)[m]); rows.append({"phase": lab, "n": int(m.sum()), "model": k, "log_loss": mm["log_loss"], "accuracy": mm["accuracy"]})
    return pd.DataFrame(rows)


def calibration_plot(y, probs, path, bins=8):
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=1)
    for k, p in probs.items():
        p = clip(p); q = pd.qcut(p, bins, duplicates="drop"); df = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True).mean()
        ax.plot(df.p, df.y, "o-", label=k, ms=4)
    ax.set_xlabel("predicted P(home win)"); ax.set_ylabel("observed home win rate"); ax.legend(fontsize=7); ax.set_title("Reliability")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def report(prefix, y, probs, reference, min_gp=None, balance=None):
    """Write metrics, pairwise-vs-reference (bootstrap + McNemar), class balance, early/late split, reliability plot."""
    y = np.asarray(y, float); out = {}
    out["metrics"] = metrics_table(y, probs); out["pairwise"] = pairwise_table(y, probs, reference)
    if balance is not None: out["balance"] = class_balance(balance)
    if min_gp is not None: out["phase"] = phase_table(y, probs, min_gp)
    for k, df in out.items(): df.to_csv(f"{prefix}_{k}.csv", index=False)
    calibration_plot(y, probs, f"{prefix}_calibration.png")
    return out
