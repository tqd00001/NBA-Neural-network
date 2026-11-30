"""Figures for every evaluation the experiments write. Reads the final_expN_*.csv files; called automatically at the end of each experiment,
or run directly:  python plots.py final_exp1 "Experiment 1: ..."   """
import os, sys, textwrap, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

NAVY, GOLD, GRAY, TEAL, LIGHT = "#002855", "#EAAA00", "#9AA3AD", "#2A7F8E", "#8FA6C0"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
nice = lambda s: textwrap.fill(s.replace("NN_", "").replace("LR_", "").replace("_", " "), 12)
_have = lambda p: os.path.exists(p)


def _colors(models, ref):
    pal = [NAVY, TEAL, LIGHT, GOLD, "#7BBBC6", "#C9CED4"]; out = []; i = 0
    for m in models:
        if m == ref or "floor" in m: out.append(GRAY)
        else: out.append(pal[i % len(pal)]); i += 1
    return out


def _bars(ax, names, vals, colors, title, ylabel, fmt="{:.3f}", hline=None, hl_label=None):
    b = ax.bar(names, vals, color=colors, width=0.65); lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.25 + 1e-3
    ax.set_ylim(lo - pad * 1.5, hi + pad)
    if hline is not None: ax.axhline(hline, ls="--", c="gray", lw=1); ax.text(len(names) - 0.5, hline, hl_label, ha="right", va="bottom", fontsize=8, color="gray"); ax.set_ylim(min(lo, hline) - pad, max(hi, hline) + pad)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.text(0.01, 0.01, "y-axis zoomed", transform=ax.transAxes, fontsize=7, color="gray")


def _forest(ax, names, d, lo, hi, title, xlabel):
    y = np.arange(len(names))[::-1]; d, lo, hi = map(np.asarray, (d, lo, hi)); sig = (lo > 0) | (hi < 0)
    ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="none", ecolor=GRAY, capsize=4, lw=2)
    ax.scatter(d, y, c=[NAVY if s else GOLD for s in sig], s=55, zorder=3); ax.axvline(0, c="k", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_title(title); ax.set_xlabel(xlabel)
    ax.text(0.99, 0.02, "navy = 95% CI excludes 0", transform=ax.transAxes, ha="right", fontsize=7, color=NAVY)


def results_figure(prefix, title):
    m = pd.read_csv(f"{prefix}_metrics.csv"); p = pd.read_csv(f"{prefix}_pairwise.csv"); ref = p["reference"].iloc[0]
    names = [nice(x) for x in m.model]; cols = _colors(list(m.model), ref)
    floor = None
    if _have(f"{prefix}_balance.csv"): b = pd.read_csv(f"{prefix}_balance.csv"); floor = float(b.loc[b.split == "test", "majority_class_accuracy"].iloc[0])
    fig, ax = plt.subplots(1, 3, figsize=(max(13, 1.3 * len(m) + 9), 4.6))
    _bars(ax[0], names, m.log_loss, cols, "Log loss (lower is better)", "log loss")
    _bars(ax[1], names, m.accuracy, cols, "Accuracy", "accuracy", "{:.1%}", floor, "always pick majority class")
    _forest(ax[2], [nice(x) for x in p.model], p.log_loss_diff, p.log_loss_ci_low, p.log_loss_ci_high, f"Log-loss difference vs. {nice(ref)}", "negative = better than reference")
    for a in ax[:2]: a.tick_params(axis="x", labelsize=8)
    fig.suptitle(title, fontweight="bold"); fig.tight_layout(); fig.savefig(f"{prefix}_results.png", dpi=200); plt.close(fig)


def other_metrics_figure(prefix, title):
    m = pd.read_csv(f"{prefix}_metrics.csv"); p = pd.read_csv(f"{prefix}_pairwise.csv"); cols = _colors(list(m.model), p["reference"].iloc[0]); names = [nice(x) for x in m.model]
    spec = [("brier", "Brier score (lower better)", "{:.3f}"), ("balanced_accuracy", "Balanced accuracy", "{:.1%}"), ("auc", "AUC", "{:.3f}"), ("ece", "Calibration error (lower better)", "{:.3f}")]
    fig, ax = plt.subplots(1, 4, figsize=(max(16, 1.6 * len(m) + 11), 4)); 
    for a, (c, t, f) in zip(ax, spec): _bars(a, names, m[c], cols, t, c, f); a.tick_params(axis="x", labelsize=7)
    fig.suptitle(title + " (other metrics)", fontweight="bold"); fig.tight_layout(); fig.savefig(f"{prefix}_other_metrics.png", dpi=200); plt.close(fig)


def accuracy_diff_figure(prefix, title):
    p = pd.read_csv(f"{prefix}_pairwise.csv"); fig, ax = plt.subplots(figsize=(6.5, 0.7 * len(p) + 1.8))
    _forest(ax, [f"{nice(a)}  (McNemar p={q:.3f})" for a, q in zip(p.model, p.mcnemar_p_accuracy)], p.accuracy_diff, p.accuracy_ci_low, p.accuracy_ci_high,
            f"Accuracy difference vs. {nice(p['reference'].iloc[0])}", "positive = more accurate than reference")
    fig.suptitle(title, fontweight="bold", fontsize=9); fig.tight_layout(); fig.savefig(f"{prefix}_accuracy_diff.png", dpi=200); plt.close(fig)


def phase_figure(prefix, title):
    d = pd.read_csv(f"{prefix}_phase.csv"); order = list(d.phase.unique()); models = list(d.model.unique()); cols = _colors(models, "")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); w = 0.8 / len(models)
    for a, c, t in zip(ax, ("log_loss", "accuracy"), ("Log loss by point in season", "Accuracy by point in season")):
        for i, mo in enumerate(models):
            s = d[d.model == mo].set_index("phase").reindex(order); a.bar(np.arange(len(order)) + (i - (len(models) - 1) / 2) * w, s[c], w, label=nice(mo).replace("\n", " "), color=cols[i])
        n = d.drop_duplicates("phase").set_index("phase").reindex(order)["n"]
        a.set_xticks(range(len(order))); a.set_xticklabels([f"{o}\n(n={int(k)})" for o, k in zip(order, n)]); a.set_title(t); a.set_ylabel(c)
        lo, hi = d[c].min(), d[c].max(); a.set_ylim(lo - (hi - lo) * .3, hi + (hi - lo) * .15)
    ax[0].legend(frameon=False, fontsize=7, ncol=2); fig.suptitle(title, fontweight="bold"); fig.tight_layout(); fig.savefig(f"{prefix}_by_phase.png", dpi=200); plt.close(fig)


def balance_figure(prefix, title):
    b = pd.read_csv(f"{prefix}_balance.csv"); fig, ax = plt.subplots(figsize=(5.5, 4))
    _bars(ax, [f"{s}\n(n={n:,})" for s, n in zip(b.split, b.n)], b.home_win_rate, [GRAY if s != "test" else NAVY for s in b.split], "Home win rate by split", "fraction won by home team", "{:.1%}", 0.5, "50%")
    fig.suptitle(title, fontweight="bold", fontsize=9); fig.tight_layout(); fig.savefig(f"{prefix}_balance.png", dpi=200); plt.close(fig)


def sweeps_figure(path, out, title="Validation sweeps (settings are chosen here, never on test)"):
    d = pd.read_csv(path); groups = list(d.groupby(["family", "factor"], sort=False)); n = len(groups); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows), squeeze=False)
    for a, ((fam, fac), g) in zip(axes.ravel(), groups):
        s = g.setting.astype(str).tolist(); v = g.val_log_loss.to_numpy(); best = int(np.argmin(v))
        a.bar(range(len(s)), v, color=[NAVY if i == best else GRAY for i in range(len(s))]); a.set_xticks(range(len(s))); a.set_xticklabels(s, fontsize=7, rotation=30)
        a.set_ylim(v.min() - (v.max() - v.min()) * .4 - 1e-3, v.max() + (v.max() - v.min()) * .15 + 1e-3); a.set_title(f"{fam}: {fac}", fontsize=9); a.set_ylabel("val log loss")
        if best in (0, len(s) - 1) and len(s) > 2: a.text(0.5, 0.95, "best is at grid edge: extend grid", transform=a.transAxes, ha="center", va="top", fontsize=7, color="#B00020")
    for a in axes.ravel()[n:]: a.axis("off")
    fig.suptitle(title, fontweight="bold"); fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def make_all(prefix, title):
    """Write every figure whose CSV exists for this experiment prefix."""
    if _have(f"{prefix}_metrics.csv") and _have(f"{prefix}_pairwise.csv"): results_figure(prefix, title); other_metrics_figure(prefix, title); accuracy_diff_figure(prefix, title)
    if _have(f"{prefix}_phase.csv"): phase_figure(prefix, title)
    if _have(f"{prefix}_balance.csv"): balance_figure(prefix, title)
    if _have(f"{prefix}_validation_sweeps.csv"): sweeps_figure(f"{prefix}_validation_sweeps.csv", f"{prefix}_sweeps.png")
    print("figures written for", prefix)


if __name__ == "__main__": make_all(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
