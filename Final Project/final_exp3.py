"""Experiment 3: does latent strength add to the team-stats network? Feature sets A (stats), B (strength), C (both), plus Elo versions. Strength for EVERY row is walk-forward."""
import argparse, json, numpy as np, pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import prepare_data as pdm
from common import load, build_game_table, season_start, season_end_date
from elo import run_elo
from tv_strength import walk_forward
from models import train_and_evaluate, train_baselines
from evaluation import report, metrics

ap = argparse.ArgumentParser(); ap.add_argument("--first-season", type=int, default=2015, help="first season used (one burn-in season is dropped)")
ap.add_argument("--seeds", type=int, default=5); args = ap.parse_args()
try: cfg = json.load(open("best_config_exp2.json"))
except FileNotFoundError:
    try: c1 = json.load(open("best_config.json")); cfg = {"gp": {**c1["gp"], "kernel": "se", "offseason": "calendar"}, "elo": c1["elo"]}
    except FileNotFoundError: cfg = {"gp": {"ell": 56, "sigma": 1.0, "kernel": "se", "offseason": "calendar"}, "elo": {"K": 0.06, "home_adv": 0.2}}
team, g = load(); g = g[g.season_end >= args.first_season].reset_index(drop=True)
start = season_start(g, args.first_season + 1); end = season_end_date(g, pdm.TEST_SEASON)
gp = cfg["gp"]; sd = walk_forward(g, start, end, mode="gp", kernel=gp["kernel"], ell=gp["ell"], sigma=gp["sigma"], offseason=gp["offseason"])
elo_kw = {k: v for k, v in cfg["elo"].items() if k != "home_adv"}; _, ediff = run_elo(g, home_adv=cfg["elo"]["home_adv"], **elo_kw)
feat = pd.DataFrame({"gameId": g.loc[sd.index, "gameId"].values, "diff_strength": sd.strength_diff.values, "diff_elo": ediff[sd.index]})
base = [c for c in pdm.TEAM_STATS if c in team.columns]; cols = [f"roll10_{c}" for c in base] + ["opponent_prior_net_rating"]
tf = pdm.build_team_features(team); games = pdm.make_matchups(tf, [c for c in cols if c in tf.columns]).merge(feat, on="gameId", how="inner")
A = [f"diff_{c}" for c in cols if f"diff_{c}" in games.columns]
sets = {"A_team_stats": A, "B_strength_only": ["diff_strength"], "C_stats_plus_strength": A + ["diff_strength"], "D_elo_only": ["diff_elo"], "E_stats_plus_elo": A + ["diff_elo"]}
games = games.dropna(subset=A + ["diff_strength", "diff_elo", "target"]); tr, va, te = pdm.split_by_season(games)
print("rows train/val/test:", len(tr), len(va), len(te))
seeds = tuple(range(42, 42 + args.seeds)); nn, lr = {}, {}; ref_ids = None
for name, fc in sets.items():
    _, p, rows = train_and_evaluate(tr, va, te, fc, seeds=seeds); nn[f"NN_{name}"] = p
    lr[f"LR_{name}"] = train_baselines(tr, va, te, fc)["logistic_regression"][1]
    ids = rows["gameId"].to_numpy(); assert ref_ids is None or (ids == ref_ids).all(); ref_ids = ids
yt = rows["target"].to_numpy(); meta = rows.merge(g[["gameId", "min_gp"]], on="gameId", how="left")
bal = {"train": tr["target"].to_numpy(), "val": va["target"].to_numpy(), "test": yt}
out = report("final_exp3_nn", yt, nn, "NN_A_team_stats", meta["min_gp"].values, bal)
report("final_exp3_logreg", yt, lr, "LR_A_team_stats", meta["min_gp"].values)
# Is strength redundant? correlations with the stat features, and a residual plot against model A
corr = games[A + ["diff_strength", "diff_elo"]].corr()[["diff_strength", "diff_elo"]].drop(["diff_strength", "diff_elo"]); corr.to_csv("final_exp3_correlations.csv")
dfp = pd.DataFrame({"s": rows["diff_strength"].values, "res": yt - nn["NN_A_team_stats"]})
dfp["bin"] = pd.qcut(dfp.s, 8, duplicates="drop"); agg = dfp.groupby("bin", observed=True).agg(s=("s", "mean"), res=("res", "mean"), n=("res", "size"), se=("res", lambda r: r.std() / np.sqrt(len(r))))
fig, ax = plt.subplots(figsize=(6, 4)); ax.errorbar(agg.s, agg.res, 1.96 * agg.se, fmt="o-"); ax.axhline(0, c="gray", ls="--")
ax.set_xlabel("strength difference (binned)"); ax.set_ylabel("actual - model A probability"); ax.set_title("Flat = redundant; slope = adds information"); fig.tight_layout(); fig.savefig("final_exp3_residuals.png", dpi=150)
# Likelihood-ratio test for the strength feature in an (almost) unpenalized logistic regression
sc = StandardScaler().fit(tr[A + ["diff_strength"]]); Xtr = sc.transform(tr[A + ["diff_strength"]]); ytr = tr["target"].to_numpy(int)
ll = lambda X: -__import__("sklearn.metrics", fromlist=["log_loss"]).log_loss(ytr, LogisticRegression(C=1e6, max_iter=3000).fit(X, ytr).predict_proba(X)[:, 1], normalize=False)
lrt = 2 * (ll(Xtr) - ll(Xtr[:, :-1])); pd.DataFrame([{"LRT_stat": lrt, "df": 1, "p_value": chi2.sf(lrt, 1)}]).to_csv("final_exp3_lrt.csv", index=False)
print("LRT strength feature:", round(lrt, 3), "p =", chi2.sf(lrt, 1))
for k, df in out.items(): print(f"\n== {k} ==\n{df.round(4).to_string(index=False)}")
import plots; plots.make_all("final_exp3_nn", "Experiment 3: neural network feature sets (test season)"); plots.make_all("final_exp3_logreg", "Experiment 3: logistic regression feature sets (test season)")
