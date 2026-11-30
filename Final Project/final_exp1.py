"""Experiment 1: does time-varying strength beat constant strength when forecasting? (Elo, constant BT, GP-penalized BT, home-rate floor)."""
import argparse, itertools, json, numpy as np, pandas as pd
import prepare_data as pdm
from common import load, masks, season_start, season_end_date
from elo import run_elo
from tv_strength import walk_forward
from evaluation import report, metrics

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); args = ap.parse_args()
team, g = load(); M = masks(g); y = g["home_win"].to_numpy()
tr_rate = y[M["train"]].mean(); home_adv = float(np.log(tr_rate / (1 - tr_rate)))
win = {s: (season_start(g, s), season_end_date(g, s)) for s in (pdm.VAL_SEASON, pdm.TEST_SEASON)}
ll = lambda yy, p: metrics(yy, p)["log_loss"]
def wf(season, **kw): return walk_forward(g, *win[season], **kw)
tune = []; yv = y[M["val"]]
# Elo: tune K on validation
Ks = [0.04, 0.1] if args.quick else [0.02, 0.04, 0.06, 0.1, 0.15]
elo_res = {K: run_elo(g, K=K, home_adv=home_adv)[0] for K in Ks}
for K, p in elo_res.items(): tune.append({"model": "elo", "params": f"K={K}", "val_log_loss": ll(yv, p[M["val"].to_numpy()])})
bestK = min(Ks, key=lambda K: ll(yv, elo_res[K][M["val"].to_numpy()]))
# constant BT: tune ridge sigma
sigs = [1.0] if args.quick else [0.5, 1.0, 2.0]
cv = {s: wf(pdm.VAL_SEASON, mode="const", sigma=s) for s in sigs}
for s, d in cv.items(): tune.append({"model": "const_bt", "params": f"sigma={s}", "val_log_loss": ll(y[d.index], d.p.values)})
bestS = min(sigs, key=lambda s: ll(y[cv[s].index], cv[s].p.values))
# GP BT: tune length-scale (days) and sigma
grid = [(56, 1.0)] if args.quick else list(itertools.product([14, 28, 56, 112], [0.5, 1.0]))
gv = {c: wf(pdm.VAL_SEASON, mode="gp", ell=c[0], sigma=c[1]) for c in grid}
for c, d in gv.items(): tune.append({"model": "gp_bt", "params": f"ell={c[0]}d,sigma={c[1]}", "val_log_loss": ll(y[d.index], d.p.values)})
bestG = min(grid, key=lambda c: ll(y[gv[c].index], gv[c].p.values))
pd.DataFrame(tune).to_csv("final_exp1_tuning.csv", index=False)
json.dump({"gp": {"ell": bestG[0], "sigma": bestG[1]}, "elo": {"K": bestK, "home_adv": home_adv}, "const_sigma": bestS}, open("best_config.json", "w"), indent=1)
# Test season: settings are frozen
ct = wf(pdm.TEST_SEASON, mode="const", sigma=bestS); gt = wf(pdm.TEST_SEASON, mode="gp", ell=bestG[0], sigma=bestG[1])
idx = ct.index.intersection(gt.index); te = g.loc[idx]
probs = {"home_rate_floor": np.full(len(idx), tr_rate), "elo": run_elo(g, K=bestK, home_adv=home_adv)[0][idx],
         "constant_bt": ct.loc[idx, "p"].values, "gp_bt": gt.loc[idx, "p"].values}
bal = {"train": y[M["train"]], "val": yv, "test": y[idx]}
out = report("final_exp1", y[idx], probs, reference="constant_bt", min_gp=te["min_gp"].values, balance=bal)
for k, df in out.items(): print(f"\n== {k} ==\n{df.round(4).to_string(index=False)}")
import plots; plots.make_all("final_exp1", "Experiment 1: time-varying vs. constant strength (test season)")
