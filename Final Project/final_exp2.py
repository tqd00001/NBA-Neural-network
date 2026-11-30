"""Experiment 2: how smooth should strength be? GP length-scale, kernel, offseason handling; Elo K / decay / shrinkage / margin variants. Select on validation, report test once."""
import argparse, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import prepare_data as pdm
from common import load, masks, season_start, season_end_date
from elo import run_elo
from tv_strength import walk_forward
from evaluation import report, metrics

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--show-test-curve", action="store_true"); args = ap.parse_args()
team, g = load(); M = masks(g); y = g["home_win"].to_numpy(); yv = y[M["val"]]
try: cfg = json.load(open("best_config.json"))
except FileNotFoundError: cfg = {"gp": {"ell": 56, "sigma": 1.0}, "elo": {"K": 0.06, "home_adv": 0.2}, "const_sigma": 1.0}
sigma, home_adv = cfg["gp"]["sigma"], cfg["elo"]["home_adv"]
win = {s: (season_start(g, s), season_end_date(g, s)) for s in (pdm.VAL_SEASON, pdm.TEST_SEASON)}
wf = lambda season, **kw: walk_forward(g, *win[season], **kw)
vloss = lambda d: metrics(y[d.index], d.p.values)["log_loss"]
log = []
# (a) GP length-scale sweep. "const" = infinite length-scale.
ells = [14, 56] if args.quick else [7, 14, 28, 56, 112, 224]
va = {e: wf(pdm.VAL_SEASON, mode="gp", ell=e, sigma=sigma) for e in ells}; va["const"] = wf(pdm.VAL_SEASON, mode="const", sigma=cfg["const_sigma"])
for e, d in va.items(): log.append({"family": "gp", "factor": "length_scale_days", "setting": e, "val_log_loss": vloss(d)})
best_ell = min(ells, key=lambda e: vloss(va[e]))
# (b) kernel at best length-scale
kernels = ["se", "matern32", "wiener"]; vb = {k: wf(pdm.VAL_SEASON, mode="gp", kernel=k, ell=best_ell, sigma=sigma) for k in kernels}
for k, d in vb.items(): log.append({"family": "gp", "factor": "kernel", "setting": k, "val_log_loss": vloss(d)})
best_kernel = min(kernels, key=lambda k: vloss(vb[k]))
# (c) offseason handling
offs = ["continuous", "calendar", "break"]; vc = {o: wf(pdm.VAL_SEASON, mode="gp", kernel=best_kernel, ell=best_ell, sigma=sigma, offseason=o) for o in offs}
for o, d in vc.items(): log.append({"family": "gp", "factor": "offseason", "setting": o, "val_log_loss": vloss(d)})
best_off = min(offs, key=lambda o: vloss(vc[o]))
# (d) Elo variants, coordinate descent on validation
mv = M["val"].to_numpy(); eval_elo = lambda **kw: metrics(yv, run_elo(g, home_adv=home_adv, **kw)[0][mv])["log_loss"]
cur = {"K": cfg["elo"]["K"]}
for factor, vals in [("K", [0.02, 0.04, 0.06, 0.1, 0.15]), ("boost", [1.0, 2.0, 3.0]), ("rho", [1.0, 0.9, 0.8, 0.7]), ("margin_scale", [None, 6.0, 10.0])]:
    if args.quick: vals = vals[:2]
    sc = {v: eval_elo(**{**cur, factor: v}) for v in vals}
    for v, s in sc.items(): log.append({"family": "elo", "factor": factor, "setting": str(v), "val_log_loss": s})
    cur[factor] = min(sc, key=sc.get)
pd.DataFrame(log).to_csv("final_exp2_validation_sweeps.csv", index=False)
json.dump({"gp": {"ell": best_ell, "kernel": best_kernel, "offseason": best_off, "sigma": sigma}, "elo": {**cur, "home_adv": home_adv}}, open("best_config_exp2.json", "w"), indent=1)
# Test: frozen settings from each family, plus references
ct = wf(pdm.TEST_SEASON, mode="const", sigma=cfg["const_sigma"]); gt = wf(pdm.TEST_SEASON, mode="gp", kernel=best_kernel, ell=best_ell, sigma=sigma, offseason=best_off)
g0 = wf(pdm.TEST_SEASON, mode="gp", ell=cfg["gp"]["ell"], sigma=sigma)
idx = ct.index.intersection(gt.index).intersection(g0.index)
probs = {"constant_bt": ct.loc[idx, "p"].values, "gp_default": g0.loc[idx, "p"].values, "gp_selected": gt.loc[idx, "p"].values,
         "elo_default": run_elo(g, K=cfg["elo"]["K"], home_adv=home_adv)[0][idx], "elo_selected": run_elo(g, home_adv=home_adv, **cur)[0][idx]}
out = report("final_exp2", y[idx], probs, reference="constant_bt", min_gp=g.loc[idx, "min_gp"].values, balance={"val": yv, "test": y[idx]})
print({"best_ell": best_ell, "best_kernel": best_kernel, "best_offseason": best_off, "elo": cur})
for k, df in out.items(): print(f"\n== {k} ==\n{df.round(4).to_string(index=False)}")
# Figure: validation log loss vs length-scale (the U-shape), constant strength as dashed line
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(ells, [vloss(va[e]) for e in ells], "o-", label="validation")
ax.axhline(vloss(va["const"]), ls="--", c="gray", label="constant strength (ell = inf)")
if args.show_test_curve:
    tc = [metrics(y[d.index], d.p.values)["log_loss"] for d in (wf(pdm.TEST_SEASON, mode="gp", ell=e, sigma=sigma) for e in ells)]
    ax.plot(ells, tc, "s-", label="test (display only, not used for selection)")
ax.set_xscale("log"); ax.set_xlabel("GP length-scale (days)"); ax.set_ylabel("log loss"); ax.legend(); fig.tight_layout(); fig.savefig("final_exp2_length_scale.png", dpi=150)
import plots; plots.make_all("final_exp2", "Experiment 2: smoothing settings (test season)")
