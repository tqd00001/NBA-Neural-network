"""Time-varying Bradley-Terry in PyTorch: MAP with a GP smoothness penalty, refit walk-forward (past games only), last strength carried forward."""
import numpy as np, pandas as pd, torch


def warp_time(g, offseason="calendar", break_days=400):
    d = (g["date"] - g["date"].min()).dt.days.to_numpy(float)
    seasons = np.sort(g["season_end"].unique()); adj = np.zeros(len(seasons))
    first = g.groupby("season_end")["date"].min(); last = g.groupby("season_end")["date"].max()
    for k in range(1, len(seasons)):
        real = (first[seasons[k]] - last[seasons[k - 1]]).days
        chosen = {"calendar": real, "continuous": 1, "break": break_days}[offseason]
        adj[k] = adj[k - 1] + chosen - real
    return d + adj[np.searchsorted(seasons, g["season_end"].to_numpy())]


def kernel_inv(T, kind, ell, bin_days):
    t = (np.arange(T) + 1.0) * bin_days; d = np.abs(t[:, None] - t[None, :])
    if kind == "se": K = np.exp(-d**2 / (2 * ell**2))
    elif kind == "matern32": z = np.sqrt(3) * d / ell; K = (1 + z) * np.exp(-z)
    elif kind == "wiener": K = np.minimum(t[:, None], t[None, :]) / t.max()
    else: raise ValueError(kind)
    return np.linalg.inv(K + 1e-4 * np.eye(T))


def fit_bt(h, a, y, bins, T, N, Kinv, sigma, iters=80):
    h, a, bins = (torch.as_tensor(v, dtype=torch.long) for v in (h, a, bins)); y = torch.as_tensor(y, dtype=torch.float64)
    Ki = torch.as_tensor(Kinv, dtype=torch.float64)
    th = torch.zeros(T, N, dtype=torch.float64, requires_grad=True); be = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th, be], max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        z = th[bins, h] - th[bins, a] + be
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum") + 0.5 / sigma**2 * (th * (Ki @ th)).sum()
        loss.backward(); return loss
    opt.step(closure)
    return th.detach().numpy(), float(be.item())


def walk_forward(g, start, end, mode="gp", kernel="se", ell=56.0, sigma=1.0, offseason="calendar",
                 refit_days=14, lookback=3, bin_days=14):
    """Predict every game with start <= date < end using only earlier games. mode='const' is constant-strength BT (ridge sigma)."""
    tw = warp_time(g, offseason); date = g["date"]; N = int(max(g["home_idx"].max(), g["away_idx"].max())) + 1
    h, a, y = g["home_idx"].to_numpy(), g["away_idx"].to_numpy(), g["home_win"].to_numpy(float); seas = g["season_end"].to_numpy()
    res = {}; c = pd.Timestamp(start)
    while c < pd.Timestamp(end):
        c2 = c + pd.Timedelta(days=refit_days); tgt = np.where((date >= c) & (date < c2) & (date < pd.Timestamp(end)))[0]
        if len(tgt):
            tr = np.where((date < c) & (seas >= seas[tgt[0]] - lookback + 1))[0]
            if len(tr) < 100: th, be, T = np.zeros((1, N)), 0.0, 1
            else:
                if mode == "const": bins, T, Kinv = np.zeros(len(tr), int), 1, np.eye(1)
                else:
                    bins = ((tw[tr] - tw[tr].min()) // bin_days).astype(int); T = int(bins.max()) + 1; Kinv = kernel_inv(T, kernel, ell, bin_days)
                th, be = fit_bt(h[tr], a[tr], y[tr], bins, T, N, Kinv, sigma)
            last = th[T - 1] if len(tr) >= 100 else th[0]
            for i in tgt:
                sd = last[h[i]] - last[a[i]]; res[i] = (1 / (1 + np.exp(-(sd + be))), sd)
        c = c2
    idx = sorted(res); return pd.DataFrame({"p": [res[i][0] for i in idx], "strength_diff": [res[i][1] for i in idx]}, index=idx)
