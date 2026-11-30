"""Elo ratings in log-odds units with the variants from the plan. Predict first, then update; state carries across seasons."""
import numpy as np


def run_elo(g, K=0.06, boost=1.0, tau=20.0, rho=1.0, margin_scale=None, home_adv=0.2):
    """K: step size. boost/tau: K is multiplied by 1+(boost-1)*exp(-n/tau) for a team's n-th game of the season (boost=1 -> constant K).
    rho: shrink rating toward 0 at each season start. margin_scale c: update target sigmoid(margin/c) instead of 0/1."""
    h, a, s = g["home_idx"].to_numpy(), g["away_idx"].to_numpy(), g["season_end"].to_numpy()
    y, m = g["home_win"].to_numpy(float), g["margin"].to_numpy(float)
    nt = int(max(h.max(), a.max())) + 1; R = np.zeros(nt); gp = np.zeros(nt); last = np.full(nt, -1)
    p = np.empty(len(g)); diff = np.empty(len(g))
    for i in range(len(g)):
        for t in (h[i], a[i]):
            if last[t] != s[i]:
                if last[t] != -1: R[t] *= rho
                last[t] = s[i]; gp[t] = 0
        d = R[h[i]] - R[a[i]]; diff[i] = d; p[i] = 1 / (1 + np.exp(-(d + home_adv)))
        S = 1 / (1 + np.exp(-m[i] / margin_scale)) if margin_scale else y[i]
        e = S - p[i]
        R[h[i]] += K * (1 + (boost - 1) * np.exp(-gp[h[i]] / tau)) * e
        R[a[i]] -= K * (1 + (boost - 1) * np.exp(-gp[a[i]] / tau)) * e
        gp[h[i]] += 1; gp[a[i]] += 1
    return p, diff
