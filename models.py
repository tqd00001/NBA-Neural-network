import copy
import warnings

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score


class WinPredictor(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _prepare(train_df, val_df, test_df, feature_cols):
    """Drop rows with missing values, then standardize using the training split only."""
    feature_cols = list(feature_cols)
    cols = feature_cols + ["target"]
    train_df = train_df.dropna(subset=cols).copy()
    val_df = val_df.dropna(subset=cols).copy()
    test_df = test_df.dropna(subset=cols).copy()
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError(
            f"Empty split after dropping missing features: train={len(train_df)}, "
            f"validation={len(val_df)}, test={len(test_df)}. Check seasons/data coverage."
        )
    constant = [c for c in feature_cols if train_df[c].nunique() <= 1]
    if constant:
        warnings.warn(f"Constant features carry no information: {constant}")
    scaler = StandardScaler()
    return {
        "Xtr": scaler.fit_transform(train_df[feature_cols]).astype("float32"),
        "Xv": scaler.transform(val_df[feature_cols]).astype("float32"),
        "Xte": scaler.transform(test_df[feature_cols]).astype("float32"),
        "ytr": train_df["target"].to_numpy(dtype="float32"),
        "yv": val_df["target"].to_numpy(dtype="float32"),
        "yte": test_df["target"].to_numpy(dtype="float32"),
        "test_df": test_df.reset_index(drop=True),
    }


def _metrics(y, probs):
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    return {
        "log_loss": log_loss(y, probs),
        "accuracy": accuracy_score(y, (probs >= 0.5).astype(int)),
        "roc_auc": roc_auc_score(y, probs) if len(np.unique(y)) == 2 else float("nan"),
    }


def _sizes(d):
    return {"n_train": len(d["ytr"]), "n_validation": len(d["yv"]), "n_test": len(d["yte"])}


def _fit_nn(d, seed, epochs, patience):
    """Train one network with early stopping on validation loss; return test probabilities."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WinPredictor(d["Xtr"].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(d["Xtr"], device=device)
    yt = torch.tensor(d["ytr"], device=device)
    Xvt = torch.tensor(d["Xv"], device=device)
    yvt = torch.tensor(d["yv"], device=device)

    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        for idx in perm.split(512):
            optimizer.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xvt), yvt).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError(
                f"Validation loss became {val_loss} at epoch {epoch} (seed {seed}). "
                "Check the features for extreme values."
            )
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(d["Xte"], device=device))).cpu().numpy()


def train_and_evaluate(train_df, val_df, test_df, feature_cols, seeds=(42,), epochs=80, patience=10):
    """Train one network per seed and evaluate on the test split.

    Returns (metrics, probs, test_rows):
      * metrics: mean over seeds of log_loss / accuracy / roc_auc, plus *_std (spread across
        seeds, i.e. training noise only; it does NOT include test-set sampling noise, see
        paired_logloss_diff for that) and ensemble_* (metrics of the seed-averaged probabilities).
      * probs: the seed-averaged test probabilities.
    """
    d = _prepare(train_df, val_df, test_df, feature_cols)
    seed_probs = [_fit_nn(d, s, epochs, patience) for s in seeds]
    per_seed = [_metrics(d["yte"], p) for p in seed_probs]
    ensemble = np.mean(seed_probs, axis=0)
    metrics = {**_sizes(d), "n_seeds": len(seeds)}
    for key in ("log_loss", "accuracy", "roc_auc"):
        vals = [m[key] for m in per_seed]
        metrics[key] = float(np.mean(vals))
        metrics[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
    for key, val in _metrics(d["yte"], ensemble).items():
        metrics[f"ensemble_{key}"] = val
    return metrics, ensemble, d["test_df"]


def train_baselines(train_df, val_df, test_df, feature_cols):
    """Reference models for the same features and splits.

    * home_rate: always predicts the training-set home win rate.
    * logistic_regression: L2 logistic regression, C chosen on the validation split.
    Returns {name: (metrics, test_probs)}.
    """
    d = _prepare(train_df, val_df, test_df, feature_cols)
    sizes = _sizes(d)
    ytr_int = d["ytr"].astype(int)
    out = {}

    home_probs = np.full(len(d["yte"]), d["ytr"].mean())
    out["home_rate"] = ({**sizes, **_metrics(d["yte"], home_probs)}, home_probs)

    best = None
    for C in (0.001, 0.01, 0.1, 1.0, 10.0):
        lr = LogisticRegression(C=C, max_iter=2000).fit(d["Xtr"], ytr_int)
        val_loss = log_loss(d["yv"], lr.predict_proba(d["Xv"])[:, 1])
        if best is None or val_loss < best[0]:
            best = (val_loss, C, lr)
    probs = best[2].predict_proba(d["Xte"])[:, 1]
    out["logistic_regression"] = ({**sizes, **_metrics(d["yte"], probs), "C": best[1]}, probs)
    return out


def _per_game_log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_logloss_diff(y, probs_a, probs_b, n_boot=5000, seed=0):
    """Bootstrap the test-set log-loss difference (A minus B) over games.

    Negative means A is better. If the 95% interval contains 0, the data cannot
    distinguish the two models.
    """
    diffs = _per_game_log_loss(y, probs_a) - _per_game_log_loss(y, probs_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean_diff": float(diffs.mean()), "ci_low": float(lo), "ci_high": float(hi)}