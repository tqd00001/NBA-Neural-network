import copy
import numpy as np
import torch
from torch import nn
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

def train_and_evaluate(train_df, val_df, test_df, feature_cols, seed=42, epochs=80, patience=10):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_df = train_df.dropna(subset=feature_cols + ["target"]).copy()
    val_df = val_df.dropna(subset=feature_cols + ["target"]).copy()
    test_df = test_df.dropna(subset=feature_cols + ["target"]).copy()
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError(
            f"Empty split after dropping missing features: train={len(train_df)}, "
            f"validation={len(val_df)}, test={len(test_df)}. Check seasons/data coverage."
        )
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(train_df[feature_cols]).astype("float32")
    Xv = scaler.transform(val_df[feature_cols]).astype("float32")
    Xte = scaler.transform(test_df[feature_cols]).astype("float32")
    ytr = train_df["target"].to_numpy(dtype="float32")
    yv = val_df["target"].to_numpy(dtype="float32")
    yte = test_df["target"].to_numpy(dtype="float32")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WinPredictor(Xtr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, device=device)
    yt = torch.tensor(ytr, device=device)
    Xvt = torch.tensor(Xv, device=device)
    yvt = torch.tensor(yv, device=device)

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
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(Xte, device=device))).cpu().numpy()
    pred = (probs >= 0.5).astype(int)
    metrics = {
        "n_train": len(train_df), "n_validation": len(val_df), "n_test": len(test_df),
        "log_loss": log_loss(yte, np.clip(probs, 1e-7, 1-1e-7)),
        "accuracy": accuracy_score(yte, pred),
        "roc_auc": roc_auc_score(yte, probs) if len(np.unique(yte)) == 2 else float("nan")
    }
    return metrics, probs, test_df.reset_index(drop=True)
