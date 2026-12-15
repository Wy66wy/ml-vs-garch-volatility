"""A pooled LSTM for the one-day-ahead variance, trained with the QLIKE loss.

The input for day t is the sequence of predictor vectors for days t-L+1..t.
Each vector only uses information up to the day before its date, so the whole
sequence only uses information up to day t-1. The network outputs log variance
and is trained by minimising mean(log s2 + proxy / s2), the QLIKE loss up to a
constant, so its objective matches the evaluation loss.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from .. import config
from ..walkforward import blocks


class LSTMNet(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)     # log variance


def qlike_torch(log_s2, proxy):
    return torch.mean(log_s2 + proxy * torch.exp(-log_s2))


def build_arrays(feats, cols, seq_len):
    """Per asset: predictor matrix (days x features + asset one-hot), targets and day index."""
    assets = sorted(feats.index.get_level_values("asset").unique())
    arrays = {}
    for i, a in enumerate(assets):
        f = feats.xs(a, level="asset")
        X = f[cols].to_numpy(dtype=np.float32)
        onehot = np.zeros((len(f), len(assets)), dtype=np.float32)
        onehot[:, i] = 1
        arrays[a] = {"X": np.column_stack([X, onehot]), "y": f["target"].to_numpy(np.float32),
                     "t": f["t"].to_numpy(), "dates": f.index}
    return arrays, len(cols)


def sequences(arr, t_lo, t_hi, seq_len):
    """Sequences ending on days t in [t_lo, t_hi) with complete, finite inputs."""
    X, y = arr["X"], arr["y"]
    idx = [t for t in range(max(t_lo, seq_len - 1), t_hi)
           if np.isfinite(X[t - seq_len + 1:t + 1]).all()]
    if not idx:
        return np.empty((0, seq_len, X.shape[1]), np.float32), np.empty(0, np.float32), []
    seq = np.stack([X[t - seq_len + 1:t + 1] for t in idx])
    return seq, y[idx], idx


def train_one(Xtr, ytr, Xva, yva, hidden, seed, max_epochs=60, patience=6, batch=256, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = LSTMNet(Xtr.shape[2], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        order = rng.permutation(len(Xtr))
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            opt.zero_grad()
            loss = qlike_torch(net(Xtr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            val = qlike_torch(net(Xva_t), yva_t).item()
        if val < best - 1e-5:
            best, best_state, wait = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best


def fit_predict_block(arrays, n_base, t0, t1, we, seq_len, hidden, seeds, val_frac=0.2):
    """Train on days [t0 - we, t0) of all assets (the last val_frac of days for early
    stopping) and forecast days [t0, t1). Predictors are standardised with the
    training means and standard deviations; the asset one-hot columns are not."""
    t_split = t0 - int(round(we * val_frac))
    parts = {k: [] for k in ["Xtr", "ytr", "Xva", "yva"]}
    for arr in arrays.values():
        Xa, ya, _ = sequences(arr, t0 - we, t_split, seq_len)
        Xb, yb, _ = sequences(arr, t_split, t0, seq_len)
        parts["Xtr"].append(Xa); parts["ytr"].append(ya); parts["Xva"].append(Xb); parts["yva"].append(yb)
    Xtr, ytr = np.concatenate(parts["Xtr"]), np.concatenate(parts["ytr"])
    Xva, yva = np.concatenate(parts["Xva"]), np.concatenate(parts["yva"])
    mu = Xtr[:, -1, :n_base].mean(axis=0)
    sd = Xtr[:, -1, :n_base].std(axis=0) + 1e-8

    def scale(X):
        X = X.copy()
        X[:, :, :n_base] = (X[:, :, :n_base] - mu) / sd
        return X

    Xtr, Xva = scale(Xtr), scale(Xva)
    nets = [train_one(Xtr, ytr, Xva, yva, hidden, seed)[0] for seed in seeds]
    out = []
    for a, arr in arrays.items():
        Xte, _, idx = sequences(arr, t0, t1, seq_len)
        if not idx:
            continue
        with torch.no_grad():
            Xte_t = torch.from_numpy(scale(Xte))
            s2 = np.mean([torch.exp(net(Xte_t)).numpy() for net in nets], axis=0)
        out.append(pd.Series(s2, index=pd.MultiIndex.from_arrays(
            [arr["dates"][idx], [a] * len(idx)], names=["date", "asset"])))
    return pd.concat(out)


def lstm_walk_forward(feats, cols, we, refit, seq_len, hidden, seeds, t_range=None):
    torch.set_num_threads(1)
    arrays, n_base = build_arrays(feats, cols, seq_len)
    n = int(feats["t"].max()) + 1
    preds = []
    for t0, t1 in blocks(n, we, refit):
        if t_range is not None and not (t_range[0] <= t0 < t_range[1]):
            continue
        preds.append(fit_predict_block(arrays, n_base, t0, t1, we, seq_len, hidden, seeds))
    return pd.concat(preds).sort_index() if preds else pd.Series(dtype=float)
