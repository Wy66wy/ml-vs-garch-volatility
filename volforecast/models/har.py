"""HAR models (Corsi, 2009) estimated by OLS on the log of the variance proxy."""

import numpy as np
import pandas as pd

from ..walkforward import blocks


class LogOLS:
    """OLS of log(proxy) on predictors; forecasts are re-scaled with Duan's (1983)
    smearing factor so that they estimate the variance, not its geometric mean."""

    def fit(self, X, y):
        Xc = np.column_stack([np.ones(len(X)), X])
        ylog = np.log(y)
        self.beta_, *_ = np.linalg.lstsq(Xc, ylog, rcond=None)
        self.smear_ = np.mean(np.exp(ylog - Xc @ self.beta_))
        return self

    def predict(self, X):
        Xc = np.column_stack([np.ones(len(X)), X])
        return np.exp(Xc @ self.beta_) * self.smear_


def har_forecasts(feats, cols, we, refit):
    """Rolling per-asset log-HAR forecasts for the days after the first `we`."""
    out = {}
    for a, f in feats.groupby(level="asset"):
        f = f.droplevel("asset")
        n = int(f["t"].max()) + 1
        pred = pd.Series(np.nan, index=f.index[f["t"] >= we])
        for t0, t1 in blocks(n, we, refit):
            train = f[(f["t"] >= t0 - we) & (f["t"] < t0)].dropna(subset=cols)
            test = f[(f["t"] >= t0) & (f["t"] < t1)]
            model = LogOLS().fit(train[cols].to_numpy(), train["target"].to_numpy())
            pred.loc[test.index] = model.predict(test[cols].to_numpy())
        out[a] = pred
    return pd.DataFrame(out)
