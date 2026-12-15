"""Tree-based machine learning models for the one-day-ahead variance.

Gradient boosting is trained with the gamma deviance, which for a positive
target equals twice the QLIKE loss used for evaluation (Patton, 2011), so the
model minimises the same loss on which it is judged. Random forests are fitted
to the log proxy and re-scaled with Duan's smearing factor.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from .. import config
from ..walkforward import blocks


def make_gbm(params, n_cat):
    return HistGradientBoostingRegressor(
        loss="gamma", early_stopping=False, random_state=config.SEED,
        categorical_features=[n_cat] if n_cat is not None else None, **params)


class GBM:
    def __init__(self, params, categorical=False):
        self.params, self.categorical = params, categorical

    def fit(self, X, y):
        self.model_ = make_gbm(self.params, X.shape[1] - 1 if self.categorical else None)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class RF:
    def __init__(self, params):
        self.params = params

    def fit(self, X, y):
        self.model_ = RandomForestRegressor(random_state=config.SEED, n_jobs=1, **self.params)
        ylog = np.log(y)
        self.model_.fit(X, ylog)
        # smearing from out-of-bag residuals would need oob_score; in-sample residuals of a
        # forest are shrunk towards zero, so use the out-of-bag predictions when available
        fitted = self.model_.oob_prediction_ if getattr(self.model_, "oob_score", False) else self.model_.predict(X)
        self.smear_ = np.mean(np.exp(ylog - fitted))
        return self

    def predict(self, X):
        return np.exp(self.model_.predict(X)) * self.smear_


def design(f, cols, pooled, asset_codes):
    """Predictor matrix; pooled models get the asset as an extra (categorical) column."""
    X = f[cols].to_numpy(dtype=float)
    if pooled:
        codes = f.index.get_level_values("asset").map(asset_codes).to_numpy(dtype=float)
        X = np.column_stack([X, codes])
    return X


def walk_forward(feats, make_model, cols, we, refit, pooled, t_range=None):
    """Rolling-window forecasts. pooled=True fits one model on all assets.

    Returns a Series indexed like `feats` for the forecast days. `t_range`
    restricts the blocks computed, so long runs can be split and cached.
    """
    asset_codes = {a: i for i, a in enumerate(sorted(feats.index.get_level_values("asset").unique()))}
    n = int(feats["t"].max()) + 1
    groups = [feats] if pooled else [g for _, g in feats.groupby(level="asset")]
    preds = []
    for g in groups:
        for t0, t1 in blocks(n, we, refit):
            if t_range is not None and not (t_range[0] <= t0 < t_range[1]):
                continue
            train = g[(g["t"] >= t0 - we) & (g["t"] < t0)].dropna(subset=cols)
            test = g[(g["t"] >= t0) & (g["t"] < t1)]
            model = make_model().fit(design(train, cols, pooled, asset_codes), train["target"].to_numpy())
            preds.append(pd.Series(model.predict(design(test, cols, pooled, asset_codes)), index=test.index))
    return pd.concat(preds).sort_index() if preds else pd.Series(dtype=float)
