"""Structured benchmarks: EWMA and GARCH-type models (Chapter 2 of Danielsson, 2011)."""

import numpy as np
import pandas as pd
from arch import arch_model

from ..walkforward import blocks

GARCH_SPECS = {
    "GARCH": dict(p=1, q=1, dist="normal"),
    "GARCH-t": dict(p=1, q=1, dist="t"),
    "GJR-t": dict(p=1, o=1, q=1, dist="t"),
}


def ewma_forecasts(returns, lam=0.94, init=30):
    """sigma2_t = lam * sigma2_{t-1} + (1 - lam) * y_{t-1}^2, started from the first `init` days."""
    out = {}
    for a in returns.columns:
        y = returns[a].to_numpy()
        s2 = np.empty(len(y))
        s2[0] = np.mean(y[:init] ** 2)
        for t in range(1, len(y)):
            s2[t] = lam * s2[t - 1] + (1 - lam) * y[t - 1] ** 2
        out[a] = s2
    return pd.DataFrame(out, index=returns.index)


def last_scaled(last, k):
    """Previous estimates expressed in the units of a window scaled by k."""
    params, k_old = last
    params = params.copy()
    params["omega"] *= (k / k_old) ** 2
    return params


def garch_forecasts(y, model, we, refit):
    """Rolling one-day-ahead variance forecasts for one return series.

    Returns the forecasts for days we..n-1 and, for the Student-t models,
    the degrees of freedom in force on each day.
    """
    spec = GARCH_SPECS[model]
    n = len(y)
    var = pd.Series(np.nan, index=y.index[we:])
    nu = pd.Series(np.nan, index=y.index[we:])
    last = None
    n_failed = 0
    for t0, t1 in blocks(n, we, refit):
        # GARCH models are scale-equivariant, so each window is rescaled to unit
        # standard deviation for numerical stability (arch warns when the variance
        # is far from 1, as for the low-volatility bond and currency ETFs) and the
        # forecasts are scaled back. The scale uses the estimation window only.
        k = 1.0 / y.iloc[t0 - we:t0].std()
        res = arch_model(k * y.iloc[t0 - we:t0], mean="Zero", vol="GARCH", **spec).fit(
            disp="off", show_warning=False)
        params = res.params
        if res.convergence_flag != 0 and last is not None:
            params = last_scaled(last, k)
            n_failed += 1
        last = (params, k)
        fixed = arch_model(k * y.iloc[t0 - we:t1], mean="Zero", vol="GARCH", **spec).fix(params)
        cv = fixed.conditional_volatility.iloc[we:] ** 2 / k ** 2
        var.loc[cv.index] = cv.to_numpy()
        if "nu" in params:
            nu.loc[cv.index] = params["nu"]
    return var, nu, n_failed
