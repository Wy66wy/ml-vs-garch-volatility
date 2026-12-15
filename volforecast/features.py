"""Predictors for the variance on day t, built only from information up to day t-1."""

import numpy as np
import pandas as pd

from .models.benchmarks import ewma_forecasts

HAR_COLS = ["har_d", "har_w", "har_m"]
HARX_COLS = HAR_COLS + ["vix_iv", "r_neg"]
ML_COLS = HAR_COLS + ["r_lag", "r_abs", "r_neg", "vix_iv", "vix_chg", "mkt_d", "mkt_w", "gap_days"]
HYBRID_COLS = ML_COLS + ["ewma"]


def build_features(returns, proxy, vix, market="SPY"):
    """Long table indexed by (date, asset) with the predictors and the targets.

    har_d, har_w, har_m: log of the proxy averaged over the last 1, 5 and 22 days
    r_lag, r_abs, r_neg: previous day's return, its absolute value and min(r, 0)
    vix_iv:  log implied daily variance, log(VIX^2 / 252), from the previous close
    vix_chg: previous day's change in log VIX
    mkt_d, mkt_w: the market's (SPY) daily and weekly HAR terms
    gap_days: calendar days since the previous trading day (known in advance)
    ewma:    log RiskMetrics (EWMA, lambda = 0.94) variance forecast for day t; it is
             started from the first 30 days, so it is set to missing for those days
    target: the proxy on day t;  sq_return and ret: the return on day t
    """
    dates = returns.index
    gap = pd.Series(np.r_[np.nan, np.diff(dates.values).astype("timedelta64[D]").astype(float)], index=dates)
    vix_iv = np.log(vix.shift(1) ** 2 / 252)
    vix_chg = np.log(vix).diff().shift(1)
    mkt = proxy[market]
    ewma = ewma_forecasts(returns)
    ewma.iloc[:30] = np.nan
    frames = []
    for a in returns.columns:
        p, r = proxy[a], returns[a]
        f = pd.DataFrame({
            "har_d": np.log(p.shift(1)),
            "har_w": np.log(p.rolling(5).mean().shift(1)),
            "har_m": np.log(p.rolling(22).mean().shift(1)),
            "r_lag": r.shift(1),
            "r_abs": r.shift(1).abs(),
            "r_neg": np.minimum(r.shift(1), 0),
            "vix_iv": vix_iv,
            "vix_chg": vix_chg,
            "mkt_d": np.log(mkt.shift(1)),
            "mkt_w": np.log(mkt.rolling(5).mean().shift(1)),
            "gap_days": gap,
            "ewma": np.log(ewma[a]),
            "target": p,
            "ret": r,
        }, index=dates)
        f["asset"] = a
        f["t"] = np.arange(len(dates))          # day index, used to select windows
        frames.append(f)
    out = pd.concat(frames).reset_index().rename(columns={"index": "date"})
    out = out.set_index(["date", "asset"]).sort_index(level=["date", "asset"])
    return out
