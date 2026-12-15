"""Forecast evaluation: loss functions, Diebold-Mariano tests, the model
confidence set and VaR backtests."""

import numpy as np
import pandas as pd
from scipy import stats


def qlike(forecast, proxy):
    """QLIKE loss (Patton, 2011) normalised to be zero for a perfect forecast."""
    ratio = proxy / forecast
    return ratio - np.log(ratio) - 1


def qlike_raw(forecast, proxy):
    """QLIKE without the normalisation: log(s2) + proxy / s2. It ranks forecasts in
    the same way and is defined when the proxy is zero (a zero squared return)."""
    return np.log(forecast) + proxy / forecast


def mse(forecast, proxy):
    return (proxy - forecast) ** 2


def newey_west_tstat(d, lags=None):
    """t-statistic of mean(d) with a Newey-West (Bartlett) long-run variance."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    u = d - d.mean()
    lrv = u @ u / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return d.mean() / np.sqrt(lrv / n)


def dm_test(loss_a, loss_b):
    """Diebold-Mariano test of equal expected loss; negative t means a is better."""
    t = newey_west_tstat(np.asarray(loss_a) - np.asarray(loss_b))
    return t, 2 * stats.norm.sf(abs(t))


def bernoulli_coverage(eta, p):
    v1 = int(eta.sum())
    v0 = len(eta) - v1
    p_hat = v1 / len(eta)
    lr = 2 * (v0 * np.log(1 - p_hat) + (v1 * np.log(p_hat) if v1 > 0 else 0.0)
              - v0 * np.log(1 - p) - v1 * np.log(p))
    return lr, stats.chi2.sf(lr, 1)


def independence(eta):
    e0, e1 = eta[:-1], eta[1:]
    n00 = np.sum((e0 == 0) & (e1 == 0)); n01 = np.sum((e0 == 0) & (e1 == 1))
    n10 = np.sum((e0 == 1) & (e1 == 0)); n11 = np.sum((e0 == 1) & (e1 == 1))
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    p_all = (n01 + n11) / (n00 + n01 + n10 + n11)

    def xlog(c, q):
        return c * np.log(q) if c > 0 else 0.0

    lu = xlog(n00, 1 - p01) + xlog(n01, p01) + xlog(n10, 1 - p11) + xlog(n11, p11)
    lr_ = xlog(n00 + n10, 1 - p_all) + xlog(n01 + n11, p_all)
    lr = 2 * (lu - lr_)
    return lr, stats.chi2.sf(lr, 1)


def fhs_var(returns, forecast, p=0.01, window=750):
    """Filtered historical simulation VaR (Barone-Adesi et al., 1999).

    VaR_t = -sigma_t * q_t, where q_t is the p-quantile of the model's own
    standardised returns y_s / sigma_s over the previous `window` days, so the
    same tail treatment is applied to every volatility model. The first
    `window` forecast days have no VaR.
    """
    sigma = np.sqrt(forecast)
    z = returns / sigma
    q = z.rolling(window).quantile(p, interpolation="lower").shift(1)
    return -sigma * q
