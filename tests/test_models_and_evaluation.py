import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_gamma_deviance

from volforecast import evaluation as ev
from volforecast.features import ML_COLS, build_features
from volforecast.models.benchmarks import garch_forecasts
from volforecast.models.har import LogOLS
from volforecast.models.ml import GBM, walk_forward


def _synthetic_panel(n=420, assets=("SPY", "AAA"), seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n)
    vol = np.exp(np.cumsum(rng.normal(0, 0.05, (n, len(assets))), axis=0))
    r = pd.DataFrame(rng.standard_normal((n, len(assets))) * vol, index=dates, columns=list(assets))
    proxy = r ** 2 * rng.uniform(0.6, 1.4, r.shape) + 1e-3
    vix = pd.Series(15 * np.exp(rng.normal(0, 0.05, n).cumsum()), index=dates)
    return r, proxy, vix


def test_features_use_only_the_past():
    r, p, v = _synthetic_panel()
    f1 = build_features(r, p, v)
    r2, p2, v2 = r.copy(), p.copy(), v.copy()
    k = 300
    r2.iloc[k:] *= 5; p2.iloc[k:] *= 7; v2.iloc[k:] *= 2      # change day k onwards
    f2 = build_features(r2, p2, v2)
    cols = ML_COLS + ["ewma"]
    keep = f1["t"] <= k                                         # predictors for days <= k
    pd.testing.assert_frame_equal(f1.loc[keep, cols], f2.loc[keep, cols])


def test_ml_forecasts_do_not_use_future_targets():
    r, p, v = _synthetic_panel()
    f = build_features(r, p, v)
    params = dict(learning_rate=0.1, max_iter=30, max_leaf_nodes=7, min_samples_leaf=20)
    base = walk_forward(f, lambda: GBM(params, categorical=True), ML_COLS, 300, 60, True)
    g = f.copy()
    g.loc[g["t"] >= 300, "target"] *= 10                       # targets of the forecast days
    alt = walk_forward(g, lambda: GBM(params, categorical=True), ML_COLS, 300, 60, True)
    first_block = base.index.get_level_values("date") < f.index.get_level_values("date")[f["t"] == 360][0]
    np.testing.assert_allclose(base[first_block], alt[first_block])


def test_qlike_is_half_the_gamma_deviance():
    rng = np.random.default_rng(3)
    y, s2 = rng.gamma(2, 1, 500), rng.gamma(2, 1, 500)
    assert np.isclose(mean_gamma_deviance(y, s2), 2 * ev.qlike(s2, y).mean())
    # QLIKE and its raw form differ by a term that does not depend on the forecast
    assert np.allclose(ev.qlike(s2, y) - ev.qlike_raw(s2, y), -np.log(y) - 1)


def test_log_ols_smearing_gives_unbiased_variance_forecasts():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (20000, 1))
    y = np.exp(0.2 + 0.5 * x[:, 0] + rng.normal(0, 0.8, 20000))
    pred = LogOLS().fit(x, y).predict(x)
    assert abs(pred.mean() / y.mean() - 1) < 0.02


def test_garch_forecasts_are_scale_equivariant():
    rng = np.random.default_rng(5)
    y = pd.Series(rng.standard_t(6, 1300) * 0.8)
    v1, _, _ = garch_forecasts(y, "GARCH-t", 1000, 100)
    v2, _, _ = garch_forecasts(10 * y, "GARCH-t", 1000, 100)
    np.testing.assert_allclose(v2.to_numpy(), 100 * v1.to_numpy(), rtol=1e-4)


def test_backtest_statistics_match_manual_calculation():
    eta = np.zeros(4550, int)
    eta[[3, 4, 50, 51, 52, 700]] = 1
    lr, _ = ev.bernoulli_coverage(eta, 0.01)
    from scipy import stats
    n, v1 = len(eta), eta.sum()
    manual = 2 * (stats.binom.logpmf(v1, n, v1 / n) - stats.binom.logpmf(v1, n, 0.01))
    assert np.isclose(lr, manual)
    assert np.isclose(ev.independence(eta)[0], 33.310753427946864)


def test_fhs_var_uses_only_past_standardised_returns():
    rng = np.random.default_rng(6)
    ret = pd.Series(rng.standard_normal(1200))
    fc = pd.Series(np.ones(1200))
    v1 = ev.fhs_var(ret, fc, 0.01, 750)
    ret2 = ret.copy()
    ret2.iloc[900:] *= 50
    v2 = ev.fhs_var(ret2, fc, 0.01, 750)
    pd.testing.assert_series_equal(v1.iloc[:901], v2.iloc[:901])
    assert v1.iloc[:750].isna().all() and v1.iloc[750:].notna().all()


def test_dm_statistic_sign():
    rng = np.random.default_rng(7)
    good, bad = rng.gamma(2, 1, 3000), rng.gamma(2, 1, 3000) + 0.5
    t, p = ev.dm_test(good, bad)
    assert t < 0 and p < 0.01
