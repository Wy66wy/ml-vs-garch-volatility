import numpy as np
import pandas as pd
import pytest

from volforecast import data, proxies


def _raw_frame(dates, ticker, o, h, l, c, adj):
    return pd.DataFrame({"date": pd.to_datetime(dates), "ticker": ticker, "open": o, "high": h,
                         "low": l, "close": c, "adjusted_close": adj, "volume": 1000})


def test_split_adjustment_removes_spurious_moves():
    # A 3-for-1 split on the third day: raw prices fall by two thirds,
    # the adjusted close does not
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    a = _raw_frame(dates, "A", [30, 30, 10], [31, 31, 10.5], [29, 29, 9.5], [30, 30, 10], [10, 10, 10])
    b = _raw_frame(dates, "B", [5, 5, 5], [5.5, 5.5, 5.5], [4.5, 4.5, 4.5], [5, 5, 5], [5, 5, 5])
    v = _raw_frame(dates, "VIX", 20, 21, 19, 20, 20)
    panel = data.build_panel(pd.concat([a, b, v]), assets=["A", "B"], start="2020-01-01", end="2020-12-31")
    on = np.log(panel["open"]["A"] / panel["close"]["A"].shift())
    assert np.allclose(on.iloc[1:], 0)                       # no fake overnight crash
    assert np.allclose(panel["close"]["A"], 10)
    assert np.isclose(panel["high"]["A"].iloc[2], 10.5)       # third day is already post-split
    assert np.isclose(panel["high"]["A"].iloc[0], 31 / 3)


def test_vix_on_market_holidays_is_dropped():
    a = _raw_frame(["2023-07-03", "2023-07-05"], "A", 1, 1.1, 0.9, 1, 1)
    v = _raw_frame(["2023-07-03", "2023-07-04", "2023-07-05"], "VIX", 15, 16, 14, 15, 15)
    panel = data.build_panel(pd.concat([a, v]), assets=["A"], start="2023-01-01", end="2023-12-31")
    assert list(panel["vix"].index) == list(pd.to_datetime(["2023-07-03", "2023-07-05"]))


def test_validate_panel_rejects_inconsistent_prices():
    idx = pd.to_datetime(["2020-01-02"])
    good = pd.DataFrame({"A": [10.0]}, index=idx)
    panel = {"open": good, "high": good * 0.99, "low": good * 0.98, "close": good}
    with pytest.raises(ValueError):
        data.validate_panel(panel)


def test_garman_klass_known_value_and_non_negative():
    o, h, l, c = (pd.Series([x]) for x in (100.0, 102.0, 99.0, 101.0))
    expected = 1e4 * (0.5 * np.log(102 / 99) ** 2 - (2 * np.log(2) - 1) * np.log(101 / 100) ** 2)
    assert np.isclose(proxies.garman_klass(o, h, l, c).iloc[0], expected)
    rng = np.random.default_rng(0)
    oo = 100 * np.exp(rng.normal(0, 0.01, 5000))
    cc = oo * np.exp(rng.normal(0, 0.01, 5000))
    hh = np.maximum(oo, cc) * np.exp(np.abs(rng.normal(0, 0.005, 5000)))
    ll = np.minimum(oo, cc) * np.exp(-np.abs(rng.normal(0, 0.005, 5000)))
    assert (proxies.garman_klass(oo, hh, ll, cc) >= 0).all()


def test_range_proxies_are_unbiased_for_brownian_motion():
    # Simulate days of Brownian log prices with an overnight jump and compare
    # the proxies' averages with the true daily variance
    # A fine time grid keeps the discrete-monitoring bias of the range small
    # (with 390 one-minute steps the range estimators are about 8% too low)
    rng = np.random.default_rng(1)
    n_days, steps = 3000, 4000
    sigma_intraday, sigma_overnight = 0.01, 0.004
    paths = np.cumsum(rng.normal(0, sigma_intraday / np.sqrt(steps), (n_days, steps)), axis=1)
    overnight = rng.normal(0, sigma_overnight, n_days)
    log_open = np.cumsum(overnight + np.r_[0, paths[:-1, -1]])
    lo, lh = log_open, log_open + np.maximum(paths.max(axis=1), 0)
    ll, lc = log_open + np.minimum(paths.min(axis=1), 0), log_open + paths[:, -1]
    o, h, l, c = (pd.Series(np.exp(x)) for x in (lo, lh, ll, lc))
    true_total = 1e4 * (sigma_intraday ** 2 + sigma_overnight ** 2)
    true_intraday = 1e4 * sigma_intraday ** 2
    # sampling error and the remaining discreteness bias stay within 6%
    assert abs(proxies.garman_klass(o, h, l, c).mean() / true_intraday - 1) < 0.06
    assert abs(proxies.parkinson(h, l).mean() / true_intraday - 1) < 0.06
    assert abs(proxies.close_to_close_gk(o, h, l, c).iloc[1:].mean() / true_total - 1) < 0.06
    assert abs(proxies.squared_return(c).iloc[1:].mean() / true_total - 1) < 0.06
    # the range-based proxy is far less noisy than the squared return
    assert proxies.close_to_close_gk(o, h, l, c).std() < 0.6 * proxies.squared_return(c).std()
