"""Stage 1: clean and align the data, compute returns and variance proxies."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config, data, proxies  # noqa: E402


def main():
    raw = data.load_raw()
    panel = data.build_panel(raw)
    o, h, l, c = (panel[k] for k in ["open", "high", "low", "close"])

    returns = data.log_returns(c)
    proxy = {
        "sq_return": proxies.squared_return(c),
        "gk": proxies.close_to_close_gk(o, h, l, c),
        "parkinson": proxies.parkinson(h, l) + proxies.overnight_squared(o, c),
    }
    # drop the first day, which has no previous close
    returns, proxy = returns.iloc[1:], {k: v.iloc[1:] for k, v in proxy.items()}
    vix = panel["vix"].iloc[1:]

    config.CACHE_DIR.mkdir(exist_ok=True)
    pd.to_pickle({"returns": returns, "proxy": proxy, "vix": vix, "panel": panel},
                 config.CACHE_DIR / "stage1_data.pkl")

    print("Sample:", returns.index[0].date(), "to", returns.index[-1].date(), "|", len(returns), "days,",
          returns.shape[1], "assets")
    print("Missing returns:", int(returns.isna().sum().sum()))
    stats = pd.DataFrame({
        "Mean (% p.a.)": 252 * returns.mean(),
        "Vol (% p.a.)": np.sqrt(252) * returns.std(),
        "Skewness": returns.skew(),
        "Kurtosis": returns.kurt() + 3,
        "Min (%)": returns.min(),
        "Max (%)": returns.max(),
        "Mean GK / mean r^2": proxy["gk"].mean() / proxy["sq_return"].mean(),
        "Overnight share of GK": proxies.overnight_squared(o, c).iloc[1:].mean() / proxy["gk"].mean(),
        "Corr(GK, r^2)": [proxy["gk"][a].corr(proxy["sq_return"][a]) for a in config.ASSETS],
    })
    print(stats.round(3).to_string())
    print("Zero intraday ranges:", int((h == l).sum().sum()))


if __name__ == "__main__":
    main()
