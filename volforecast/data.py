"""Loading, cleaning and aligning the raw EODHD price data."""

import numpy as np
import pandas as pd

from . import config

FIELDS = ["open", "high", "low", "close", "adjusted_close"]


def load_raw(path=config.RAW_FILE):
    """Read the long-format file written by scripts/download_data.py."""
    raw = pd.read_csv(path, parse_dates=["date"])
    if raw.duplicated(["date", "ticker"]).any():
        raise ValueError("duplicate (date, ticker) rows in the raw data")
    if raw[FIELDS].isna().any().any():
        raise ValueError("missing prices in the raw data")
    return raw


def build_panel(raw, assets=config.ASSETS, start=config.START_DATE, end=config.END_DATE):
    """Return adjusted OHLC prices as wide DataFrames (dates x assets) and the VIX.

    * Only days on which every asset traded are kept, so the VIX values that
      the data contain for US market holidays are dropped.
    * Open, high and low are adjusted with the same factor as the close,
      adjusted_close / close, so splits and distributions do not create
      spurious overnight returns or intraday ranges.
    """
    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    etf = raw[raw["ticker"].isin(assets)]
    wide = {f: etf.pivot(index="date", columns="ticker", values=f)[assets] for f in FIELDS}
    dates = wide["close"].dropna().index          # days on which every asset traded
    wide = {f: w.loc[dates] for f, w in wide.items()}

    factor = wide["adjusted_close"] / wide["close"]
    panel = {
        "open": wide["open"] * factor,
        "high": wide["high"] * factor,
        "low": wide["low"] * factor,
        "close": wide["adjusted_close"],
    }
    vix = raw[raw["ticker"] == config.VIX].set_index("date")["close"]
    panel["vix"] = vix.reindex(dates)
    if panel["vix"].isna().any():
        raise ValueError("VIX is missing on some trading days")
    validate_panel(panel)
    return panel


def validate_panel(panel):
    """Raise if the adjusted prices violate basic consistency checks."""
    o, h, l, c = (panel[k] for k in ["open", "high", "low", "close"])
    for name, frame in [("open", o), ("high", h), ("low", l), ("close", c)]:
        if frame.isna().any().any():
            raise ValueError(f"missing {name} prices")
        if (frame <= 0).any().any():
            raise ValueError(f"non-positive {name} prices")
    tol = 1e-9
    if (h < np.maximum(o, c) * (1 - tol)).any().any():
        raise ValueError("high below open or close")
    if (l > np.minimum(o, c) * (1 + tol)).any().any():
        raise ValueError("low above open or close")


def log_returns(close):
    """Daily close-to-close log returns in percent."""
    return 100 * np.log(close).diff()
