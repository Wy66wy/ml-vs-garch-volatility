"""Download daily OHLC data from EOD Historical Data (EODHD).

Set the environment variable EODHD_API_TOKEN first. Writes data/raw_prices.csv.
The data are not included in the repository because EODHD's terms do not
allow redistribution.
"""

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402

TICKERS = {a: "US" for a in config.ASSETS}
TICKERS[config.VIX] = "INDX"


def main():
    from eodhd import APIClient

    token = os.environ.get("EODHD_API_TOKEN")
    if not token:
        raise SystemExit("Set the EODHD_API_TOKEN environment variable first.")
    api = APIClient(token)
    frames = []
    for ticker, exchange in TICKERS.items():
        raw = api.get_eod_historical_stock_market_data(
            symbol=f"{ticker}.{exchange}", period="d", order="a"
        )
        df = pd.DataFrame(raw)
        df["ticker"] = ticker
        frames.append(df)
        print(ticker, len(df), df["date"].iloc[0], df["date"].iloc[-1])
    data = pd.concat(frames, ignore_index=True)
    data = data[data["date"] <= config.END_DATE]
    data = data[["date", "ticker", "open", "high", "low", "close", "adjusted_close", "volume"]]
    config.DATA_DIR.mkdir(exist_ok=True)
    data.to_csv(config.RAW_FILE, index=False)
    print(data.shape)


if __name__ == "__main__":
    main()
