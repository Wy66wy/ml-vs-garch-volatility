"""Project-wide settings. Every script reads its parameters from here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "raw_prices.csv"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

# Sample: UUP and HYG were thinly traded after their 2007 launches, so the
# common sample starts in 2008. The end date is fixed for reproducibility.
START_DATE = "2008-01-01"
END_DATE = "2026-12-11"

ASSETS = ["SPY", "QQQ", "EFA", "EEM", "TLT", "LQD", "HYG", "GLD", "DBC", "UUP"]
ASSET_CLASS = {
    "SPY": "Equity", "QQQ": "Equity", "EFA": "Equity", "EEM": "Equity",
    "TLT": "Bond", "LQD": "Bond", "HYG": "Bond",
    "GLD": "Commodity", "DBC": "Commodity",
    "UUP": "Currency",
}
VIX = "VIX"

WE = 1000           # rolling estimation window (days)
REFIT_GARCH = 5     # GARCH-type and HAR models are re-estimated every 5 days
REFIT_ML = 21       # tree models are re-trained every 21 days (about monthly)
REFIT_LSTM = 252    # the LSTM is re-trained every 252 days (about yearly)
LSTM_SEEDS = [2026, 2027, 2028]   # forecasts average three independently trained networks
SEED = 2026
