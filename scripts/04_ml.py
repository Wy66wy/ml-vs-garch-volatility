"""Stage 3b: walk-forward forecasts of the machine-learning models.

Each model is run in chunks of re-estimation dates that are cached in
cache/forecasts/ml/, so long runs can be interrupted and resumed.
Usage: python scripts/04_ml.py MODEL [MODEL ...]   (default: all models)
run_all.py runs the tree models and the LSTM in separate processes.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402
from volforecast.features import HYBRID_COLS, ML_COLS  # noqa: E402
from volforecast.models.ml import GBM, RF, walk_forward  # noqa: E402

OUT = config.CACHE_DIR / "forecasts" / "ml"
CHUNK = 500      # days of re-estimation dates per cached chunk
MODELS = ["GBM-local", "GBM-global", "GBM-hybrid", "RF-global", "LSTM"]


def run_chunk(name, feats, tuning, t_range):
    p = tuning[name]["params"]
    if name == "GBM-local":
        return walk_forward(feats, lambda: GBM(p), ML_COLS, config.WE, config.REFIT_ML, False, t_range)
    if name == "GBM-global":
        return walk_forward(feats, lambda: GBM(p, categorical=True), ML_COLS, config.WE, config.REFIT_ML, True, t_range)
    if name == "GBM-hybrid":
        return walk_forward(feats, lambda: GBM(p, categorical=True), HYBRID_COLS, config.WE, config.REFIT_ML, True, t_range)
    if name == "RF-global":
        return walk_forward(feats, lambda: RF(p), ML_COLS, config.WE, config.REFIT_ML, True, t_range)
    if name == "LSTM":
        # imported here so that PyTorch is only loaded in the process that runs the LSTM
        from volforecast.models.lstm import lstm_walk_forward
        return lstm_walk_forward(feats, ML_COLS, config.WE, config.REFIT_LSTM, p["seq_len"], p["hidden"],
                                 config.LSTM_SEEDS, t_range)
    raise ValueError(name)


def main(names, budget=float(os.environ.get("VOLML_TIME_BUDGET", "inf"))):
    """budget: seconds after which no new chunk is started (default: no limit)."""
    feats = pd.read_pickle(config.CACHE_DIR / "features.pkl")
    tuning = json.loads((config.CACHE_DIR / "tuning.json").read_text())
    n = int(feats["t"].max()) + 1
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for name in names:
        for lo in range(config.WE, n, CHUNK):
            path = OUT / f"{name}_{lo}.pkl"
            if path.exists():
                continue
            if time.time() - start > budget:
                print("time budget reached; run the script again to continue")
                return
            t = time.time()
            pd.to_pickle(run_chunk(name, feats, tuning, (lo, lo + CHUNK)), path)
            print(f"{name} chunk {lo}: {time.time() - t:.0f}s")
        parts = sorted(OUT.glob(f"{name}_*.pkl"), key=lambda q: int(q.stem.split("_")[-1]))
        fc = pd.concat([pd.read_pickle(q) for q in parts]).unstack("asset")[config.ASSETS]
        pd.to_pickle(fc, OUT / f"{name}.pkl")
        print(f"{name}: {fc.shape}, missing {int(fc.isna().sum().sum())}, "
              f"{fc.index[0].date()} to {fc.index[-1].date()}")


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
