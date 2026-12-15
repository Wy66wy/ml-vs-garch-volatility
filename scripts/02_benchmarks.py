"""Stage 2: structured benchmarks (EWMA, GARCH, GARCH-t, GJR-t) and HAR models.

GARCH-type forecasts are cached per asset in cache/forecasts/garch/, so the
script can be interrupted and resumed. Usage: python scripts/02_benchmarks.py [ASSET ...]
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402
from volforecast.features import HAR_COLS, HARX_COLS, build_features  # noqa: E402
from volforecast.models.benchmarks import GARCH_SPECS, ewma_forecasts, garch_forecasts  # noqa: E402
from volforecast.models.har import har_forecasts  # noqa: E402

OUT = config.CACHE_DIR / "forecasts"


def main(assets):
    d = pd.read_pickle(config.CACHE_DIR / "stage1_data.pkl")
    returns, proxy, vix = d["returns"], d["proxy"], d["vix"]
    test_index = returns.index[config.WE:]
    (OUT / "garch").mkdir(parents=True, exist_ok=True)

    for a in assets:
        path = OUT / "garch" / f"{a}.pkl"
        if path.exists():
            continue
        start = time.time()
        res = {}
        for m in GARCH_SPECS:
            var, nu, failed = garch_forecasts(returns[a], m, config.WE, config.REFIT_GARCH)
            res[m] = {"var": var, "nu": nu, "failed": failed}
        pd.to_pickle(res, path)
        print(f"{a}: GARCH-type models done in {time.time() - start:.0f}s, "
              f"failed fits {[res[m]['failed'] for m in res]}")

    if all((OUT / "garch" / f"{a}.pkl").exists() for a in config.ASSETS):
        fc = {"EWMA": ewma_forecasts(returns).loc[test_index]}
        garch = {a: pd.read_pickle(OUT / "garch" / f"{a}.pkl") for a in config.ASSETS}
        for m in GARCH_SPECS:
            fc[m] = pd.DataFrame({a: garch[a][m]["var"] for a in config.ASSETS})
        nu = {m: pd.DataFrame({a: garch[a][m]["nu"] for a in config.ASSETS}) for m in ["GARCH-t", "GJR-t"]}
        feats = build_features(returns, proxy["gk"], vix)
        fc["HAR"] = har_forecasts(feats, HAR_COLS, config.WE, config.REFIT_GARCH)[config.ASSETS]
        fc["HAR-X"] = har_forecasts(feats, HARX_COLS, config.WE, config.REFIT_GARCH)[config.ASSETS]
        pd.to_pickle({"forecasts": fc, "nu": nu}, OUT / "benchmarks.pkl")
        pd.to_pickle(feats, config.CACHE_DIR / "features.pkl")
        for m, f in fc.items():
            print(f"{m:8s} forecasts {f.shape}, missing {int(f.isna().sum().sum())}, "
                  f"first {f.index[0].date()}, last {f.index[-1].date()}")


if __name__ == "__main__":
    main(sys.argv[1:] or config.ASSETS)
