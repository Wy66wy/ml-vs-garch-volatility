"""Stage 5: what do the models use? Permutation importance for the pooled
gradient-boosting model and the average HAR-X coefficients."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402
from volforecast.features import HARX_COLS, ML_COLS  # noqa: E402
from volforecast.models.har import LogOLS  # noqa: E402
from volforecast.models.ml import GBM, design  # noqa: E402

STEP = 252   # one model per year: fitted on the previous WE days, scored on the next 252


def main():
    feats = pd.read_pickle(config.CACHE_DIR / "features.pkl")
    params = json.loads((config.CACHE_DIR / "tuning.json").read_text())["GBM-global"]["params"]
    codes = {a: i for i, a in enumerate(sorted(config.ASSETS))}
    n = int(feats["t"].max()) + 1
    names = ML_COLS + ["asset"]
    imp = []
    for t0 in range(config.WE, n - STEP + 1, STEP):
        tr = feats[(feats["t"] >= t0 - config.WE) & (feats["t"] < t0)].dropna(subset=ML_COLS)
        te = feats[(feats["t"] >= t0) & (feats["t"] < t0 + STEP)]
        m = GBM(params, categorical=True).fit(design(tr, ML_COLS, True, codes), tr["target"].to_numpy())
        r = permutation_importance(m.model_, design(te, ML_COLS, True, codes), te["target"].to_numpy(),
                                   scoring="neg_mean_gamma_deviance", n_repeats=5, random_state=config.SEED)
        imp.append(pd.Series(r.importances_mean, index=names))
    imp = pd.DataFrame(imp)
    share = imp.clip(lower=0).div(imp.clip(lower=0).sum(axis=1), axis=0).mean().sort_values(ascending=False)
    res = config.RESULTS_DIR
    share.to_csv(res / "gbm_permutation_importance.csv", header=["Share of importance"])
    print(f"GBM-global permutation importance ({len(imp)} yearly models), share of total:")
    print(share.round(3).to_string())

    rows = []
    for a, f in feats.groupby(level="asset"):
        for t0 in range(config.WE, n, STEP):
            tr = f[(f["t"] >= t0 - config.WE) & (f["t"] < t0)].dropna(subset=HARX_COLS)
            rows.append(pd.Series(LogOLS().fit(tr[HARX_COLS].to_numpy(), tr["target"].to_numpy()).beta_,
                                  index=["const"] + HARX_COLS, name=a))
    coef = pd.DataFrame(rows).groupby(level=0).mean().loc[config.ASSETS]
    coef.to_csv(res / "harx_coefficients.csv")
    print("\nHAR-X coefficients, averaged over yearly estimation windows")
    print(coef.round(3).to_string())


if __name__ == "__main__":
    main()
