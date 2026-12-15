"""Stage 3a: choose hyperparameters of the tree models once, using only the first
estimation window. The LSTM is tuned by 03b_tune_lstm.py in a separate process
(see run_all.py for why).

Models are fitted on days [0, 750) and scored on days [750, 1000) by the mean
QLIKE against the variance proxy, pooled over assets. All of this precedes the
first forecast day (day 1000), so the choice uses no out-of-sample information.
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402
from volforecast.evaluation import qlike  # noqa: E402
from volforecast.features import HYBRID_COLS, ML_COLS  # noqa: E402
from volforecast.models.ml import GBM, RF, design  # noqa: E402

T_FIT, T_VAL = 750, 1000
OUT = config.CACHE_DIR / "tuning.json"


def score(feats, make_model, cols, pooled):
    codes = {a: i for i, a in enumerate(sorted(feats.index.get_level_values("asset").unique()))}
    groups = [feats] if pooled else [g for _, g in feats.groupby(level="asset")]
    losses = []
    for g in groups:
        tr = g[g["t"] < T_FIT].dropna(subset=cols)
        va = g[(g["t"] >= T_FIT) & (g["t"] < T_VAL)].dropna(subset=cols)
        m = make_model().fit(design(tr, cols, pooled, codes), tr["target"].to_numpy())
        losses.append(qlike(m.predict(design(va, cols, pooled, codes)), va["target"].to_numpy()))
    return float(np.mean(np.concatenate(losses)))


def main(which):
    feats = pd.read_pickle(config.CACHE_DIR / "features.pkl")
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    gbm_grid = [dict(learning_rate=lr, max_iter=it, max_leaf_nodes=lv, min_samples_leaf=ms, l2_regularization=1.0)
                for lr, it, lv, ms in itertools.product([0.01, 0.03, 0.1], [100, 200, 500], [3, 7, 15, 31, 63], [50, 200])]
    rf_grid = [dict(n_estimators=200, min_samples_leaf=ms, max_features=mf, oob_score=True)
               for ms, mf in itertools.product([5, 20, 100], [0.2, 0.33, 0.67])]
    specs = {
        "GBM-local": (gbm_grid, lambda p: (lambda: GBM(p)), ML_COLS, False),
        "GBM-global": (gbm_grid, lambda p: (lambda: GBM(p, categorical=True)), ML_COLS, True),
        "GBM-hybrid": (gbm_grid, lambda p: (lambda: GBM(p, categorical=True)), HYBRID_COLS, True),
        "RF-global": (rf_grid, lambda p: (lambda: RF(p)), ML_COLS, True),
    }
    for name in which:
        grid, factory, cols, pooled = specs[name]
        start = time.time()
        scores = [score(feats, factory(p), cols, pooled) for p in grid]
        best = int(np.argmin(scores))
        results[name] = {"params": grid[best], "val_qlike": scores[best],
                         "grid_qlike_range": [min(scores), max(scores)]}
        print(f"{name}: best {grid[best]} val QLIKE {scores[best]:.4f} "
              f"(grid {min(scores):.4f} to {max(scores):.4f}) in {time.time() - start:.0f}s")
        OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["GBM-local", "GBM-global", "GBM-hybrid", "RF-global"])
