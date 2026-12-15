"""Stage 3a (LSTM): choose the LSTM hidden size using only the first estimation window.

The network is trained on days [0, 750) with early stopping on the last 20% of
them and scored by QLIKE on days [750, 1000), before the first forecast day.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402
from volforecast.evaluation import qlike  # noqa: E402
from volforecast.features import ML_COLS  # noqa: E402
from volforecast.models import lstm as lstm_mod  # noqa: E402

T_FIT, T_VAL = 750, 1000
OUT = config.CACHE_DIR / "tuning.json"


def main():
    feats = pd.read_pickle(config.CACHE_DIR / "features.pkl")
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "LSTM" in results:
        print("LSTM already tuned:", results["LSTM"]["params"])
        return
    start = time.time()
    arrays, n_base = lstm_mod.build_arrays(feats, ML_COLS, 22)
    scores = {}
    for hidden in [16, 32]:
        pred = lstm_mod.fit_predict_block(arrays, n_base, T_FIT, T_VAL, T_FIT, 22, hidden, seeds=[config.SEED])
        y = feats["target"].reindex(pred.index).to_numpy()
        scores[hidden] = float(np.mean(qlike(pred.to_numpy(), y)))
    hidden = min(scores, key=scores.get)
    results["LSTM"] = {"params": {"hidden": hidden, "seq_len": 22}, "val_qlike": scores[hidden],
                       "grid": {str(k): v for k, v in scores.items()}}
    print(f"LSTM: hidden {hidden}, val QLIKE {scores}, {time.time() - start:.0f}s")
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
