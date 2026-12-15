"""LSTM tests run in a separate Python process.

PyTorch and scikit-learn can load different copies of the OpenMP runtime on
macOS, and using both in one process can crash it, so PyTorch is never
imported in the pytest process itself.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECK = """
import sys
sys.path.insert(0, {root!r})
import numpy as np, pandas as pd
from volforecast.features import ML_COLS, build_features
from volforecast.models.lstm import lstm_walk_forward

rng = np.random.default_rng(0)
n, assets = 380, ["SPY", "AAA"]
dates = pd.bdate_range("2010-01-04", periods=n)
vol = np.exp(np.cumsum(rng.normal(0, 0.05, (n, 2)), axis=0))
r = pd.DataFrame(rng.standard_normal((n, 2)) * vol, index=dates, columns=assets)
p = r ** 2 * rng.uniform(0.6, 1.4, r.shape) + 1e-3
v = pd.Series(15 * np.exp(rng.normal(0, 0.05, n).cumsum()), index=dates)
f = build_features(r, p, v)

a = lstm_walk_forward(f, ML_COLS, 300, 100, 10, 4, [1], t_range=(300, 301))
b = lstm_walk_forward(f, ML_COLS, 300, 100, 10, 4, [1], t_range=(300, 301))
np.testing.assert_allclose(a, b)                      # same seed, same forecasts
g = f.copy()
g.loc[g["t"] >= 300, "target"] *= 10                  # change the targets of the forecast days
c = lstm_walk_forward(g, ML_COLS, 300, 100, 10, 4, [1], t_range=(300, 301))
np.testing.assert_allclose(a, c)                      # forecasts do not use them
assert len(a) == 2 * 80 and np.isfinite(a).all() and (a > 0).all()
print("ok")
"""


def test_lstm_is_deterministic_and_does_not_use_future_targets():
    out = subprocess.run([sys.executable, "-c", CHECK.format(root=str(ROOT))],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")
