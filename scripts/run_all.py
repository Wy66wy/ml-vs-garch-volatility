"""Run the whole pipeline in order. Each stage caches its results, so the
pipeline can be stopped and restarted; delete cache/ and results/ to start afresh.
Expected run time on a laptop: about 25 minutes.

PyTorch and scikit-learn are never used in the same process. On macOS the two
can load different copies of the OpenMP runtime, and using both in one process
can crash Python with a segmentation fault, so the LSTM stages run on their own.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = [
    ["01_prepare_data.py"],
    ["02_benchmarks.py"],
    ["03_tune.py"],                      # tree models (scikit-learn)
    ["03b_tune_lstm.py"],                # LSTM (PyTorch)
    ["04_ml.py", "GBM-local", "GBM-global", "GBM-hybrid", "RF-global"],
    ["04_ml.py", "LSTM"],
    ["05_evaluate.py"],
    ["06_interpret.py"],
    ["07_figures.py"],
]

if __name__ == "__main__":
    for stage in STAGES:
        print(f"\n=== {' '.join(stage)} ===", flush=True)
        subprocess.run([sys.executable, str(HERE / stage[0]), *stage[1:]], check=True)
