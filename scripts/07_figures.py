"""Stage 6: figures for the technical report (written to results/figures/)."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

load_forecasts = import_module("05_evaluate").load_forecasts

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})
COL = {"HAR-X": "#1f4e79", "GJR-t": "#7f7f7f", "GBM-global": "#c8961e", "RF-global": "#2e8b57",
       "LSTM": "#c00000", "Combination": "#6a3d9a", "GBM-local": "#e6a700", "HAR": "#5b9bd5"}


def main():
    res, figs = config.RESULTS_DIR, config.RESULTS_DIR / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # Figure 1: relative QLIKE heatmap
    rel = pd.read_csv(res / "qlike_gk_relative.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    shown = rel.clip(upper=1.4)
    im = ax.imshow(shown.values, cmap="RdYlGn_r", vmin=0.9, vmax=1.4, aspect="auto")
    ax.set_xticks(range(rel.shape[1]), rel.columns, rotation=45, ha="right")
    ax.set_yticks(range(rel.shape[0]), rel.index)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            ax.text(j, i, f"{rel.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03, label="QLIKE relative to HAR-X")
    fig.tight_layout()
    fig.savefig(figs / "fig1_relative_qlike.png", dpi=300)
    plt.close(fig)

    # Figure 2: yearly pooled QLIKE relative to HAR-X
    yr = pd.read_csv(res / "qlike_yearly_relative.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for m in ["GJR-t", "HAR", "GBM-local", "GBM-global", "RF-global", "LSTM", "Combination"]:
        ax.plot(yr.index, yr[m], marker="o", ms=3, lw=1.2, color=COL[m], label=m)
    ax.axhline(1, color="black", lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.9, 1, 1.25, 1.5, 2, 3])
    ax.set_yticklabels(["0.9", "1", "1.25", "1.5", "2", "3"])
    ax.minorticks_off()
    ax.set_ylabel("QLIKE relative to HAR-X")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "fig2_yearly_relative_qlike.png", dpi=300)
    plt.close(fig)

    # Figure 3: forecasts around the COVID crash for SPY and HYG
    d = pd.read_pickle(config.CACHE_DIR / "stage1_data.pkl")
    fc = load_forecasts()
    win = (fc["HAR-X"].index >= "2020-02-10") & (fc["HAR-X"].index <= "2020-05-15")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=False)
    for ax, a in zip(axes, ["SPY", "HYG"]):
        idx = fc["HAR-X"].index[win]
        ax.plot(idx, np.sqrt(252 * d["proxy"]["gk"][a].loc[idx]), color="#bfbfbf", lw=1, label="Realised (range proxy)")
        for m in ["GJR-t", "HAR-X", "GBM-global", "LSTM", "Combination"]:
            ax.plot(idx, np.sqrt(252 * fc[m][a].loc[idx]), color=COL[m], lw=1.1, label=m)
        ax.set_yscale("log")
        ax.set_title(a, loc="left")
        ax.set_ylabel("Volatility (% p.a., log scale)")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "fig3_covid_forecasts.png", dpi=300)
    plt.close(fig)

    # Figure 4: permutation importance
    imp = pd.read_csv(res / "gbm_permutation_importance.csv", index_col=0).iloc[:, 0].sort_values()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(imp.index, imp.values, color="#1f4e79")
    ax.set_xlabel("Share of permutation importance (GBM-global, average of yearly models)")
    fig.tight_layout()
    fig.savefig(figs / "fig4_importance.png", dpi=300)
    plt.close(fig)
    print("figures written to", figs)


if __name__ == "__main__":
    main()
