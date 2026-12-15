"""Stage 4: evaluate every model out of sample. Writes tables to results/."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import MCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volforecast import config, evaluation as ev  # noqa: E402

BASE = "HAR-X"
STRUCTURED = ["EWMA", "GARCH", "GARCH-t", "GJR-t", "HAR", "HAR-X"]
ML = ["GBM-local", "GBM-global", "GBM-hybrid", "RF-global", "LSTM"]
# The combination was specified before any out-of-sample result was examined:
# an equal-weighted average of one linear, one tree-based and one neural model.
COMBO = ["HAR-X", "GBM-global", "LSTM"]


def load_forecasts():
    fc = dict(pd.read_pickle(config.CACHE_DIR / "forecasts" / "benchmarks.pkl")["forecasts"])
    for m in ML:
        fc[m] = pd.read_pickle(config.CACHE_DIR / "forecasts" / "ml" / f"{m}.pkl")[config.ASSETS]
    fc["Combination"] = sum(fc[m] for m in COMBO) / len(COMBO)
    return fc


def main():
    d = pd.read_pickle(config.CACHE_DIR / "stage1_data.pkl")
    test = d["returns"].index[config.WE:]
    ret = d["returns"].loc[test]
    gk = d["proxy"]["gk"].loc[test]
    r2 = d["proxy"]["sq_return"].loc[test]
    vix_prev = d["vix"].shift(1).loc[test]
    fc = load_forecasts()
    models = list(fc)
    for m, f in fc.items():
        assert f.index.equals(test) and list(f.columns) == config.ASSETS and np.isfinite(f.values).all() \
            and (f.values > 0).all(), m
    res = config.RESULTS_DIR
    res.mkdir(exist_ok=True)

    # 1. mean QLIKE against the range-based proxy, by asset, and relative to HAR-X
    q = {m: ev.qlike(fc[m], gk) for m in models}
    tab = pd.DataFrame({m: q[m].mean() for m in models}).T
    tab["Average"] = tab.mean(axis=1)
    rel = tab.div(tab.loc[BASE], axis=1)
    tab.to_csv(res / "qlike_gk.csv"); rel.to_csv(res / "qlike_gk_relative.csv")
    print("Mean QLIKE (range-based proxy), relative to HAR-X")
    print(rel.round(3).to_string())

    # 2. Diebold-Mariano tests against HAR-X: per asset, and pooled across assets
    rows = []
    for m in models:
        if m == BASE:
            continue
        row = {"Model": m}
        for a in config.ASSETS:
            row[a] = ev.dm_test(q[m][a], q[BASE][a])[0]
        pooled = (q[m] - q[BASE]).mean(axis=1)            # cross-asset average each day
        row["Pooled t"], row["Pooled p"] = ev.dm_test(pooled, np.zeros(len(pooled)))
        row["Assets better (5%)"] = int(sum(row[a] < -1.96 for a in config.ASSETS))
        row["Assets worse (5%)"] = int(sum(row[a] > 1.96 for a in config.ASSETS))
        rows.append(row)
    dm = pd.DataFrame(rows).set_index("Model")
    dm.to_csv(res / "dm_vs_harx.csv")
    print("\nDiebold-Mariano t-statistics against HAR-X (negative = better than HAR-X)")
    print(dm.round(2).to_string())

    # 3. robustness to the proxy: squared returns (raw QLIKE, so zero returns are allowed)
    rows = []
    for m in models:
        diff = (ev.qlike_raw(fc[m], r2) - ev.qlike_raw(fc[BASE], r2))
        t, p = ev.dm_test(diff.mean(axis=1), np.zeros(len(diff))) if m != BASE else (np.nan, np.nan)
        rows.append({"Model": m, "Mean loss difference vs HAR-X": diff.values.mean(), "Pooled DM t": t, "Pooled DM p": p})
    sq = pd.DataFrame(rows).set_index("Model")
    sq.to_csv(res / "qlike_sqreturn_vs_harx.csv")
    print("\nQLIKE against squared returns: difference from HAR-X (negative = better)")
    print(sq.round(4).to_string())

    # 4. model confidence set (Hansen, Lunde and Nason, 2011), 90% level, per asset
    mcs_rows = {}
    for a in config.ASSETS:
        losses = pd.DataFrame({m: q[m][a].to_numpy() for m in models})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mcs = MCS(losses, size=0.10, reps=2000, block_size=20, method="R", seed=config.SEED)
            mcs.compute()
        mcs_rows[a] = {m: m in set(mcs.included) for m in models}
    mcs_tab = pd.DataFrame(mcs_rows)
    mcs_tab["Assets in MCS"] = mcs_tab.sum(axis=1)
    mcs_tab.to_csv(res / "mcs_90.csv")
    print("\n90% model confidence set: number of assets for which each model is included")
    print(mcs_tab["Assets in MCS"].to_string())

    # 5. calm and stressed markets: previous day's VIX above or below 30
    stress = vix_prev > 30
    reg = pd.DataFrame({m: [q[m][~stress].values.mean(), q[m][stress].values.mean()] for m in models},
                       index=["VIX <= 30", "VIX > 30"]).T
    reg_rel = reg.div(reg.loc[BASE], axis=1)
    reg_rel["Days with VIX > 30"] = int(stress.sum())
    reg_rel.to_csv(res / "qlike_by_regime_relative.csv")
    print(f"\nMean QLIKE relative to HAR-X by regime ({int(stress.sum())} stressed days)")
    print(reg_rel.round(3).to_string())

    # 6. VaR: filtered historical simulation with each model's own standardised returns
    rows = []
    for m in models:
        for a in config.ASSETS:
            var = ev.fhs_var(ret[a], fc[m][a], p=0.01, window=750)
            ok = var.notna()
            eta = (ret[a][ok] < -var[ok]).astype(int).to_numpy()
            rows.append({"Model": m, "Asset": a, "Days": int(ok.sum()), "Violations": int(eta.sum()),
                         "VR": eta.sum() / (0.01 * ok.sum()),
                         "Coverage p": ev.bernoulli_coverage(eta, 0.01)[1],
                         "Independence p": ev.independence(eta)[1]})
    vb = pd.DataFrame(rows)
    vb["Pass both (5%)"] = (vb["Coverage p"] > 0.05) & (vb["Independence p"] > 0.05)
    vb.to_csv(res / "var_backtests.csv", index=False)
    vsum = vb.groupby("Model", sort=False).agg(**{"Mean VR": ("VR", "mean"),
                                                 "Assets passing both": ("Pass both (5%)", "sum"),
                                                 "Assets failing independence": ("Independence p", lambda s: int((s <= 0.05).sum()))})
    vsum.to_csv(res / "var_summary.csv")
    print(f"\n1% FHS VaR backtests ({int(vb['Days'].iloc[0])} days per asset)")
    print(vsum.round(3).to_string())

    # 7. pooled MSE against the proxy, relative to HAR-X (a non-robust check)
    mse = pd.Series({m: ev.mse(fc[m], gk).values.mean() for m in models})
    (mse / mse[BASE]).to_csv(res / "mse_gk_relative.csv")
    print("\nPooled MSE relative to HAR-X:", (mse / mse[BASE]).round(3).to_dict())

    # 8. robustness: the ranking without the COVID crash (19 February to 30 April 2020)
    crash = (test >= "2020-02-19") & (test <= "2020-04-30")
    ex = pd.Series({m: q[m][~crash].values.mean() for m in models})
    (ex / ex[BASE]).to_csv(res / "qlike_ex_covid_relative.csv")
    print(f"\nPooled QLIKE relative to HAR-X without the COVID crash ({int(crash.sum())} days removed):",
          (ex / ex[BASE]).round(3).to_dict())

    # 9. size of the largest forecasts relative to the proxy (over-reaction in stress)
    over = pd.Series({m: float((fc[m] / gk).max().max()) for m in models})
    peak = pd.Series({m: float(fc[m].max().max()) for m in models})
    pd.DataFrame({"Max forecast (%^2)": peak, "Max forecast / proxy": over}).to_csv(res / "extreme_forecasts.csv")
    print("\nLargest forecast (daily variance, %^2):", peak.round(1).to_dict())

    # yearly pooled QLIKE relative to HAR-X, for the figure
    daily = pd.DataFrame({m: q[m].mean(axis=1) for m in models})
    counts = daily.groupby(test.year).size()
    yearly = daily.groupby(test.year).mean()[counts >= 100]    # drop the 8 forecast days of 2011
    yearly.div(yearly[BASE], axis=0).to_csv(res / "qlike_yearly_relative.csv")


if __name__ == "__main__":
    main()
