# Can Machine Learning Beat GARCH? Out-of-Sample Volatility Forecasting Across Asset Classes

A research-grade comparison of structured econometric volatility models (EWMA, GARCH, HAR) with machine-learning models (gradient boosting, random forests and an LSTM network) for one-day-ahead volatility forecasting of ten exchange-traded funds covering equities, bonds, commodities and currencies, from 2008 to 2026.

The project asks a question that risk-management textbooks leave open: with the small, non-stationary samples typical of finance, do flexible machine-learning models forecast volatility better than parsimonious structured models out of sample, and does pooling data across assets close the gap?

## Design

**Assets.** SPY, QQQ, EFA, EEM (equities), TLT, LQD, HYG (bonds), GLD, DBC (commodities) and UUP (US dollar), with the VIX index as a predictor. Daily open, high, low and close prices from EOD Historical Data; the common sample starts in January 2008, after the thinly traded launch period of the youngest funds.

**A better volatility proxy.** Forecasts are evaluated against a range-based estimator of daily variance: the Garman and Klass (1980) intraday estimator plus the squared overnight return. Range-based estimators are far less noisy than squared returns, and the overnight term matters because these ETFs trade only during US hours while their underlying markets (foreign equities, gold) move around the clock. Without it, the proxy would miss a large part of the close-to-close variance for several assets. All results are also checked against squared returns.

**Models.**

| Family | Models |
|---|---|
| Structured | EWMA (RiskMetrics), GARCH(1,1), GARCH-t, GJR-GARCH-t |
| Econometric | HAR (Corsi, 2009) on log variance; HAR-X, adding implied variance from the VIX and a leverage term |
| Machine learning | Histogram gradient boosting per asset (local) and pooled across assets (global); a hybrid that adds the EWMA filter as an input; a pooled random forest |
| Deep learning | A pooled LSTM network on 22-day sequences of predictors |
| Combination | An equal-weighted average of HAR-X, pooled gradient boosting and the LSTM, specified before any out-of-sample result was examined |

**Out-of-sample protocol.** Every forecast uses only information available at the previous close. Models are re-estimated on a rolling 1,000-day window (GARCH-type and HAR models every 5 days, tree models every 21 days, the LSTM every 252 days) and forecast the next day over roughly 3,760 out-of-sample days. Hyperparameters are chosen once, on the first estimation window only, by a time-ordered validation split. Gradient boosting is trained with the gamma deviance and the LSTM with the QLIKE loss, so their training objective is the evaluation loss (the gamma deviance is twice the QLIKE loss).

**Evaluation.**
- QLIKE loss (Patton, 2011), robust to noise in the volatility proxy, with Diebold and Mariano (1995) tests per asset and pooled across assets
- The model confidence set of Hansen, Lunde and Nason (2011)
- Performance in calm and stressed markets (previous day's VIX above 30) and with the COVID crash excluded
- 1% Value-at-Risk from each model by filtered historical simulation, backtested with the Bernoulli coverage and Christoffersen (1998) independence tests
- Permutation importance for the pooled boosting model and the estimated HAR-X coefficients

## What the analysis shows

- A linear HAR model augmented with VIX-implied variance is the hardest benchmark to beat. It is the only model in the model confidence set for every asset, and none of the machine-learning models outperforms it significantly on any asset.
- Pooling matters. Gradient boosting trained separately on each asset performs worst of all models in turbulent periods; trained on all ten assets at once it improves substantially, and the tuning procedure itself chooses much richer trees when more data are available.
- In calm markets the machine-learning models come close to HAR-X. The gap opens in crises: tree ensembles cannot predict outside the range of their training targets, and the LSTM's bounded activations cap its output in a similar way, so in March 2020 their forecasts stayed far below realised volatility, while the GARCH and HAR families extrapolated.
- The linear model's advantage has a cost. Its implied-volatility term extrapolates aggressively, and its largest forecasts in March 2020 overshot realised variance by an order of magnitude. Squared-error loss, which punishes over-prediction heavily, ranks it last; QLIKE, which punishes under-prediction more, ranks it first. The choice of loss function is a risk-management decision, not a technicality.
- A simple equal-weighted combination of a linear, a tree-based and a neural model matches HAR-X on QLIKE while greatly reducing its extreme forecasts and its squared-error loss, which makes it the most balanced choice overall.
- For Value-at-Risk, the same tail treatment applied to all models shows that the volatility forecast still matters: the pooled boosting model produces clustered violations for several assets, while HAR-X passes both backtests for every asset and the random forest and the combination for all but one.

All results are out of sample. The full results, tables and figures are produced by the pipeline below but are not included here because they are derived from licensed data.

## Engineering

- `volforecast/`: a small package for data cleaning (split adjustment of open, high and low prices, calendar alignment, consistency checks), variance proxies, features, models, walk-forward estimation and evaluation
- Every stage caches its output, so the pipeline can be interrupted and resumed
- Fixed random seeds; the LSTM averages three independently trained networks
- 14 automated tests, including tests that alter future data and confirm that no feature, machine-learning forecast or LSTM forecast changes, a Monte Carlo check that the variance proxies are unbiased, scale equivariance of the GARCH estimates, and the identity between the gamma deviance and the QLIKE loss

## How to run

```bash
pip install -r requirements.txt
export EODHD_API_TOKEN="your_token_here"
python scripts/download_data.py      # writes data/raw_prices.csv
python scripts/run_all.py            # about 25 minutes on a laptop
pytest                               # run the tests
```

Results are written to `results/` (tables as CSV, figures as PNG). The data, cache and results folders are excluded from version control.

## Project structure

```
.
├── volforecast/
│   ├── config.py          # sample, assets, windows, seeds
│   ├── data.py            # loading, cleaning, alignment, adjustment
│   ├── proxies.py         # squared return, Parkinson, Garman-Klass, overnight
│   ├── features.py        # predictors known at the previous close
│   ├── walkforward.py     # rolling re-estimation blocks
│   ├── evaluation.py      # QLIKE, Diebold-Mariano, VaR and backtests
│   └── models/
│       ├── benchmarks.py  # EWMA and GARCH-type models
│       ├── har.py         # log-HAR with smearing correction
│       ├── ml.py          # gradient boosting and random forest
│       └── lstm.py        # pooled LSTM trained with QLIKE
├── scripts/               # 01_prepare_data.py ... 07_figures.py, run_all.py
├── tests/
└── requirements.txt
```

## References

- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
- Danielsson, J. (2011). *Financial Risk Forecasting*. Wiley.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*.
- Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *Journal of the American Statistical Association*.
- Garman, M. B. and Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*.
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*.
- Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set. *Econometrica*.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
