# PayPal Fintech Forecasting with ML & AI

[![CI/CD](https://github.com/pranshushrivastava10/paypal-fintech-forecasting-ml/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/pranshushrivastava10/paypal-fintech-forecasting-ml/actions/workflows/ci-cd.yml)

Forecasting a real fintech company's daily price and risk with machine
learning — benchmarked honestly against simple baselines, walk-forward
validated, and explained in plain English for non-technical readers.

**Live dashboard:** https://pranshushrivastava10.github.io/paypal-fintech-forecasting-ml/dashboard/ (interactive, plain English, no install)
**Kaggle notebook:** https://www.kaggle.com/code/pranshushrivas/paypal-fintech-forecasting-with-ml-and-ai
**GitHub repo:** https://github.com/pranshushrivastava10/paypal-fintech-forecasting-ml
**Data:** [PayPal (PYPL) Stock Market Dataset on Kaggle](https://www.kaggle.com/datasets/hassanjameelahmed/paypal-pypl-stock-market-dataset)
(CC BY-SA 4.0) — 2,660 trading days, 2015-07-06 to 2026-01-30.
Last close **$52.69**; all-time high in sample
**$307.82** on 2021-07-23.

> A first candidate dataset — a multi-currency fintech transaction ledger
> (145k rows) — was checked and rejected for forecasting: daily volume was
> flat noise with no trend, weekly seasonality, or autocorrelation
> (lag-7 ≈ 0.08). Forecasting noise would be fake precision, so this
> project uses real PayPal market data instead.

## What was forecast

1. **Next-day close price** — walk-forward over the last 252 trading days,
   retraining every 21 days. Models: naive, drift, ETS (Holt-Winters),
   Ridge, Random Forest, Gradient Boosting, MLP neural network.
2. **30-trading-day close** — direct model, monthly origins, 24 backtests.
3. **Next-21-day volatility (risk)** — EWMA baseline vs ML models.

Features: lagged log returns, moving-average ratios (5–200d), momentum,
rolling volatility, RSI-14, intraday range, overnight gap, volume change,
calendar. No look-ahead: every feature uses data up to day *t* to predict
*t+1* or later.

## Results (verified local run, `outputs/metrics.json`)

### Next-day close — MAPE % (lower is better)
| Model | MAE | RMSE | MAPE_% | Directional_% |
|---|---|---|---|---|
| Naive (no change) | 1.124 | 1.665 | 1.659 | 0.000 |
| Drift | 1.120 | 1.670 | 1.654 | 54.76 |
| Ridge | 1.122 | 1.676 | 1.658 | 50.79 |
| Random Forest | 1.105 | 1.645 | 1.632 | 50.00 |
| Gradient Boosting | 1.169 | 1.675 | 1.730 | 49.21 |
| MLP Neural Net | 1.126 | 1.675 | 1.663 | 51.98 |
| ETS (Holt-Winters) | 3.491 | 4.988 | 5.172 | 49.60 |

Random Forest is best on error (**MAPE 1.63%**
vs naive 1.66%), but directional accuracy
is ~50% for every ML model — close to a coin flip. ETS trend extrapolation
fails badly on a mean-reverting series (MAPE 5.17%).

### 30-trading-day close
| Model | MAE | RMSE | MAPE_% |
|---|---|---|---|
| Naive (no change) | 5.692 | 7.261 | 8.156 |
| Ridge | 6.531 | 8.244 | 9.324 |
| Random Forest | 7.119 | 8.764 | 10.21 |
| Gradient Boosting | 7.096 | 8.350 | 10.06 |

At 30 days, **naive beats every ML model** (MAPE 8.16%).
Longer-horizon price direction is mostly unpredictable from price history alone.

### Next-21-day volatility — where ML actually helps
| Model | MAE | RMSE | MAPE_% |
|---|---|---|---|
| EWMA baseline | 0.140 | 0.172 | 46.65 |
| Ridge | 0.117 | 0.139 | 40.99 |
| Random Forest | 0.125 | 0.154 | 45.71 |
| Gradient Boosting | 0.115 | 0.145 | 42.78 |

Gradient Boosting cuts volatility-forecast MAE from
0.140 (EWMA) to 0.115
— about **18% better**. Risk clusters in time, so it is genuinely forecastable.

### 30-trading-day forecast from 2026-01-30
Random Forest (best next-day model), recursive: **$52.89**
by 2026-03-13, 95% interval
**$44.76–$62.49**. The wide band is
the honest part: treat the point forecast as a scenario, not a promise.
This is an analytics portfolio project, not investment advice.

## Repo map
- `notebooks/paypal_fintech_forecasting_ml.ipynb` — full Kaggle notebook
- `src/forecasting.py` — reproducible pipeline (metrics, backtests, charts)
- `dashboard/index.html` — interactive plain-English dashboard
- `sql/feature_queries.sql` — SQL feature engineering equivalents
- `powerbi/dax_measures.md` — Power BI measures for a BI version
- `docs/model_card.md` — model card, limits, and responsible-use notes
- `outputs/` — metrics JSON, backtest CSVs, forecast, SVG charts

## Run it
```bash
pip install pandas numpy scikit-learn statsmodels matplotlib
# place PYPL.csv in data/ (Kaggle dataset above), then:
python src/forecasting.py
```

## CI/CD (GitHub Actions)
Every push/PR to `main` runs `.github/workflows/ci-cd.yml`:
- **CI** — Python 3.11 + 3.12, installs `requirements.txt`, compile-checks,
  and runs `pytest` (feature no-look-ahead test, metrics sanity, artifact checks).
- **CD** — on push to `main` after CI passes, deploys the dashboard to
  GitHub Pages automatically. No manual publishing step.
