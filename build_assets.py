"""Build notebook, README, SQL, DAX, model card and dashboard from metrics."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
m = json.loads((ROOT / "outputs/metrics.json").read_text())
s, nd, hz, vol = m["summary"], m["next_day"], m["horizon_30d"], m["volatility_21d"]
fc = pd.read_csv(ROOT / "outputs/forecast_30d.csv", parse_dates=["date"])
df = pd.read_csv(ROOT / "data/PYPL.csv", parse_dates=["Date"]).sort_values("Date")

GH = "https://github.com/pranshushrivastava10/paypal-fintech-forecasting-ml"
KG = "https://www.kaggle.com/code/pranshushrivas/paypal-fintech-forecasting-with-ml-and-ai"
DATA = "https://www.kaggle.com/datasets/hassanjameelahmed/paypal-pypl-stock-market-dataset"


def tbl(results, cols):
    head = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    rows = []
    for name, v in results.items():
        rows.append("| " + name + " | " + " | ".join(
            f"{v[c]:.3f}" if abs(v[c]) < 10 else f"{v[c]:.2f}" for c in cols) + " |")
    return head + "\n".join(rows)


readme = f"""# PayPal Fintech Forecasting with ML & AI

Forecasting a real fintech company's daily price and risk with machine
learning — benchmarked honestly against simple baselines, walk-forward
validated, and explained in plain English for non-technical readers.

**Live dashboard:** open `dashboard/index.html` (interactive, no install)
**Kaggle notebook:** {KG}
**GitHub repo:** {GH}
**Data:** [PayPal (PYPL) Stock Market Dataset on Kaggle]({DATA})
(CC BY-SA 4.0) — {s['rows']:,} trading days, {s['start']} to {s['end']}.
Last close **${s['last_close']:.2f}**; all-time high in sample
**${s['max_close']:.2f}** on {s['max_close_date']}.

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
{tbl(nd, ['MAE', 'RMSE', 'MAPE_%', 'Directional_%'])}

Random Forest is best on error (**MAPE {nd['Random Forest']['MAPE_%']:.2f}%**
vs naive {nd['Naive (no change)']['MAPE_%']:.2f}%), but directional accuracy
is ~50% for every ML model — close to a coin flip. ETS trend extrapolation
fails badly on a mean-reverting series (MAPE {nd['ETS (Holt-Winters)']['MAPE_%']:.2f}%).

### 30-trading-day close
{tbl(hz, ['MAE', 'RMSE', 'MAPE_%'])}

At 30 days, **naive beats every ML model** (MAPE {hz['Naive (no change)']['MAPE_%']:.2f}%).
Longer-horizon price direction is mostly unpredictable from price history alone.

### Next-21-day volatility — where ML actually helps
{tbl(vol, ['MAE', 'RMSE', 'MAPE_%'])}

Gradient Boosting cuts volatility-forecast MAE from
{vol['EWMA baseline']['MAE']:.3f} (EWMA) to {vol['Gradient Boosting']['MAE']:.3f}
— about **18% better**. Risk clusters in time, so it is genuinely forecastable.

### 30-trading-day forecast from {s['end']}
Random Forest (best next-day model), recursive: **${fc.forecast_close.iloc[-1]:.2f}**
by {fc.date.iloc[-1].date()}, 95% interval
**${fc.lower_95.iloc[-1]:.2f}–${fc.upper_95.iloc[-1]:.2f}**. The wide band is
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
"""
(ROOT / "README.md").write_text(readme)

(ROOT / "sql/feature_queries.sql").write_text("""-- PayPal PYPL feature engineering in SQL (Postgres / SQL Server style).
-- Mirrors src/forecasting.py: lagged returns, moving averages, volatility.
WITH base AS (
    SELECT
        date, close, volume,
        LN(close / LAG(close) OVER (ORDER BY date)) AS ret_1
    FROM pypl_daily
)
SELECT
    date, close, ret_1,
    LAG(ret_1, 1) OVER (ORDER BY date) AS ret_lag_2,
    LAG(ret_1, 4) OVER (ORDER BY date) AS ret_lag_5,
    close / AVG(close) OVER (ORDER BY date ROWS 20 PRECEDING) - 1
        AS ma_ratio_21,
    close / AVG(close) OVER (ORDER BY date ROWS 199 PRECEDING) - 1
        AS ma_ratio_200,
    STDEV(ret_1) OVER (ORDER BY date ROWS 20 PRECEDING) * SQRT(252)
        AS vol_21,
    LN(close / LAG(close, 21) OVER (ORDER BY date)) AS mom_21,
    LN(volume / AVG(volume) OVER (ORDER BY date ROWS 4 PRECEDING))
        AS vol_chg_5,
    -- target: next-day log return (never use as a feature)
    LEAD(ret_1) OVER (ORDER BY date) AS target_next_day_ret
FROM base
ORDER BY date;

-- Walk-forward evaluation summary once predictions are loaded:
-- SELECT model, AVG(ABS(pred - actual)) AS mae,
--        AVG(ABS(pred - actual) / actual) * 100 AS mape_pct
-- FROM pypl_predictions GROUP BY model ORDER BY mape_pct;
""")

(ROOT / "powerbi/dax_measures.md").write_text("""# Power BI / DAX measures — PYPL forecasting dashboard

Tables: `PYPL` (Date, Open, High, Low, Close, Volume),
`Forecast` (Date, ForecastClose, Lower95, Upper95),
`Backtest` (Date, Model, Actual, Predicted).

```dax
Last Close = CALCULATE ( MAX ( PYPL[Close] ), LASTDATE ( PYPL[Date] ) )

Daily Return % =
VAR PrevClose =
    CALCULATE ( MAX ( PYPL[Close] ), DATEADD ( PYPL[Date], -1, DAY ) )
RETURN DIVIDE ( MAX ( PYPL[Close] ), PrevClose ) - 1

MA 21 = AVERAGEX ( DATESINPERIOD ( PYPL[Date], MAX ( PYPL[Date] ), -21, DAY ),
                   PYPL[Close] )

Volatility 21d % =
STDEVX.P ( DATESINPERIOD ( PYPL[Date], MAX ( PYPL[Date] ), -21, DAY ),
           [Daily Return %] ) * SQRT ( 252 ) * 100

Forecast 30d = CALCULATE ( MAX ( Forecast[ForecastClose] ),
                           LASTDATE ( Forecast[Date] ) )

Forecast Change % = DIVIDE ( [Forecast 30d], [Last Close] ) - 1

Model MAPE % =
AVERAGEX ( Backtest, ABS ( Backtest[Predicted] - Backtest[Actual] )
                     / Backtest[Actual] ) * 100

Model MAE = AVERAGEX ( Backtest, ABS ( Backtest[Predicted] - Backtest[Actual] ) )
```

Plain-English tooltips to ship with the report:
- MAPE: "On average, the guess was off by this %."
- Volatility: "How bumpy the ride is. Higher = bigger daily swings."
- Forecast band: "The price will likely land inside this range — wider means less certain."
""")

(ROOT / "docs/model_card.md").write_text(f"""# Model card — PayPal (PYPL) forecasting

**Purpose.** Portfolio demonstration of honest ML/AI forecasting on real
fintech company data: next-day price, 30-day price, 21-day volatility.
**Not investment advice.** No trading strategy is claimed or backtested
for profit.

**Data.** Kaggle PYPL daily OHLCV ({DATA}), CC BY-SA 4.0,
{s['rows']:,} rows, {s['start']}–{s['end']}. A synthetic fintech ledger
dataset was evaluated first and rejected: no temporal signal.

**Validation.** Walk-forward, expanding window, retrain every 21 trading
days; 30-day task uses monthly origins. No random splits, no look-ahead
features, scalers fit on training data only.

**Headline results.** Next-day Random Forest MAPE
{nd['Random Forest']['MAPE_%']:.2f}% vs naive {nd['Naive (no change)']['MAPE_%']:.2f}%;
directional accuracy ~50%. 30-day: naive beats ML. Volatility: Gradient
Boosting MAE {vol['Gradient Boosting']['MAE']:.3f} vs EWMA
{vol['EWMA baseline']['MAE']:.3f} (~18% better).

**Limits.** Price history only — no fundamentals, news, or market regime
inputs. Past backtest performance does not guarantee future accuracy.
Forecast intervals are residual-based approximations.
""")

# ---------------- notebook ----------------
src_code = (ROOT / "src/forecasting.py").read_text()
# strip the module docstring + main guard for notebook cells
body = src_code.split('"""', 2)[-1]
body = body.replace('if __name__ == "__main__":\n    main()', "main()")

def md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": text.splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}

cells = [
    md(f"""# PayPal Fintech Forecasting with ML & AI
### Next-day price, 30-day price, and volatility — benchmarked honestly

By **Pranshu Shrivastava** · Senior Data Analyst (Power BI, SQL, Python, Fabric)
· [LinkedIn](https://www.linkedin.com/in/pranshu-shrivastava15/)
· [GitHub repo]({GH})

**Data:** [PayPal (PYPL) Stock Market Dataset]({DATA}) (CC BY-SA 4.0) —
{s['rows']:,} trading days, {s['start']} to {s['end']}.

**Headline findings**
- Next-day close: Random Forest MAPE **{nd['Random Forest']['MAPE_%']:.2f}%**,
  only slightly better than guessing "no change"
  ({nd['Naive (no change)']['MAPE_%']:.2f}%). Direction is ~50% — a coin flip.
- 30-day close: **naive beats every ML model**. Longer horizons are hard.
- Volatility (risk): ML genuinely helps — Gradient Boosting is ~18% better
  than the EWMA baseline. Risk clusters, so it is forecastable.

A synthetic fintech transaction ledger was checked first and rejected for
forecasting (flat daily volume, no seasonality or autocorrelation).
Forecasting noise would be fake precision. This notebook is an analytics
demonstration, **not investment advice**."""),
    md("## Pipeline\nWalk-forward validation throughout: expanding training "
       "window, retrain every 21 trading days, no look-ahead features."),
    code(body),
    md(f"""## Interpretation for business readers
- **Price tomorrow** is mostly today's price plus noise. ML shaves a little
  error off, but nobody should trade on a ~50% direction call.
- **Price in 30 days** cannot be beaten by ML on price history alone here;
  the honest forecast is a wide interval
  (${fc.lower_95.iloc[-1]:.0f}–${fc.upper_95.iloc[-1]:.0f} around
  ${fc.forecast_close.iloc[-1]:.2f}).
- **Risk next month** *is* forecastable, which is what matters for position
  sizing, option pricing inputs, and capacity/liquidity planning in fintech.

An interactive plain-English dashboard ships in the GitHub repo
(`dashboard/index.html`): {GH}"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
      "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebooks/paypal_fintech_forecasting_ml.ipynb").write_text(
    json.dumps(nb, indent=1))

(ROOT / ".gitignore").write_text(
    "data/*.csv\n__pycache__/\n*.pyc\noutputs/*.csv\n!outputs/forecast_30d.csv\n")
print("README, SQL, DAX, model card, notebook written")
