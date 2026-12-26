# Model card — PayPal (PYPL) forecasting

**Purpose.** Portfolio demonstration of honest ML/AI forecasting on real
fintech company data: next-day price, 30-day price, 21-day volatility.
**Not investment advice.** No trading strategy is claimed or backtested
for profit.

**Data.** Kaggle PYPL daily OHLCV (https://www.kaggle.com/datasets/hassanjameelahmed/paypal-pypl-stock-market-dataset), CC BY-SA 4.0,
2,660 rows, 2015-07-06–2026-01-30. A synthetic fintech ledger
dataset was evaluated first and rejected: no temporal signal.

**Validation.** Walk-forward, expanding window, retrain every 21 trading
days; 30-day task uses monthly origins. No random splits, no look-ahead
features, scalers fit on training data only.

**Headline results.** Next-day Random Forest MAPE
1.63% vs naive 1.66%;
directional accuracy ~50%. 30-day: naive beats ML. Volatility: Gradient
Boosting MAE 0.115 vs EWMA
0.140 (~18% better).

**Limits.** Price history only — no fundamentals, news, or market regime
inputs. Past backtest performance does not guarantee future accuracy.
Forecast intervals are residual-based approximations.
