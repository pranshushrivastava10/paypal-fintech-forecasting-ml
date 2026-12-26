-- PayPal PYPL feature engineering in SQL (Postgres / SQL Server style).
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
