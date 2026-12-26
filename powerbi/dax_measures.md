# Power BI / DAX measures — PYPL forecasting dashboard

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
