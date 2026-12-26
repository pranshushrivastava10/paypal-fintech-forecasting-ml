"""PayPal (PYPL) fintech forecasting with ML/AI models.

Data: Kaggle "PayPal (PYPL) Stock Market Dataset" (CC BY-SA 4.0),
daily OHLCV 2015-07-06 to 2026-01-30. On Kaggle the dataset is attached
as an input; locally PYPL.csv sits in ../data/.

Three forecasting tasks, all walk-forward (no look-ahead):
1. Next-day close price   - naive, drift, ETS, Ridge, Random Forest,
                            Gradient Boosting, MLP neural network
2. 30-trading-day close   - direct ML model vs naive, monthly origins
3. Next-21-day volatility - EWMA baseline vs Ridge / RF / Gradient Boosting
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside a Kaggle/Jupyter notebook
    ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RNG = 42


def load_pypl():
    candidates = [
        Path("/kaggle/input/paypal-pypl-stock-market-dataset/PYPL.csv"),
        ROOT / "data" / "PYPL.csv",
        Path("PYPL.csv"),
    ]
    # Kaggle input folder name can vary; search as a fallback.
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates += list(kaggle_input.rglob("PYPL.csv"))
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path, parse_dates=["Date"])
            break
    else:
        raise FileNotFoundError("PYPL.csv not found; attach the Kaggle dataset")
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def add_features(df):
    d = df.copy()
    d["ret_1"] = np.log(d.Close / d.Close.shift(1))
    for lag in [1, 2, 3, 5, 10, 21]:
        d[f"ret_lag_{lag}"] = d.ret_1.shift(lag - 1)
    for win in [5, 10, 21, 50, 200]:
        d[f"ma_ratio_{win}"] = d.Close / d.Close.rolling(win).mean() - 1
    for win in [5, 21, 63]:
        d[f"vol_{win}"] = d.ret_1.rolling(win).std() * np.sqrt(252)
        d[f"mom_{win}"] = np.log(d.Close / d.Close.shift(win))
    delta = d.Close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    d["range_pct"] = (d.High - d.Low) / d.Close
    d["gap_pct"] = d.Open / d.Close.shift(1) - 1
    d["vol_chg_5"] = np.log(d.Volume / d.Volume.rolling(5).mean())
    d["dow"] = d.index.day_of_week
    d["month"] = d.index.month
    return d


FEATURES = [c for c in [
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_5", "ret_lag_10",
    "ret_lag_21", "ma_ratio_5", "ma_ratio_10", "ma_ratio_21", "ma_ratio_50",
    "ma_ratio_200", "vol_5", "vol_21", "vol_63", "mom_5", "mom_21",
    "mom_63", "rsi_14", "range_pct", "gap_pct", "vol_chg_5", "dow", "month",
]]


def ml_models():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=RNG),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=3, random_state=RNG),
        "MLP Neural Net": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.1,
                         max_iter=600, early_stopping=True, random_state=RNG)),
    }


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = pred - actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err / actual)) * 100),
    }


def walk_forward_next_day(d, test_days=252, retrain_every=21):
    """Predict next-day log return; convert back to price. Expanding window."""
    data = d.dropna(subset=FEATURES).copy()
    data["target_ret"] = np.log(data.Close.shift(-1) / data.Close)
    data = data.dropna(subset=["target_ret"])
    test = data.iloc[-test_days:]
    preds = {name: [] for name in
             ["Naive (no change)", "Drift", *ml_models().keys()]}
    ets_pred = []
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        has_ets = True
    except Exception:
        has_ets = False

    for start in range(0, test_days, retrain_every):
        block = test.iloc[start:start + retrain_every]
        train = data.loc[data.index < block.index[0]]
        X_train, y_train = train[FEATURES], train.target_ret
        models = ml_models()
        for model in models.values():
            model.fit(X_train, y_train)
        drift = y_train.iloc[-252:].mean()
        ets_fit = None
        if has_ets:
            try:
                ets_fit = ExponentialSmoothing(
                    np.log(train.Close.iloc[-756:].values), trend="add",
                    damped_trend=True).fit(optimized=True)
            except Exception:
                ets_fit = None
        for i, (date, row) in enumerate(block.iterrows()):
            base = row.Close
            preds["Naive (no change)"].append(base)
            preds["Drift"].append(base * np.exp(drift))
            for name, model in models.items():
                r = model.predict(row[FEATURES].to_frame().T)[0]
                preds[name].append(base * np.exp(r))
            if ets_fit is not None:
                ets_pred.append(float(np.exp(ets_fit.forecast(i + 1)[-1])))
            else:
                ets_pred.append(base)
    preds["ETS (Holt-Winters)"] = ets_pred
    actual = test.Close.shift(-1).values
    # actual next-day close aligned to test rows
    actual = d.Close.reindex(test.index).shift(-1)
    actual = d.Close.iloc[d.index.get_indexer(test.index) + 1].values
    results = {}
    for name, p in preds.items():
        m = metrics(actual, p)
        direction = np.sign(np.asarray(p) - test.Close.values)
        true_dir = np.sign(actual - test.Close.values)
        m["Directional_%"] = float(np.mean(direction == true_dir) * 100)
        results[name] = m
    frame = pd.DataFrame({"date": test.index, "close": test.Close.values,
                          "actual_next": actual, **preds})
    return results, frame


def direct_horizon(d, horizon=30, origins=24):
    """Direct model: features today -> log return over next `horizon` days.
    Monthly origins over the last `origins` months, expanding training."""
    data = d.dropna(subset=FEATURES).copy()
    data["target"] = np.log(data.Close.shift(-horizon) / data.Close)
    origin_idx = list(range(len(data) - horizon - origins * 21,
                             len(data) - horizon, 21))
    rows = []
    for idx in origin_idx:
        train = data.iloc[:idx - horizon].dropna(subset=["target"])
        row = data.iloc[idx]
        actual = data.Close.iloc[idx + horizon]
        entry = {"date": data.index[idx], "close": row.Close,
                 "actual": actual, "Naive (no change)": row.Close}
        for name, model in ml_models().items():
            if name == "MLP Neural Net":
                continue  # keep the horizon backtest fast and stable
            model.fit(train[FEATURES], train.target)
            entry[name] = row.Close * np.exp(
                model.predict(row[FEATURES].to_frame().T)[0])
        rows.append(entry)
    frame = pd.DataFrame(rows)
    results = {name: metrics(frame.actual, frame[name])
               for name in frame.columns if name not in
               ("date", "close", "actual")}
    return results, frame


def volatility_forecast(d, horizon=21, test_days=252, retrain_every=21):
    """Predict realised volatility over the next `horizon` trading days."""
    data = d.dropna(subset=FEATURES).copy()
    future = pd.concat(
        [data.ret_1.shift(-i) for i in range(1, horizon + 1)], axis=1)
    data["target_vol"] = future.std(axis=1) * np.sqrt(252)
    data["ewma_vol"] = data.ret_1.ewm(span=21).std() * np.sqrt(252)
    data = data.dropna(subset=["target_vol", "ewma_vol"])
    test = data.iloc[-test_days:]
    preds = {"EWMA baseline": list(test.ewma_vol)}
    models = {k: v for k, v in ml_models().items() if k != "MLP Neural Net"}
    for name in models:
        preds[name] = []
    for start in range(0, test_days, retrain_every):
        block = test.iloc[start:start + retrain_every]
        train = data.loc[data.index < block.index[0] - pd.Timedelta(days=horizon)]
        for name, model in models.items():
            model.fit(train[FEATURES], train.target_vol)
            preds[name].extend(model.predict(block[FEATURES]))
    results = {name: metrics(test.target_vol, p) for name, p in preds.items()}
    frame = pd.DataFrame({"date": test.index, "actual_vol": test.target_vol.values,
                          **preds})
    return results, frame


def future_forecast(d, horizon=30):
    """Train on all data; recursive 30-trading-day close forecast (GBM)
    with a residual-based interval, plus ETS for comparison."""
    data = d.dropna(subset=FEATURES).copy()
    data["target_ret"] = np.log(data.Close.shift(-1) / data.Close)
    train = data.dropna(subset=["target_ret"])
    model = ml_models()["Random Forest"]  # best next-day backtest
    model.fit(train[FEATURES], train.target_ret)
    resid_std = float(np.std(train.target_ret -
                             model.predict(train[FEATURES])))
    # Recursive: append predicted closes, recompute features each step.
    sim = d[["Open", "High", "Low", "Close", "Volume"]].copy()
    last_date = sim.index[-1]
    future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1),
                                  periods=horizon)
    path = []
    for date in future_dates:
        feats = add_features(sim)
        row = feats.iloc[-1]
        r = float(model.predict(row[FEATURES].to_frame().T)[0])
        nxt = float(sim.Close.iloc[-1] * np.exp(r))
        path.append(nxt)
        sim.loc[date] = [nxt, nxt, nxt, nxt, sim.Volume.iloc[-1]]
    path = np.array(path)
    band = 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1))
    frame = pd.DataFrame({
        "date": future_dates, "forecast_close": path,
        "lower_95": path * np.exp(-band), "upper_95": path * np.exp(band)})
    return frame, resid_std


def main():
    df = load_pypl()
    d = add_features(df)
    summary = {
        "rows": int(len(df)),
        "start": str(df.index.min().date()),
        "end": str(df.index.max().date()),
        "last_close": float(df.Close.iloc[-1]),
        "max_close": float(df.Close.max()),
        "max_close_date": str(df.Close.idxmax().date()),
        "annualised_vol_full": float(d.ret_1.std() * np.sqrt(252)),
    }
    print(json.dumps(summary, indent=2))

    nd_results, nd_frame = walk_forward_next_day(d)
    print("\nNext-day close, walk-forward last 252 trading days:")
    print(pd.DataFrame(nd_results).T.round(3))

    h_results, h_frame = direct_horizon(d)
    print("\n30-trading-day close, direct model, monthly origins:")
    print(pd.DataFrame(h_results).T.round(3))

    v_results, v_frame = volatility_forecast(d)
    print("\nNext-21-day realised volatility:")
    print(pd.DataFrame(v_results).T.round(4))

    fc, resid_std = future_forecast(d)
    print("\n30-trading-day forecast from", summary["end"])
    print(fc.iloc[[0, 4, 9, 20, 29]].round(2).to_string(index=False))

    out = {"summary": summary, "next_day": nd_results,
           "horizon_30d": h_results, "volatility_21d": v_results,
           "forecast_30d": fc.assign(
               date=fc.date.astype(str)).to_dict("records")}
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    nd_frame.to_csv(OUT / "next_day_backtest.csv", index=False)
    h_frame.to_csv(OUT / "horizon30_backtest.csv", index=False)
    v_frame.to_csv(OUT / "volatility_backtest.csv", index=False)
    fc.to_csv(OUT / "forecast_30d.csv", index=False)

    plt.rcParams.update({"figure.figsize": (10, 4.6),
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots()
    ax.plot(df.index, df.Close, linewidth=1.2)
    ax.set_title("PayPal (PYPL) daily close, 2015-2026")
    ax.set_ylabel("USD"); fig.tight_layout()
    fig.savefig(OUT / "pypl_close_history.svg"); plt.close(fig)

    fig, ax = plt.subplots()
    recent = df.iloc[-252:]
    ax.plot(recent.index, recent.Close, label="Actual close", linewidth=1.6)
    ax.plot(fc.date, fc.forecast_close, label="30-day Random Forest forecast",
            linewidth=1.6)
    ax.fill_between(fc.date, fc.lower_95, fc.upper_95, alpha=0.2,
                    label="95% interval")
    ax.legend(); ax.set_title("PYPL close: last year + 30-trading-day forecast")
    ax.set_ylabel("USD"); fig.tight_layout()
    fig.savefig(OUT / "forecast_30d.svg"); plt.close(fig)

    fig, ax = plt.subplots()
    mape = pd.Series({k: v["MAPE_%"] for k, v in nd_results.items()}).sort_values()
    ax.barh(mape.index, mape.values)
    ax.set_title("Next-day close MAPE % (walk-forward, last 252 days)")
    ax.set_xlabel("MAPE % (lower is better)")
    for i, v in enumerate(mape.values):
        ax.text(v + 0.02, i, f"{v:.2f}%", va="center")
    fig.tight_layout(); fig.savefig(OUT / "model_comparison_mape.svg")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(v_frame.date, v_frame.actual_vol * 100, label="Actual 21d vol %")
    ax.plot(v_frame.date, v_frame["EWMA baseline"] * 100, label="EWMA")
    best_vol = min(v_results, key=lambda k: v_results[k]["MAE"])
    if best_vol != "EWMA baseline":
        ax.plot(v_frame.date, v_frame[best_vol] * 100, label=best_vol)
    ax.legend(); ax.set_title("21-day realised volatility forecast")
    ax.set_ylabel("Annualised vol %"); fig.tight_layout()
    fig.savefig(OUT / "volatility_forecast.svg"); plt.close(fig)
    print("\nSaved metrics, backtests, forecast and charts to", OUT)


if __name__ == "__main__":
    main()
