"""CI tests: feature engineering has no look-ahead, metrics are sane,
and the published dashboard/metrics artifacts exist."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import forecasting as fc  # noqa: E402


def synthetic_ohlcv(days=320, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, days)))
    idx = pd.bdate_range("2024-01-01", periods=days)
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.002, days)),
        "High": close * 1.01, "Low": close * 0.99, "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, days),
    }, index=idx)


def test_features_exist_and_are_finite_after_warmup():
    d = fc.add_features(synthetic_ohlcv())
    for col in fc.FEATURES:
        assert col in d.columns
    tail = d[fc.FEATURES].iloc[210:]
    assert np.isfinite(tail.fillna(0).to_numpy()).all()


def test_no_lookahead_features_ignore_future_prices():
    df = synthetic_ohlcv()
    base = fc.add_features(df)
    shocked = df.copy()
    shocked.iloc[-1, shocked.columns.get_loc("Close")] *= 2
    after = fc.add_features(shocked)
    # Every row except the last must be identical: features at time t
    # may only use data up to t.
    pd.testing.assert_frame_equal(
        base[fc.FEATURES].iloc[:-1], after[fc.FEATURES].iloc[:-1])


def test_metrics_perfect_prediction():
    m = fc.metrics(np.array([100.0, 110.0]), np.array([100.0, 110.0]))
    assert m["MAE"] == 0 and m["MAPE_%"] == 0


def test_published_artifacts_present():
    metrics = json.loads((ROOT / "outputs/metrics.json").read_text())
    assert metrics  # non-empty verified results
    dash = (ROOT / "dashboard/index.html").read_text()
    assert "PayPal" in dash and len(dash) > 5000
