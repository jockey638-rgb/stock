import numpy as np
import pandas as pd
import pytest

from stockscan import indicators as ind
from helpers import from_returns


def s(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


def test_sma():
    out = ind.sma(s([1, 2, 3, 4, 5]), 3)
    assert out.isna().sum() == 2
    assert out.iloc[-1] == pytest.approx(4.0)


def test_rsi_extremes_and_balance():
    assert ind.rsi(s(np.arange(1, 60)), 14).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi(s(np.arange(60, 1, -1)), 14).iloc[-1] == pytest.approx(0.0)
    zigzag = s(100 + np.array([1 if i % 2 else -1 for i in range(100)]).cumsum())
    assert ind.rsi(zigzag, 14).iloc[-1] == pytest.approx(50.0, abs=5)
    assert ind.rsi(s(np.full(40, 10.0)), 14).iloc[-1] == pytest.approx(50.0)


def test_macd_sign_follows_trend():
    up = s(100 * np.exp(np.linspace(0, 0.5, 120)))
    down = s(100 * np.exp(np.linspace(0, -0.5, 120)))
    assert ind.macd(up)["macd"].iloc[-1] > 0
    assert ind.macd(down)["macd"].iloc[-1] < 0


def test_adx_strong_trend():
    df = from_returns(np.full(200, 0.01))
    a = ind.adx(df["High"], df["Low"], df["Close"])
    assert a["adx"].iloc[-1] > 25
    assert a["plus_di"].iloc[-1] > a["minus_di"].iloc[-1]
    df = from_returns(np.full(200, -0.01))
    a = ind.adx(df["High"], df["Low"], df["Close"])
    assert a["minus_di"].iloc[-1] > a["plus_di"].iloc[-1]


def test_obv_hand_computed():
    close = s([10, 11, 11, 10, 12])
    vol = s([100, 200, 300, 400, 500])
    assert ind.obv(close, vol).tolist() == [0, 200, 200, -200, 300]


def test_bollinger_contains_mean():
    b = ind.bollinger(s(np.sin(np.linspace(0, 10, 100)) + 10))
    last = b.iloc[-1]
    assert last["lower"] < last["mid"] < last["upper"]


def test_swing_points_single_peak_and_flat_top():
    vals = list(range(10)) + [10] + list(range(9, -1, -1))  # 꼭대기 index 10
    highs = ind.swing_points(s(vals), left=3, right=3, kind="high")
    assert list(np.flatnonzero(highs)) == [10]
    lows = ind.swing_points(s([-v for v in vals]), left=3, right=3, kind="low")
    assert list(np.flatnonzero(lows)) == [10]
    flat = [0, 1, 2, 3, 5, 5, 5, 3, 2, 1, 0]
    assert list(np.flatnonzero(ind.swing_points(s(flat), 3, 3, "high"))) == [4]


def test_swing_points_not_confirmed_at_edge():
    vals = list(range(20))  # 마지막 값이 최고지만 오른쪽 봉이 없어 피벗 아님
    assert not ind.swing_points(s(vals), 3, 3, "high").any()


def test_to_weekly_aggregation():
    idx = pd.bdate_range("2024-01-01", periods=10)  # 월~금 2주
    df = pd.DataFrame({"Open": np.arange(10.0), "High": np.arange(10.0) + 1,
                       "Low": np.arange(10.0) - 1, "Close": np.arange(10.0) + 0.5,
                       "Volume": np.ones(10)}, index=idx)
    w = ind.to_weekly(df)
    assert len(w) == 2
    first = w.iloc[0]
    assert first["Open"] == 0 and first["High"] == 5 and first["Low"] == -1
    assert first["Close"] == 4.5 and first["Volume"] == 5


def test_pct_change_over():
    assert ind.pct_change_over(s([100, 110, 121]), 2) == pytest.approx(0.21)
    assert np.isnan(ind.pct_change_over(s([1, 2]), 5))
