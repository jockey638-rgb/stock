"""기술적 지표 계산 (pandas 기반 순수 함수).

모든 함수는 pandas Series/DataFrame 을 받아 같은 인덱스의 결과를 돌려준다.
초기 구간처럼 계산할 데이터가 부족한 곳은 NaN 으로 남긴다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder 평활 (RSI, ADX 에서 쓰는 지수평활, alpha = 1/n)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = _wilder(delta.clip(lower=0.0), n)
    loss = _wilder((-delta).clip(lower=0.0), n)
    rs = gain / loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # 하락이 전혀 없으면 loss=0 → RSI 100, 변동이 전혀 없으면 50
    out = out.mask((loss == 0) & (gain > 0), 100.0)
    out = out.mask((loss == 0) & (gain == 0), 50.0)
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.DataFrame:
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = _wilder(tr, n)
    plus_di = 100.0 * _wilder(plus_dm, n) / atr
    minus_di = 100.0 * _wilder(minus_dm, n) / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return pd.DataFrame({"adx": _wilder(dx, n), "plus_di": plus_di, "minus_di": minus_di})


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def swing_points(s: pd.Series, left: int = 5, right: int = 5, kind: str = "high") -> pd.Series:
    """스윙 고점/저점(Pivot) 위치를 True 로 표시한다.

    i 번째 값이 [i-left, i+right] 구간의 최댓값(저점이면 최솟값)일 때 피벗으로 본다.
    오른쪽 right 개 봉이 지나야 확정되므로 최근 right 개 봉에는 피벗이 생기지 않는다.
    같은 값이 연속되면 첫 번째만 남긴다.
    """
    window = left + right + 1
    if kind == "high":
        ext = s.rolling(window, center=True, min_periods=window).max()
    elif kind == "low":
        ext = s.rolling(window, center=True, min_periods=window).min()
    else:
        raise ValueError("kind must be 'high' or 'low'")
    mask = (s == ext) & ext.notna()
    # 연속 동일값(평평한 꼭대기) 중복 제거
    mask &= ~(mask.shift(1, fill_value=False) & (s == s.shift(1)))
    return mask


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """일봉 OHLCV → 주봉(금요일 마감). 마지막 주는 진행 중인 주일 수 있다."""
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    w = df[list(agg)].resample("W-FRI").agg(agg)
    return w.dropna(subset=["Close"])


def pct_change_over(s: pd.Series, n: int) -> float:
    """마지막 값이 n 봉 전 대비 몇 % 변했는지 (비율). 데이터 부족 시 NaN."""
    s = s.dropna()
    if len(s) <= n:
        return float("nan")
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1.0)
