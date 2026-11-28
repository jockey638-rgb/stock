"""테스트용 합성 시세 생성기 (네트워크 없이 결정적으로 재현 가능)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def from_returns(returns, seed: int = 0, noise: float = 0.0, start: float = 100.0,
                 volume: float = 1_000_000.0, begin: str = "2022-01-03") -> pd.DataFrame:
    """일간 로그수익률 배열 → OHLCV. noise>0 이면 정규분포 잡음을 더한다."""
    rng = np.random.default_rng(seed)
    r = np.asarray(returns, dtype=float)
    if noise:
        r = r + rng.normal(0, noise, len(r))
    close = start * np.exp(np.cumsum(r))
    prev = np.r_[start, close[:-1]]
    high = np.maximum(prev, close) * 1.005
    low = np.minimum(prev, close) * 0.995
    vol = np.full(len(close), volume) * (1 + rng.uniform(-0.1, 0.1, len(close)))
    idx = pd.bdate_range(begin, periods=len(close))
    return pd.DataFrame({"Open": prev, "High": high, "Low": low, "Close": close, "Volume": vol},
                        index=idx)


def alternating(n: int, up: float, down: float) -> np.ndarray:
    """+up, -down 를 번갈아 (잡음 없이 RSI 가 0/100 으로 붙지 않게)."""
    return np.array([up if i % 2 == 0 else -down for i in range(n)])


def uptrend(n: int = 600, seed: int = 1) -> pd.DataFrame:
    return from_returns(np.full(n, 0.0015), seed=seed, noise=0.006)


def downtrend(n: int = 600, seed: int = 2) -> pd.DataFrame:
    return from_returns(np.r_[np.full(200, 0.0005), np.full(n - 200, -0.0018)], seed=seed, noise=0.006)
