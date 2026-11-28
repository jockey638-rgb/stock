import io

import numpy as np
import pandas as pd
import pytest

from stockscan.data import (DataError, clean_ohlcv, default_benchmark, fetch, load_csv,
                            symbol_candidates)
from helpers import uptrend


def test_symbol_candidates():
    assert symbol_candidates("005930") == ["005930.KS", "005930.KQ"]
    assert symbol_candidates(" aapl ") == ["AAPL"]
    assert symbol_candidates("^ks11") == ["^KS11"]
    assert symbol_candidates("") == []
    # 시장을 옮긴 종목 대비: 반대 시장도 이어서 시도
    assert symbol_candidates("247540.KQ") == ["247540.KQ", "247540.KS"]
    assert symbol_candidates("005930.ks") == ["005930.KS", "005930.KQ"]
    assert symbol_candidates("BRK-B") == ["BRK-B"]


def test_default_benchmark():
    assert default_benchmark("005930.KS") == "^KS11"
    assert default_benchmark("035720.KQ") == "^KQ11"
    assert default_benchmark("SPY") == "^GSPC"


class FakeSource:
    name = "fake"

    def __init__(self, available: dict[str, pd.DataFrame], fail: set[str] = frozenset()):
        self.available, self.fail, self.calls = available, fail, []

    def history(self, symbol, period="3y"):
        self.calls.append(symbol)
        if symbol in self.fail:
            raise DataError(f"{symbol}: boom")
        return self.available.get(symbol, pd.DataFrame())


def test_fetch_falls_back_to_kosdaq():
    df = uptrend(n=100)
    src = FakeSource({"035720.KQ": df})
    ticker, out = fetch("035720", src)
    assert ticker == "035720.KQ" and len(out) == 100
    assert src.calls == ["035720.KS", "035720.KQ"]


def test_fetch_reports_errors():
    with pytest.raises(DataError, match="boom"):
        fetch("ZZZZ", FakeSource({}, fail={"ZZZZ"}))
    with pytest.raises(DataError, match="찾지 못했습니다"):
        fetch("ZZZZ", FakeSource({}))


def test_clean_ohlcv_handles_tz_multiindex_and_dupes():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="Asia/Seoul")
    raw = pd.DataFrame({("Close", "X"): [1, 2, 3, 4], ("Open", "X"): [1, 2, 3, 4],
                        ("High", "X"): [1, 2, 3, 4], ("Low", "X"): [1, 2, 3, 4],
                        ("Volume", "X"): [10, None, 30, 40]}, index=idx)
    raw = pd.concat([raw, raw.iloc[[-1]]])
    out = clean_ohlcv(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.tz is None and out.index.is_unique and len(out) == 4
    assert out["Volume"].iloc[1] == 0


def test_clean_ohlcv_requires_close():
    with pytest.raises(DataError):
        clean_ohlcv(pd.DataFrame({"Open": [1.0]}, index=pd.to_datetime(["2024-01-01"])))


def test_load_csv_korean_headers_and_commas():
    csv = ("일자,시가,고가,저가,종가,거래량\n"
           "2024/01/03,\"71,000\",\"72,000\",\"70,500\",\"71,500\",\"1,234,567\"\n"
           "2024/01/02,\"70,000\",\"71,200\",\"69,800\",\"71,000\",\"987,654\"\n")
    df = load_csv(io.BytesIO(csv.encode("utf-8")))
    assert df.index[0] == pd.Timestamp("2024-01-02")  # 정렬됨
    assert df["Close"].tolist() == [71000.0, 71500.0]
    assert df["Volume"].iloc[-1] == 1234567


def test_load_csv_adjusted_close():
    csv = "Date,Open,High,Low,Close,Adj Close,Volume\n2024-01-02,10,12,9,11,5.5,100\n"
    df = load_csv(io.StringIO(csv))
    row = df.iloc[0]
    assert row["Close"] == 5.5 and row["Open"] == 5 and row["High"] == 6


def test_load_csv_without_date_column():
    with pytest.raises(DataError, match="날짜"):
        load_csv(io.StringIO("a,b\n1,2\n"))
