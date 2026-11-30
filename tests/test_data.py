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



# ───────── 네이버 보조 시세 (Yahoo 에 없는 국내 종목) ─────────

NAVER_XML = """<?xml version="1.0" encoding="EUC-KR" ?>
<protocol><chartdata symbol="0148J0" name="TIGER" count="3" timeframe="day" precision="0" origintime="20260106">
<item data="20261125|8100|8400|8000|8295|1000" />
<item data="20261126|8300|8600|8250|8550|2000" />
<item data="20261127|8550|9200|8500|9170|3000" />
</chartdata></protocol>"""


class FakeNaver:
    def __init__(self, text=NAVER_XML, status=200):
        self.text, self.status, self.calls = text, status, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(params)

        class R:
            status_code = self.status
            content = self.text.encode("euc-kr")
        return R()


def test_naver_source_parses_daily_chart():
    from stockscan.data import NaverSource
    fake = FakeNaver()
    df = NaverSource(session=fake).history("0148J0.KS", period="3y")
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 3 and df.index[-1] == pd.Timestamp("2026-11-27") and df["Close"].iloc[-1] == 9170
    assert fake.calls[0]["symbol"] == "0148J0" and fake.calls[0]["count"] == 780
    assert NaverSource(session=fake).history("SPY").empty  # 국내 코드가 아니면 조회 안 함


def test_naver_source_errors():
    from stockscan.data import DataError, NaverSource
    with pytest.raises(DataError, match="HTTP 500"):
        NaverSource(session=FakeNaver(status=500)).history("005930.KS")
    assert NaverSource(session=FakeNaver(text="<protocol/>")).history("005930.KS").empty


def test_alphanumeric_korean_codes_are_candidates():
    assert symbol_candidates("0148j0") == ["0148J0.KS", "0148J0.KQ"]


class Empty:
    name = "empty"

    def __init__(self):
        self.calls = []

    def history(self, symbol, period="3y"):
        self.calls.append(symbol)
        return pd.DataFrame()


def test_fetch_falls_back_to_naver_for_korean_codes():
    from stockscan.data import NaverSource
    yahoo = Empty()
    t, df = fetch("0148J0", yahoo, fallback=NaverSource(session=FakeNaver()))
    assert t == "0148J0.KS" and len(df) == 3 and yahoo.calls == []  # 영문 섞인 새 코드는 네이버 먼저
    yahoo = Empty()
    t, df = fetch("005930", yahoo, fallback=NaverSource(session=FakeNaver()))
    assert t == "005930.KS" and yahoo.calls == ["005930.KS", "005930.KQ"]  # 숫자 코드는 Yahoo 먼저
    with pytest.raises(DataError):
        fetch("SPY", Empty(), fallback=NaverSource(session=FakeNaver()))  # 해외는 보조 출처 안 씀


def test_market_open_by_market_hours():
    from stockscan.data import market_open, market_of
    kst = lambda s: pd.Timestamp(s, tz="Asia/Seoul")
    assert market_of("005930.KS") == "KR" and market_of("0148J0") == "KR" and market_of("^KS11") == "KR"
    assert market_of("QQQ") == "US" and market_of("^VIX") == "US"
    assert market_open("005930.KS", kst("2026-11-30 10:00"))  # 월요일 장중
    assert not market_open("005930.KS", kst("2026-11-30 08:59"))
    assert market_open("005930.KS", kst("2026-11-30 16:05"))  # 지연 시세 확정 전까지
    assert not market_open("005930.KS", kst("2026-11-30 16:10"))
    assert not market_open("005930.KS", kst("2026-11-29 10:00"))  # 일요일
    assert market_open("QQQ", kst("2026-12-01 00:30"))  # 뉴욕 11/30 10:30
    assert not market_open("QQQ", kst("2026-11-30 10:00"))
    assert market_open("QQQ", pd.Timestamp("2026-11-30 15:00"))  # 시간대 없으면 UTC
