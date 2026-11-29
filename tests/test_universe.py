import json

import pytest

from stockscan.data import DataError
from stockscan import universe as uv
from stockscan.universe import (BUILTIN, Listing, merge, parse_kind_html, parse_naver_etf_json,
                                resolve_many, resolve_one, search_local)

KIND_HTML = """
<html><head><meta http-equiv="Content-Type" content="text/html; charset=EUC-KR"></head><body>
<table border="1">
<tr><th>회사명</th><th>시장구분</th><th>종목코드</th><th>업종</th><th>상장일</th></tr>
<tr><td>삼성전자</td><td>유가</td><td>005930</td><td>통신 및 방송 장비 제조업</td><td>1975-06-11</td></tr>
<tr><td>에코프로비엠</td><td>코스닥</td><td>247540</td><td>일차전지 제조업</td><td>2019-03-05</td></tr>
<tr><td>어떤코넥스</td><td>코넥스</td><td>123456</td><td>-</td><td>2020-01-01</td></tr>
<tr><td>신규종목</td><td>유가</td><td>0001A0</td><td>-</td><td>2025-01-01</td></tr>
</table></body></html>
"""

KIND_HTML_NO_MARKET = """
<table><tr><th>회사명</th><th>종목코드</th></tr>
<tr><td>카카오</td><td>35720</td></tr></table>
"""


def test_parse_kind_html_with_market_column():
    items = parse_kind_html(KIND_HTML, "코스피")
    by = {i.name: i for i in items}
    assert by["삼성전자"].ticker == "005930.KS" and by["삼성전자"].market == "코스피"
    assert by["에코프로비엠"].ticker == "247540.KQ" and by["에코프로비엠"].market == "코스닥"
    assert "어떤코넥스" not in by  # 코넥스 제외
    assert by["신규종목"].ticker == "0001A0.KS"  # 영문 섞인 코드 유지


def test_parse_kind_html_without_market_column_pads_code():
    items = parse_kind_html(KIND_HTML_NO_MARKET, "코스피")
    assert items == [Listing("035720.KS", "카카오", "코스피", "주식")]


def test_parse_kind_html_cp949_bytes_roundtrip():
    text = uv._decode(KIND_HTML.encode("cp949"))
    assert parse_kind_html(text, "코스피")[0].name == "삼성전자"


def test_parse_naver_etf_json():
    payload = {"resultCode": "success", "result": {"etfItemList": [
        {"itemcode": "069500", "etfTabCode": 1, "itemname": "KODEX 200", "nowVal": 35000},
        {"itemcode": "133690", "etfTabCode": 4, "itemname": "TIGER 미국나스닥100"},
        {"itemcode": "", "itemname": "빈 코드"},
    ]}}
    items = parse_naver_etf_json(json.dumps(payload, ensure_ascii=False))
    assert [i.ticker for i in items] == ["069500.KS", "133690.KS"]
    assert all(i.kind == "ETF" for i in items)


class FakeResp:
    def __init__(self, content: bytes, ok: bool = True):
        self.content, self.ok = content, ok

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError("HTTP 500")


class FakeSession:
    def __init__(self, kind_ok=True, naver_ok=True):
        self.kind_ok, self.naver_ok = kind_ok, naver_ok

    def get(self, url, params=None, headers=None, timeout=None):
        if "kind" in url:
            if not self.kind_ok:
                raise ConnectionError("blocked")
            return FakeResp(KIND_HTML.encode("cp949"))
        if not self.naver_ok:
            return FakeResp(b"", ok=False)
        body = {"result": {"etfItemList": [{"itemcode": "069500", "itemname": "KODEX 200"}]}}
        return FakeResp(json.dumps(body, ensure_ascii=False).encode("cp949"))


def test_fetch_korean_listings_partial_and_total_failure():
    items, errors = uv.fetch_korean_listings(session=FakeSession(naver_ok=False))
    assert any(i.ticker == "005930.KS" for i in items)
    assert errors and "ETF" in errors[0]
    items, errors = uv.fetch_korean_listings(session=FakeSession(kind_ok=False))
    assert [i.ticker for i in items] == ["069500.KS"] and len(errors) == 2
    with pytest.raises(DataError):
        uv.fetch_korean_listings(session=FakeSession(kind_ok=False, naver_ok=False))


def test_search_local_ranking_and_aliases():
    hits = search_local(BUILTIN, "삼성전자")
    assert hits[0].ticker == "005930.KS"  # 정확히 일치가 먼저
    assert "005935.KS" in [h.ticker for h in hits]  # 삼성전자우도 포함
    assert search_local(BUILTIN, "엔비디아")[0].ticker == "NVDA"
    assert search_local(BUILTIN, "nvidia")[0].ticker == "NVDA"
    assert search_local(BUILTIN, "005930")[0].ticker == "005930.KS"
    assert search_local(BUILTIN, "kodex 200")[0].ticker == "069500.KS"  # 대소문자·공백 무시
    assert search_local(BUILTIN, "나스닥")  # 별칭으로 지수·ETF 검색
    assert search_local(BUILTIN, "   ") == []


def test_merge_dedupes_by_code():
    a = Listing("005930.KS", "삼성전자", "코스피", "주식", ("삼전",))
    b = Listing("005930.KS", "삼성전자(다른출처)", "코스피", "주식")
    c = Listing("SPY", "SPDR", "미국", "ETF")
    assert merge([a], [b, c]) == [a, c]


def test_builtin_is_consistent():
    tickers = [i.ticker for i in BUILTIN]
    assert len(tickers) == len(set(tickers))
    for it in BUILTIN:
        if it.market in ("코스피", "코스닥"):
            assert it.ticker.endswith(".KS" if it.market == "코스피" else ".KQ"), it
            assert len(it.code) == 6 and it.code.isdigit(), it


def test_search_yahoo_maps_quotes(monkeypatch):
    class FakeSearch:
        def __init__(self, query, **kw):
            self.quotes = [
                {"symbol": "AAPL", "shortname": "Apple Inc.", "exchDisp": "NASDAQ", "quoteType": "EQUITY"},
                {"symbol": "005930.KS", "shortname": "SamsungElec", "quoteType": "EQUITY"},
                {"symbol": "AAPL240119C", "quoteType": "OPTION"},
                {"symbol": "QQQ", "longname": "Invesco QQQ Trust", "exchDisp": "NASDAQ", "quoteType": "ETF"},
            ]

    import yfinance
    monkeypatch.setattr(yfinance, "Search", FakeSearch)
    items = uv.search_yahoo("apple")
    assert [i.ticker for i in items] == ["AAPL", "005930.KS", "QQQ"]
    assert items[1].market == "코스피" and items[2].kind == "ETF" and items[2].name == "Invesco QQQ Trust"


def test_search_yahoo_failure(monkeypatch):
    import yfinance

    def boom(*a, **k):
        raise ConnectionError("rate limited")

    monkeypatch.setattr(yfinance, "Search", boom)
    with pytest.raises(DataError):
        uv.search_yahoo("apple")


def test_resolve_many_names_codes_aliases():
    found, missing = resolve_many(BUILTIN, "삼성전기, lg이노텍\n리노공업; 095340 · LIG넥스원, apple, 없는회사")
    assert [f.ticker for f in found] == ["009150.KS", "011070.KS", "058470.KQ", "095340.KQ",
                                         "079550.KS", "AAPL"]
    assert missing == ["없는회사"]


def test_resolve_many_space_separated_and_dedupe():
    found, missing = resolve_many(BUILTIN, "삼성전기 LG이노텍 삼성전기, KODEX 200")
    assert [f.ticker for f in found] == ["009150.KS", "011070.KS", "069500.KS"]
    assert missing == []


def test_resolve_one_raw_tickers_and_codes():
    assert resolve_one(BUILTIN, "brk-b").ticker == "BRK-B"
    assert resolve_one(BUILTIN, "^n225").ticker == "^N225"
    assert resolve_one(BUILTIN, "msft").ticker == "MSFT"
    unknown_code = resolve_one(BUILTIN, "123456")
    assert unknown_code.ticker == "123456" and unknown_code.name == ""
    assert resolve_one(BUILTIN, "PLTRX").ticker == "PLTRX"  # 목록에 없어도 티커 형태면 허용
    assert resolve_one(BUILTIN, "samsungelectronics") is None  # 티커 형태가 아닌 영문 단어
    assert resolve_one(BUILTIN, "") is None


def test_toss_url():
    from stockscan.universe import toss_url
    base = "https://www.tossinvest.com/stocks/"
    assert toss_url("005930.KS") == base + "A005930/order"
    assert toss_url("058470.kq") == base + "A058470/order"  # 코스닥, 소문자도
    assert toss_url("QQQ") == base + "QQQ/order"
    assert toss_url("BRK-B") == base + "BRK.B/order"  # 토스 표기
    for t in ("^KS11", "^GSPC", "7203.T", "0700.HK", "EURUSD=X", "", "005930"):
        assert toss_url(t) is None, t
