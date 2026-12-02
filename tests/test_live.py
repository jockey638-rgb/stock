"""현재가 (네이버 실시간·Yahoo spark) 파싱과 장 시간에 따른 선택."""

import pandas as pd
import pytest

from stockscan import live


def naver(*rows):
    return {"datas": [dict(itemCode=c, closePrice=p, compareToPreviousClosePrice=d,
                           compareToPreviousPrice={"code": code, "name": name},
                           localTradedAt="2026-12-02T10:00:00+09:00") for c, p, d, code, name in rows]}


def test_parse_naver_signs():
    q = live.parse_naver(naver(("005930", "199,250", "6,050", "2", "RISING"),
                               ("0098F0", "9,700", "295", "5", "FALLING"),
                               ("069500", "85,000", "-1,000", "4", "LOWER_LIMIT"),
                               ("058470", "54,600", "0", "3", "EVEN"),
                               ("BAD", "", "0", "3", "EVEN")))
    assert q["005930"].price == 199250 and q["005930"].prev_close == 193200
    assert q["005930"].change_pct == pytest.approx(3.13)
    assert q["0098F0"].prev_close == 9995 and q["0098F0"].change_pct < 0  # 하락은 부호 없이 와도 −
    assert q["069500"].prev_close == 86000
    assert q["058470"].change_pct == 0 and "BAD" not in q
    assert q["005930"].source == "네이버"


def test_parse_spark():
    payload = {"spark": {"result": [
        {"symbol": "QQQ", "response": [{"meta": {"regularMarketPrice": 670.01, "chartPreviousClose": 658.15,
                                                  "regularMarketTime": 1796158801,
                                                  "exchangeTimezoneName": "America/New_York"}}]},
        {"symbol": "NOPE", "response": []}]}}
    q = live.parse_spark(payload)
    assert set(q) == {"QQQ"} and q["QQQ"].change_pct == pytest.approx(1.80)
    assert q["QQQ"].at.endswith("-05:00") and q["QQQ"].source == "Yahoo"


class FakeHTTP:
    def __init__(self, fail_naver=False):
        self.calls, self.fail_naver = [], fail_naver

    def request(self, method, url, headers=None, timeout=None, params=None):
        self.calls.append(url if params is None else f"{url}?{params['symbols']}")

        class R:
            def __init__(s, body, status=200):
                s.body, s.status_code = body, status

            def raise_for_status(s):
                if s.status_code >= 400:
                    raise RuntimeError("HTTP")

            def json(s):
                return s.body
        if "naver" in url:
            if self.fail_naver:
                return R({}, 500)
            return R(naver(("005930", "200,000", "1,000", "2", "RISING")))
        meta = lambda p: [{"meta": {"regularMarketPrice": p, "chartPreviousClose": p - 1}}]
        return R({"spark": {"result": [{"symbol": s, "response": meta(100.0)}
                                       for s in params["symbols"].split(",")]}})


def test_live_quotes_only_for_open_markets_and_falls_back_to_yahoo():
    kst_open = pd.Timestamp("2026-12-02 10:00", tz="Asia/Seoul")
    http = FakeHTTP()
    q = live.live_quotes(["005930.KS", "069500.KS", "QQQ", "^VIX"], now=kst_open, session=http)
    assert q["005930.KS"].source == "네이버" and q["069500.KS"].source == "Yahoo"  # 네이버에 없으면 Yahoo
    assert "QQQ" not in q and "^VIX" not in q  # 미국 장은 닫힘, 지수는 안 받음
    assert http.calls[0].endswith("/stock/005930,069500")
    us_open = pd.Timestamp("2026-12-01 10:00", tz="America/New_York")
    assert set(live.live_quotes(["005930.KS", "QQQ"], now=us_open, session=FakeHTTP())) == {"QQQ"}
    down = live.live_quotes(["005930.KS"], now=kst_open, session=FakeHTTP(fail_naver=True))
    assert down["005930.KS"].source == "Yahoo"  # 네이버가 안 되면 Yahoo (15~20분 지연)
    closed = pd.Timestamp("2026-12-02 20:00", tz="Asia/Seoul")
    http = FakeHTTP()
    assert live.live_quotes(["005930.KS"], now=closed, session=http) == {} and not http.calls
