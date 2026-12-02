"""현재가 (요약 표·계좌를 장중 1분마다 갱신할 때 쓰는 가벼운 시세).

저점·단계 신호는 일봉(Yahoo, 3년치)으로 따로 계산하고, 여기서는 현재가와 전일 종가만 가져온다.
- 국내(.KS/.KQ): 네이버 실시간 시세 API, 여러 종목을 한 번에 (지연 없음)
- 그 외, 그리고 네이버에서 못 받은 국내 종목: Yahoo spark API, 20종목씩 한 번에
- 장이 열린 시장의 종목만 받는다 (장 밖에서는 일봉 종가를 그대로 쓰면 됨)
네트워크 오류는 밖으로 던지지 않고, 받은 것만 돌려준다.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import market_open

NAVER = "https://polling.finance.naver.com/api/realtime/domestic/stock/"
YAHOO_SPARK = "https://query1.finance.yahoo.com/v7/finance/spark"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
_DOWN = {"FALLING", "LOWER_LIMIT"}  # 네이버 등락 구분: 하락·하한가 (코드 4·5)


@dataclass(frozen=True)
class Quote:
    price: float
    prev_close: float | None
    at: str | None  # 마지막 체결 시각 (ISO, 그 시장 현지 시각)
    source: str  # "네이버" / "Yahoo"

    @property
    def change_pct(self) -> float | None:
        """전일 종가 대비 등락률 (%)."""
        if not self.prev_close:
            return None
        return round((self.price / self.prev_close - 1) * 100, 2)


def _num(text) -> float | None:
    try:
        return float(str(text).replace(",", "").replace("+", "").strip())
    except (TypeError, ValueError):
        return None


def is_kr(ticker: str) -> bool:
    return (ticker or "").upper().endswith((".KS", ".KQ"))


def parse_naver(payload: dict) -> dict[str, Quote]:
    """네이버 실시간 시세 응답 → {종목코드(6자리): Quote}."""
    out = {}
    for d in (payload or {}).get("datas") or []:
        code, price = str(d.get("itemCode") or "").upper(), _num(d.get("closePrice"))
        if not code or not price:
            continue
        diff = _num(d.get("compareToPreviousClosePrice"))
        prev = None
        if diff is not None:
            kind = (d.get("compareToPreviousPrice") or {})
            down = kind.get("name") in _DOWN or str(kind.get("code")) in ("4", "5")
            even = kind.get("name") == "EVEN" or str(kind.get("code")) == "3"
            diff = 0.0 if even else -abs(diff) if down else abs(diff)
            prev = price - diff
        out[code] = Quote(price, prev or None, d.get("localTradedAt"), "네이버")
    return out


def parse_spark(payload: dict) -> dict[str, Quote]:
    """Yahoo spark 응답 → {티커: Quote}."""
    out = {}
    for r in ((payload or {}).get("spark") or {}).get("result") or []:
        try:
            meta = r["response"][0]["meta"]
        except (KeyError, IndexError, TypeError):
            continue
        price = _num(meta.get("regularMarketPrice"))
        if not price:
            continue
        prev = _num(meta.get("chartPreviousClose") or meta.get("previousClose"))
        t = meta.get("regularMarketTime")
        at = None
        if t:
            tz = meta.get("exchangeTimezoneName") or "UTC"
            try:
                at = pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert(tz).isoformat()
            except Exception:
                at = None
        out[str(r.get("symbol") or meta.get("symbol")).upper()] = Quote(price, prev, at, "Yahoo")
    return out


def _get(session, url, **kw):
    import requests

    http = session or requests
    r = http.request("GET", url, headers={"User-Agent": _UA}, timeout=kw.pop("timeout", 5.0), **kw)
    r.raise_for_status()
    return r.json()


def naver_quotes(codes: list[str], session=None, timeout: float = 5.0) -> dict[str, Quote]:
    out: dict[str, Quote] = {}
    for i in range(0, len(codes), 50):
        part = codes[i:i + 50]
        out.update(parse_naver(_get(session, NAVER + ",".join(part), timeout=timeout)))
    return out


def yahoo_quotes(symbols: list[str], session=None, timeout: float = 5.0) -> dict[str, Quote]:
    out: dict[str, Quote] = {}
    for i in range(0, len(symbols), 20):
        part = symbols[i:i + 20]
        params = {"symbols": ",".join(part), "range": "1d", "interval": "1d"}
        out.update(parse_spark(_get(session, YAHOO_SPARK, params=params, timeout=timeout)))
    return out


def live_quotes(tickers: list[str], now: pd.Timestamp | None = None, session=None) -> dict[str, Quote]:
    """장이 열린 종목들의 현재가 {티커: Quote}. 못 받은 종목은 빠진다."""
    tickers = [t for t in dict.fromkeys(tickers) if t and not t.startswith("^") and market_open(t, now)]
    out: dict[str, Quote] = {}
    kr = {t.upper().split(".")[0]: t for t in tickers if is_kr(t)}
    if kr:
        try:
            for code, q in naver_quotes(list(kr), session=session).items():
                if code in kr:
                    out[kr[code]] = q
        except Exception:
            pass
    rest = [t for t in tickers if t not in out]
    if rest:
        try:
            got = yahoo_quotes(rest, session=session)
            for t in rest:
                if t.upper() in got:
                    out[t] = got[t.upper()]
        except Exception:
            pass
    return out
