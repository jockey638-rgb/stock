"""종목 검색.

- 국내: KRX 상장법인 목록(KIND) + 네이버 ETF 목록을 받아 이름·코드로 검색
- 해외: Yahoo Finance 검색 (영문 이름·티커)
- 기본 목록: 주요 국내 종목·ETF, 미국 대형주·ETF, 주요 지수 (한글 별칭 포함).
  외부 목록을 못 받아도 이 목록으로는 검색된다.
"""

from __future__ import annotations

import io
import json
import re
import unicodedata
from dataclasses import dataclass

import pandas as pd

from .data import DataError

KIND_URL = "https://kind.krx.co.kr/corpgeneral/corpList.do"
NAVER_ETF_URL = "https://finance.naver.com/api/sise/etfItemList.nhn"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


@dataclass(frozen=True)
class Listing:
    ticker: str  # 분석에 쓰는 Yahoo 티커 (005930.KS, SPY, ^KS11)
    name: str
    market: str  # 코스피 · 코스닥 · 미국 · 지수 ...
    kind: str  # 주식 · ETF · 지수
    aliases: tuple[str, ...] = ()

    @property
    def code(self) -> str:
        t = self.ticker
        return t.rsplit(".", 1)[0] if t.endswith((".KS", ".KQ")) else t

    def label(self) -> str:
        kind = f" {self.kind}" if self.kind not in ("주식", self.market) else ""
        return f"{self.name} · {self.code} · {self.market}{kind}"


def _l(ticker: str, name: str, market: str, kind: str, *aliases: str) -> Listing:
    return Listing(ticker, name, market, kind, tuple(aliases))


# 기본 목록 (외부 목록을 받지 못해도 검색되는 주요 종목)
BUILTIN: tuple[Listing, ...] = (
    # 국내 주식
    _l("005930.KS", "삼성전자", "코스피", "주식", "samsung", "삼전"),
    _l("005935.KS", "삼성전자우", "코스피", "주식"),
    _l("000660.KS", "SK하이닉스", "코스피", "주식", "hynix", "하이닉스"),
    _l("373220.KS", "LG에너지솔루션", "코스피", "주식", "엘지에너지솔루션"),
    _l("207940.KS", "삼성바이오로직스", "코스피", "주식"),
    _l("005380.KS", "현대차", "코스피", "주식", "현대자동차", "hyundai"),
    _l("000270.KS", "기아", "코스피", "주식", "kia"),
    _l("068270.KS", "셀트리온", "코스피", "주식", "celltrion"),
    _l("035420.KS", "NAVER", "코스피", "주식", "네이버"),
    _l("035720.KS", "카카오", "코스피", "주식", "kakao"),
    _l("005490.KS", "POSCO홀딩스", "코스피", "주식", "포스코홀딩스", "포스코"),
    _l("051910.KS", "LG화학", "코스피", "주식", "엘지화학"),
    _l("006400.KS", "삼성SDI", "코스피", "주식"),
    _l("105560.KS", "KB금융", "코스피", "주식"),
    _l("055550.KS", "신한지주", "코스피", "주식", "신한금융"),
    _l("012330.KS", "현대모비스", "코스피", "주식"),
    _l("066570.KS", "LG전자", "코스피", "주식", "엘지전자"),
    _l("015760.KS", "한국전력", "코스피", "주식", "한전"),
    _l("017670.KS", "SK텔레콤", "코스피", "주식"),
    _l("030200.KS", "KT", "코스피", "주식"),
    _l("012450.KS", "한화에어로스페이스", "코스피", "주식"),
    _l("042700.KS", "한미반도체", "코스피", "주식"),
    _l("329180.KS", "HD현대중공업", "코스피", "주식"),
    _l("034020.KS", "두산에너빌리티", "코스피", "주식"),
    _l("259960.KS", "크래프톤", "코스피", "주식"),
    _l("352820.KS", "하이브", "코스피", "주식", "hybe"),
    _l("323410.KS", "카카오뱅크", "코스피", "주식"),
    _l("009150.KS", "삼성전기", "코스피", "주식"),
    _l("011070.KS", "LG이노텍", "코스피", "주식", "엘지이노텍"),
    _l("298040.KS", "효성중공업", "코스피", "주식"),
    _l("267260.KS", "HD현대일렉트릭", "코스피", "주식", "현대일렉트릭"),
    _l("103590.KS", "일진전기", "코스피", "주식"),
    _l("003230.KS", "삼양식품", "코스피", "주식"),
    _l("090430.KS", "아모레퍼시픽", "코스피", "주식", "아모레"),
    _l("278470.KS", "에이피알", "코스피", "주식", "apr"),
    _l("483650.KS", "달바글로벌", "코스피", "주식", "달바"),
    _l("079550.KS", "LIG디펜스앤에어로스페이스", "코스피", "주식", "LIG넥스원", "LIG D&A", "엘아이지"),
    _l("058470.KQ", "리노공업", "코스닥", "주식"),
    _l("095340.KQ", "ISC", "코스닥", "주식", "아이에스시"),
    _l("247540.KQ", "에코프로비엠", "코스닥", "주식"),
    _l("086520.KQ", "에코프로", "코스닥", "주식"),
    _l("196170.KQ", "알테오젠", "코스닥", "주식"),
    _l("028300.KQ", "HLB", "코스닥", "주식", "에이치엘비"),
    # 국내 ETF
    _l("069500.KS", "KODEX 200", "코스피", "ETF", "코덱스200"),
    _l("102110.KS", "TIGER 200", "코스피", "ETF", "타이거200"),
    _l("229200.KS", "KODEX 코스닥150", "코스피", "ETF"),
    _l("122630.KS", "KODEX 레버리지", "코스피", "ETF"),
    _l("114800.KS", "KODEX 인버스", "코스피", "ETF"),
    _l("252670.KS", "KODEX 200선물인버스2X", "코스피", "ETF", "곱버스"),
    _l("233740.KS", "KODEX 코스닥150레버리지", "코스피", "ETF"),
    _l("360750.KS", "TIGER 미국S&P500", "코스피", "ETF"),
    _l("133690.KS", "TIGER 미국나스닥100", "코스피", "ETF"),
    # 미국 주식
    _l("AAPL", "애플", "미국", "주식", "apple"),
    _l("MSFT", "마이크로소프트", "미국", "주식", "microsoft", "마소"),
    _l("NVDA", "엔비디아", "미국", "주식", "nvidia"),
    _l("AMZN", "아마존", "미국", "주식", "amazon"),
    _l("GOOGL", "알파벳 A (구글)", "미국", "주식", "google", "alphabet", "구글"),
    _l("META", "메타 플랫폼스", "미국", "주식", "meta", "facebook", "페이스북"),
    _l("TSLA", "테슬라", "미국", "주식", "tesla"),
    _l("AVGO", "브로드컴", "미국", "주식", "broadcom"),
    _l("TSM", "TSMC (ADR)", "미국", "주식", "tsmc", "대만반도체"),
    _l("NFLX", "넷플릭스", "미국", "주식", "netflix"),
    _l("AMD", "AMD", "미국", "주식", "에이엠디"),
    _l("PLTR", "팔란티어", "미국", "주식", "palantir"),
    _l("INTC", "인텔", "미국", "주식", "intel"),
    _l("QCOM", "퀄컴", "미국", "주식", "qualcomm"),
    _l("MU", "마이크론", "미국", "주식", "micron"),
    _l("ASML", "ASML", "미국", "주식"),
    _l("ORCL", "오라클", "미국", "주식", "oracle"),
    _l("COST", "코스트코", "미국", "주식", "costco"),
    _l("JPM", "JP모건", "미국", "주식", "jpmorgan"),
    _l("BRK-B", "버크셔 해서웨이 B", "미국", "주식", "berkshire", "버크셔"),
    _l("KO", "코카콜라", "미국", "주식", "coca-cola"),
    _l("LLY", "일라이 릴리", "미국", "주식", "eli lilly", "릴리"),
    _l("O", "리얼티 인컴", "미국", "주식", "realty income"),
    _l("IONQ", "아이온큐", "미국", "주식", "ionq"),
    # 미국 ETF
    _l("SPY", "SPDR S&P 500 ETF", "미국", "ETF", "s&p500", "에스앤피500"),
    _l("VOO", "Vanguard S&P 500 ETF", "미국", "ETF", "s&p500", "뱅가드"),
    _l("IVV", "iShares Core S&P 500 ETF", "미국", "ETF", "s&p500"),
    _l("QQQ", "Invesco QQQ (나스닥 100)", "미국", "ETF", "나스닥100", "nasdaq100"),
    _l("QQQM", "Invesco NASDAQ 100 ETF", "미국", "ETF", "나스닥100"),
    _l("DIA", "SPDR 다우존스 ETF", "미국", "ETF", "다우", "dow"),
    _l("IWM", "iShares Russell 2000 ETF", "미국", "ETF", "러셀2000"),
    _l("VTI", "Vanguard Total Stock Market ETF", "미국", "ETF", "미국전체"),
    _l("SCHD", "Schwab U.S. Dividend Equity ETF", "미국", "ETF", "배당", "슈드"),
    _l("JEPI", "JPMorgan Equity Premium Income ETF", "미국", "ETF", "커버드콜", "제피"),
    _l("TLT", "iShares 20+ Year Treasury Bond ETF", "미국", "ETF", "미국채", "장기채"),
    _l("GLD", "SPDR Gold Shares", "미국", "ETF", "금", "gold"),
    _l("SOXX", "iShares Semiconductor ETF", "미국", "ETF", "반도체"),
    _l("SMH", "VanEck Semiconductor ETF", "미국", "ETF", "반도체"),
    _l("SOXL", "Direxion 반도체 3배 ETF", "미국", "ETF", "반도체레버리지"),
    _l("TQQQ", "ProShares UltraPro QQQ (3배)", "미국", "ETF", "나스닥레버리지"),
    _l("SQQQ", "ProShares UltraPro Short QQQ (-3배)", "미국", "ETF", "나스닥인버스"),
    _l("XLK", "Technology Select Sector SPDR", "미국", "ETF", "기술주"),
    _l("XLF", "Financial Select Sector SPDR", "미국", "ETF", "금융주"),
    _l("XLE", "Energy Select Sector SPDR", "미국", "ETF", "에너지"),
    _l("ARKK", "ARK Innovation ETF", "미국", "ETF", "아크", "캐시우드"),
    # 지수
    _l("^KS11", "코스피 지수", "지수", "지수", "kospi"),
    _l("^KQ11", "코스닥 지수", "지수", "지수", "kosdaq"),
    _l("^KS200", "코스피 200", "지수", "지수", "kospi200"),
    _l("^GSPC", "S&P 500 지수", "지수", "지수", "s&p500", "에스앤피"),
    _l("^IXIC", "나스닥 종합지수", "지수", "지수", "nasdaq", "나스닥"),
    _l("^NDX", "나스닥 100 지수", "지수", "지수", "nasdaq100", "나스닥100"),
    _l("^DJI", "다우존스 산업평균", "지수", "지수", "dow", "다우"),
    _l("^RUT", "러셀 2000 지수", "지수", "지수", "russell"),
    _l("^SOX", "필라델피아 반도체 지수", "지수", "지수", "sox", "반도체지수"),
    _l("^VIX", "VIX 변동성 지수", "지수", "지수", "vix", "공포지수"),
    _l("^N225", "닛케이 225", "지수", "지수", "nikkei", "일본"),
)


# ───────────────────────── 국내 전체 목록 ─────────────────────────

def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp949", errors="replace")


def parse_kind_html(text: str, default_market: str) -> list[Listing]:
    """KIND 상장법인 목록(HTML 표) → Listing. 코스피=.KS, 코스닥=.KQ, 코넥스는 제외."""
    tables = pd.read_html(io.StringIO(text), converters={"종목코드": str})
    if not tables:
        return []
    df = tables[0]
    name_col = next((c for c in df.columns if "회사명" in str(c)), None)
    code_col = next((c for c in df.columns if "종목코드" in str(c)), None)
    mkt_col = next((c for c in df.columns if "시장" in str(c)), None)
    if name_col is None or code_col is None:
        raise DataError("KIND 목록 형식이 바뀌었습니다 (회사명/종목코드 열 없음)")
    out: list[Listing] = []
    for _, row in df.iterrows():
        code = str(row[code_col]).strip().upper()
        if not code or code == "NAN":
            continue
        code = code.zfill(6)
        market = str(row[mkt_col]) if mkt_col is not None else default_market
        if "코스닥" in market or "KOSDAQ" in market.upper():
            market, suffix = "코스닥", ".KQ"
        elif "유가" in market or "코스피" in market or "KOSPI" in market.upper():
            market, suffix = "코스피", ".KS"
        else:  # 코넥스 등은 Yahoo 데이터가 없어 제외
            continue
        out.append(Listing(code + suffix, str(row[name_col]).strip(), market, "주식"))
    return out


def parse_naver_etf_json(text: str) -> list[Listing]:
    data = json.loads(text)
    items = (data.get("result") or {}).get("etfItemList") or []
    out = []
    for it in items:
        code = str(it.get("itemcode", "")).strip().upper()
        name = str(it.get("itemname", "")).strip()
        if code and name:
            out.append(Listing(code.zfill(6) + ".KS", name, "코스피", "ETF"))
    return out


def fetch_korean_listings(timeout: float = 6.0, session=None) -> tuple[list[Listing], list[str]]:
    """국내 상장 주식(코스피·코스닥)과 ETF 전체 목록. (목록, 실패 메시지들)

    세 요청을 동시에 보내 느린 출처가 있어도 최대 timeout 초 안에 끝난다.
    모든 출처가 실패하면 DataError.
    """
    from concurrent.futures import ThreadPoolExecutor

    import requests

    get = session.get if session is not None else requests.get
    headers = {"User-Agent": _UA}

    def kind(market_type: str, label: str) -> list[Listing]:
        r = get(KIND_URL, params={"method": "download", "searchType": "13",
                                  "marketType": market_type}, headers=headers, timeout=timeout)
        r.raise_for_status()
        return parse_kind_html(_decode(r.content), label)

    def etf() -> list[Listing]:
        r = get(NAVER_ETF_URL, headers=headers, timeout=timeout)
        r.raise_for_status()
        return parse_naver_etf_json(_decode(r.content))

    jobs = [("코스피 종목", kind, ("stockMkt", "코스피")),
            ("코스닥 종목", kind, ("kosdaqMkt", "코스닥")),
            ("ETF", etf, ())]
    out: list[Listing] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [(label, pool.submit(fn, *args)) for label, fn, args in jobs]
        for label, fut in futures:
            try:
                out += fut.result()
            except Exception as e:
                errors.append(f"{label} 목록 실패 ({type(e).__name__})")
    if not out:
        raise DataError("국내 종목 목록을 받지 못했습니다: " + "; ".join(errors))
    return out, errors


# ───────────────────────── 검색 ─────────────────────────

def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().replace(" ", "")


def merge(*groups) -> list[Listing]:
    """여러 목록을 합치고 같은 종목(코드 기준)은 먼저 나온 것만 남긴다."""
    seen: set[str] = set()
    out: list[Listing] = []
    for g in groups:
        for it in g:
            key = it.code.upper()
            if key not in seen:
                seen.add(key)
                out.append(it)
    return out


def search_local(listings, query: str, limit: int = 12) -> list[Listing]:
    """이름·코드·별칭으로 검색. 정확히 일치 > 앞부분 일치 > 포함 순."""
    q = _norm(query)
    if not q:
        return []
    scored = []
    for i, it in enumerate(listings):
        code, tick = it.code.lower(), it.ticker.lower()
        names = [_norm(it.name)] + [_norm(a) for a in it.aliases]
        if q in (code, tick):
            score = 0
        elif q in names:
            score = 1
        elif any(n.startswith(q) for n in names):
            score = 2
        elif code.startswith(q):
            score = 3
        elif any(q in n for n in names):
            score = 4
        else:
            continue
        scored.append((score, len(it.name), i, it))
    scored.sort(key=lambda x: x[:3])
    return [x[3] for x in scored[:limit]]


_SPLIT = re.compile(r"[,\n;·\t、，]+")
_TICKER_LIKE = re.compile(r"^\^?[A-Z0-9]{1,6}([.\-][A-Z0-9]{1,4})?$")  # AAPL, BRK-B, ^KS11, 005930.KS


def resolve_one(listings, token: str) -> Listing | None:
    """이름·코드·티커 하나를 정확히 일치하는 종목으로 바꾼다 (부분 일치는 하지 않음)."""
    q = _norm(token)
    if not q:
        return None
    for it in listings:
        if q in (it.code.lower(), it.ticker.lower()):
            return it
    for it in listings:
        if q == _norm(it.name) or q in (_norm(a) for a in it.aliases):
            return it
    raw = token.strip().upper()
    if raw.isdigit() and len(raw) == 6:  # 목록에 없는 국내 코드도 허용 (시장은 분석 때 자동 판별)
        return Listing(raw, "", "", "주식")
    if raw.isascii() and _TICKER_LIKE.match(raw):  # 해외 티커로 보고 그대로 추가
        return Listing(raw, "", "", "")
    return None


def resolve_many(listings, text: str) -> tuple[list[Listing], list[str]]:
    """쉼표·줄바꿈으로 구분한 여러 종목을 찾는다. (찾은 종목, 못 찾은 입력)

    '삼성전기 LG이노텍' 처럼 띄어쓰기로만 나눈 경우도 각각 찾아 본다.
    """
    found: list[Listing] = []
    missing: list[str] = []
    seen: set[str] = set()

    def push(it: Listing) -> None:
        if it.ticker not in seen:
            seen.add(it.ticker)
            found.append(it)

    for token in (t.strip() for t in _SPLIT.split(text or "")):
        if not token:
            continue
        hit = resolve_one(listings, token)
        if hit is not None:
            push(hit)
            continue
        parts = token.split()
        hits = [resolve_one(listings, p) for p in parts] if len(parts) > 1 else []
        if hits and all(h is not None for h in hits):
            for h in hits:
                push(h)
        else:
            missing.append(token)
    return found, missing


_YAHOO_KIND = {"EQUITY": "주식", "ETF": "ETF", "INDEX": "지수"}


def search_yahoo(query: str, limit: int = 8) -> list[Listing]:
    """Yahoo Finance 검색 (영문 이름·티커). 실패하면 DataError."""
    try:
        import yfinance as yf

        res = yf.Search(query, max_results=limit, news_count=0, lists_count=0,
                        recommended=0, include_cb=False, raise_errors=True)
        quotes = res.quotes or []
    except Exception as e:
        raise DataError(f"Yahoo 검색 실패 ({type(e).__name__})") from e
    out = []
    for q in quotes:
        kind = _YAHOO_KIND.get(str(q.get("quoteType", "")).upper())
        sym = q.get("symbol")
        if not kind or not sym:
            continue
        name = q.get("shortname") or q.get("longname") or sym
        market = q.get("exchDisp") or q.get("exchange") or ""
        if sym.endswith(".KS"):
            market = "코스피"
        elif sym.endswith(".KQ"):
            market = "코스닥"
        out.append(Listing(sym, name, market, kind))
    return out


# ───────────────────────── 토스증권 링크 ─────────────────────────

TOSS_BASE = "https://www.tossinvest.com/stocks"
_KR_TICKER = re.compile(r"^([0-9A-Z]{6})\.(KS|KQ)$")
_US_TICKER = re.compile(r"^[A-Z]{1,5}(-[A-Z]{1,2})?$")


def toss_url(ticker: str) -> str | None:
    """토스증권 종목 상세(주문) 화면 주소. 국내·미국 종목/ETF 만, 지수·기타 시장은 None.

    국내는 'A'+6자리 코드, 미국은 티커를 그대로 쓰면 토스증권이 해당 종목으로 연결한다
    (클래스 주식은 Yahoo 의 'BRK-B' 를 토스 표기 'BRK.B' 로 바꿈).
    """
    t = (ticker or "").strip().upper()
    m = _KR_TICKER.match(t)
    if m:
        return f"{TOSS_BASE}/A{m.group(1)}/order"
    if _US_TICKER.match(t):
        return f"{TOSS_BASE}/{t.replace('-', '.')}/order"
    return None
