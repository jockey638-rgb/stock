"""시세 데이터 가져오기.

분석 로직은 일봉 OHLCV DataFrame(Open/High/Low/Close/Volume, DatetimeIndex)만 받는다.
데이터 소스를 바꾸려면 `DataSource` 프로토콜(history 메서드)을 구현한 클래스를 하나 더
만들면 된다. 토스증권 오픈API 같은 증권사 API도 같은 방식으로 붙일 수 있다.
"""

from __future__ import annotations

import io
import re
from typing import IO, Protocol

import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

_KR_CODE = re.compile(r"^\d{6}$")

# CSV 열 이름 매핑 (HTS 내보내기 파일의 한글 열 이름 포함)
_COLUMN_ALIASES = {
    "date": "Date", "datetime": "Date", "일자": "Date", "날짜": "Date", "time": "Date",
    "open": "Open", "시가": "Open",
    "high": "High", "고가": "High",
    "low": "Low", "저가": "Low",
    "close": "Close", "종가": "Close", "현재가": "Close",
    "adj close": "AdjClose", "adj_close": "AdjClose", "수정종가": "AdjClose",
    "volume": "Volume", "거래량": "Volume",
}


class DataError(Exception):
    """데이터를 가져오지 못했을 때."""


class DataSource(Protocol):
    name: str

    def history(self, symbol: str, period: str = "3y") -> pd.DataFrame:
        """일봉 OHLCV 를 돌려준다. 종목이 없으면 빈 DataFrame."""
        ...


def symbol_candidates(symbol: str) -> list[str]:
    """사용자 입력을 Yahoo 티커 후보로 바꾼다.

    6자리 숫자(국내 종목코드)는 코스피(.KS) → 코스닥(.KQ) 순서로 시도한다.
    .KS/.KQ 가 붙어 있어도 시장을 옮긴 종목일 수 있어 반대쪽도 이어서 시도한다.
    """
    s = symbol.strip().upper()
    if not s:
        return []
    if _KR_CODE.match(s):
        return [f"{s}.KS", f"{s}.KQ"]
    base, _, suffix = s.rpartition(".")
    if suffix in ("KS", "KQ") and base:
        other = "KQ" if suffix == "KS" else "KS"
        return [s, f"{base}.{other}"]
    return [s]


def default_benchmark(ticker: str) -> str:
    """종목에 맞는 비교 지수: 코스피 종목 → KOSPI, 코스닥 → KOSDAQ, 그 외 → S&P500."""
    t = ticker.upper()
    if t.endswith(".KS"):
        return "^KS11"
    if t.endswith(".KQ"):
        return "^KQ11"
    return "^GSPC"


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """열 이름·인덱스·타입을 정리한다. 필수 열이 없으면 DataError."""
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV)
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):  # yf.download 의 (필드, 티커) 형태
        out.columns = out.columns.get_level_values(0)
    missing = [c for c in OHLCV if c not in out.columns]
    if "Volume" in missing:
        out["Volume"] = 0.0
        missing.remove("Volume")
    if missing:
        raise DataError(f"필수 열이 없습니다: {', '.join(missing)}")
    out = out[OHLCV].apply(pd.to_numeric, errors="coerce").astype(float)
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    # 시가/고가/저가가 비어 있으면 종가로 채움 (일부 지수·CSV)
    for c in ("Open", "High", "Low"):
        out[c] = out[c].fillna(out["Close"])
    return out


class YahooSource:
    """Yahoo Finance (yfinance). 키가 필요 없고 국내·미국 종목, ETF, 지수를 지원한다.

    비공식 경로라 Yahoo 쪽 변경이나 요청 제한(Rate limit)으로 실패할 수 있다.
    가격은 분할·배당을 반영한 수정주가(auto_adjust=True)다.
    """

    name = "Yahoo Finance"

    def history(self, symbol: str, period: str = "3y") -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as e:  # pragma: no cover
            raise DataError("yfinance 가 설치되어 있지 않습니다: pip install yfinance") from e
        try:
            raw = yf.Ticker(symbol).history(
                period=period, interval="1d", auto_adjust=True, actions=False
            )
        except Exception as e:  # 네트워크 오류, 요청 제한 등
            raise DataError(f"{symbol}: Yahoo Finance 요청 실패 ({type(e).__name__}: {e})") from e
        return clean_ohlcv(raw)


def fetch(symbol: str, source: DataSource, period: str = "3y") -> tuple[str, pd.DataFrame]:
    """입력한 종목을 찾아 (실제 티커, 일봉) 을 돌려준다."""
    candidates = symbol_candidates(symbol)
    if not candidates:
        raise DataError("종목을 입력해 주세요.")
    errors: list[str] = []
    for cand in candidates:
        try:
            df = source.history(cand, period=period)
        except DataError as e:
            errors.append(str(e))
            continue
        if len(df):
            return cand, df
    detail = f" ({'; '.join(errors)})" if errors else ""
    raise DataError(f"'{symbol}' 의 시세를 찾지 못했습니다{detail}")


def load_csv(file: str | IO) -> pd.DataFrame:
    """CSV 파일을 일봉 OHLCV 로 읽는다.

    열 이름은 영어(Date, Open, High, Low, Close, Volume)나 한글(일자, 시가, 고가, 저가,
    종가, 거래량) 모두 된다. 천 단위 쉼표도 처리한다.
    """
    if isinstance(file, (bytes, bytearray)):
        file = io.BytesIO(file)
    try:
        df = pd.read_csv(file, thousands=",", encoding_errors="replace")
    except Exception as e:
        raise DataError(f"CSV 를 읽지 못했습니다: {e}") from e
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            rename[col] = _COLUMN_ALIASES[key]
    df = df.rename(columns=rename)
    if "Date" not in df.columns:
        raise DataError("날짜 열(Date 또는 일자)을 찾지 못했습니다.")
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date")
    # 수정종가가 있으면 종가 대신 쓰고 시가/고가/저가도 같은 비율로 조정
    if "AdjClose" in df.columns and "Close" in df.columns:
        ratio = pd.to_numeric(df["AdjClose"], errors="coerce") / pd.to_numeric(df["Close"], errors="coerce")
        for c in ("Open", "High", "Low"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce") * ratio
        df["Close"] = df["AdjClose"]
    return clean_ohlcv(df)
