"""저점 신호 · 상승 전환 단계 판단.

입력: 일봉 OHLCV DataFrame (+ 선택: 비교 지수 종가, VIX 종가)
출력: `Analysis` - 체크리스트, 단계별 점수, 종합 판단, 무효화 기준

기준값은 흔히 쓰는 경험칙(Heuristic)이다. 투자 조언이 아니다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicators as ind

# 그룹 순서와 표시 이름
GROUPS = {
    "bottom": "저점 신호 · 매도세 소진",
    "stage1": "상승 전환 1단계 · 초기",
    "stage2": "상승 전환 2단계 · 확인",
    "stage3": "상승 추세 3단계 · 확정",
}

MIN_BARS = 60  # 이보다 짧으면 분석하지 않음
SWING_N = 5  # 스윙 고점/저점: 앞뒤 5봉 기준
LOOKBACK = 150  # 스윙 포인트 탐색 구간 (봉)


@dataclass
class Check:
    key: str
    group: str
    label: str
    passed: bool | None  # None = 데이터 부족으로 판단 불가 (점수에서 제외)
    detail: str
    weight: float = 1.0


@dataclass(frozen=True)
class MAStatus:
    """종가와 이동평균선의 관계 (그날까지의 데이터로)."""
    n: int  # 20, 60 ...
    value: float  # 이평선 값
    gap: float  # 종가 / 이평선 - 1
    state: str  # 탈환 · 위 · 이탈 · 아래
    days: int  # 탈환·이탈 후 몇 거래일째 (그날 = 1)
    cross_date: pd.Timestamp | None  # 마지막으로 위↔아래가 바뀐 날
    rising: bool | None  # 이평선이 5거래일 전보다 높은가

    @property
    def short(self) -> str:
        """요약 표용 (예: '20일선 탈환(3일)')."""
        tail = f"({self.days}일)" if self.state in ("탈환", "이탈") else ""
        return f"{self.n}일선 {self.state}{tail}"

    @property
    def text(self) -> str:
        """상세 화면용."""
        where = f"종가가 {abs(self.gap) * 100:.1f}% {'위' if self.gap >= 0 else '아래'}"
        cross = ""
        if self.cross_date is not None:
            verb = "올라섬" if self.gap >= 0 else "내려감"
            cross = f" · {self.cross_date:%m-%d} {verb}"
            if self.state in ("탈환", "이탈"):
                cross += f" ({self.state} {self.days}일째)"
        slope = "" if self.rising is None else f" · {self.n}일선 {'상승' if self.rising else '하락'} 중"
        return f"{_price(self.value)} · {where}{cross}{slope}"


MA_RECENT = 10  # 이 거래일 안에 위↔아래가 바뀌었으면 '탈환'·'이탈'


def ma_status(f: pd.DataFrame, n: int, recent: int = MA_RECENT) -> MAStatus | None:
    """종가와 n일 이동평균선: 위·아래, 최근 탈환·이탈 여부."""
    col = f"sma{n}"
    ma = f[col] if col in f else ind.sma(f["Close"], n)
    close = f["Close"]
    valid = ma.notna()
    if not valid.any() or not _valid(_last(ma)):
        return None
    above = (close > ma)[valid].to_numpy()
    idx = close[valid].index
    now = bool(above[-1])
    k = len(above) - 1
    while k > 0 and above[k - 1] == now:
        k -= 1
    cross = idx[k] if k > 0 else None  # k: 지금 상태가 시작된 날
    days = len(above) - k
    recent_cross = cross is not None and days <= recent
    state = ("탈환" if recent_cross else "위") if now else ("이탈" if recent_cross else "아래")
    m_now, m_ago = _last(ma), _ago(ma, 5)
    rising = (m_now > m_ago) if _valid(m_now, m_ago) else None
    return MAStatus(n=n, value=float(m_now), gap=float(_last(close) / m_now - 1), state=state,
                    days=int(days), cross_date=cross, rising=rising)


@dataclass
class GroupScore:
    passed: int
    total: int
    score: float  # 가중치 반영 비율 0~1 (판단 가능한 항목이 없으면 NaN)


@dataclass
class Analysis:
    ticker: str
    last_date: pd.Timestamp
    last_close: float
    checks: list[Check]
    scores: dict[str, GroupScore]
    verdict_code: str  # downtrend | mixed | bottoming | stage1 | stage2 | stage3
    verdict: str
    notes: list[str]
    weinstein: tuple[int | None, str]
    context: dict[str, str]
    invalidation: tuple[float, pd.Timestamp] | None
    frame: pd.DataFrame = field(repr=False)  # 지표가 붙은 일봉 (차트용)
    swings: dict[str, list[tuple[pd.Timestamp, float]]] = field(default_factory=dict, repr=False)
    name: str = ""  # 표시용 종목명 (선택)
    # timing.analyze_full() 이 채움: 2일 확인 전 오늘 지표만의 판단, 저점 구간 추적 상태
    raw_verdict_code: str = ""
    raw_verdict: str = ""
    watch: object | None = field(default=None, repr=False)
    overlap: object | None = field(default=None, repr=False)  # timing.Overlap (신호 겹침)
    ma: dict = field(default_factory=dict, repr=False)  # {20: MAStatus, 60: MAStatus}

    def group_checks(self, group: str) -> list[Check]:
        return [c for c in self.checks if c.group == group]

    @property
    def title(self) -> str:
        return f"{self.name} ({self.ticker})" if self.name and self.name != self.ticker else self.ticker


# ───────────────────────── 보조 함수 ─────────────────────────

def _f(x: float, digits: int = 1) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{digits}f}"


def _pct(x: float, digits: int = 1) -> str:
    return "-" if x is None or math.isnan(x) else f"{x * 100:+.{digits}f}%"


def _price(x: float) -> str:
    if x is None or math.isnan(x):
        return "-"
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.2f}"


def _date(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def _last(s: pd.Series) -> float:
    return float(s.iloc[-1]) if len(s) else float("nan")


def _ago(s: pd.Series, n: int) -> float:
    return float(s.iloc[-1 - n]) if len(s) > n else float("nan")


def _valid(*xs: float) -> bool:
    return all(x is not None and not math.isnan(x) for x in xs)


def _pivots(s: pd.Series, kind: str, left: int = SWING_N, right: int = SWING_N,
            lookback: int = LOOKBACK) -> list[tuple[int, float]]:
    """최근 lookback 봉 안의 확정된 스윙 포인트 [(위치, 값)] (오래된 순)."""
    mask = ind.swing_points(s, left=left, right=right, kind=kind)
    pos = np.flatnonzero(mask.to_numpy())
    start = len(s) - lookback
    return [(int(p), float(s.iloc[p])) for p in pos if p >= start]


def _score(checks: list[Check]) -> GroupScore:
    evaluable = [c for c in checks if c.passed is not None]
    total_w = sum(c.weight for c in evaluable)
    passed_w = sum(c.weight for c in evaluable if c.passed)
    return GroupScore(
        passed=sum(1 for c in evaluable if c.passed),
        total=len(evaluable),
        score=(passed_w / total_w) if total_w else float("nan"),
    )


# ───────────────────────── 지표 계산 ─────────────────────────

def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    """일봉에 분석용 지표 열을 붙인다."""
    f = df.copy()
    c, h, l, v = f["Close"], f["High"], f["Low"], f["Volume"]
    for n in (20, 50, 60, 120, 200):
        f[f"sma{n}"] = ind.sma(c, n)
    f["rsi"] = ind.rsi(c, 14)
    f = f.join(ind.macd(c))
    bb = ind.bollinger(c)
    f["bb_upper"], f["bb_lower"] = bb["upper"], bb["lower"]
    f = f.join(ind.adx(h, l, c))
    f["obv"] = ind.obv(c, v)
    f["obv_sma50"] = ind.sma(f["obv"], 50)
    # 당일을 뺀 직전 50일 평균 거래량 (거래량 급증 비교용)
    f["vol_avg50"] = ind.sma(v, 50).shift(1)
    f["vol_ratio"] = v / f["vol_avg50"]
    f["high252"] = h.rolling(252, min_periods=20).max()
    f["low252"] = l.rolling(252, min_periods=20).min()
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    # 평균 진폭(ATR)을 그날 가격 대비 % 로: 급락 뒤에도 예전 높은 가격대의 진폭이 남지 않게
    f["atr_pct"] = (tr / prev).rolling(14).mean()
    return f


def weinstein_stage(weekly: pd.DataFrame) -> tuple[int | None, str, str]:
    """와인스타인 단계 분석 (30주 이동평균 기준). (단계, 이름, 설명)."""
    close = weekly["Close"]
    ma30 = ind.sma(close, 30)
    if ma30.notna().sum() < 5:
        return None, "판단 불가", "주봉 데이터 부족 (34주 이상 필요)"
    slope = ind.pct_change_over(ma30, 4)
    prior = ind.pct_change_over(ma30.iloc[:-4], 22) if ma30.notna().sum() >= 27 else slope
    if math.isnan(prior):
        prior = slope
    above = _last(close) > _last(ma30)
    rising, falling = slope > 0.005, slope < -0.005
    desc = f"30주선 4주 변화 {_pct(slope)} · 주가 {'위' if above else '아래'}"
    if rising and above:
        return 2, "2단계 · 상승 국면", desc
    if falling and not above:
        return 4, "4단계 · 하락 국면", desc
    if above:  # 30주선이 평평하거나 아직 하락 중인데 주가는 위
        if prior <= 0:
            return 1, "1단계 · 바닥 다지기 (2단계 진입 시도)", desc
        return 3, "3단계 · 천장권 (상승 둔화)", desc
    # 주가가 30주선 아래인데 30주선은 평평하거나 상승 중
    if rising or prior > 0:
        return 3, "3단계 · 천장권 가능성 (또는 2단계 내 조정)", desc
    return 1, "1단계 · 바닥 다지기", desc


# ───────────────────────── 체크 항목 ─────────────────────────

def _bottom_checks(f: pd.DataFrame, weekly: pd.DataFrame, vix: pd.Series | None) -> list[Check]:
    g = "bottom"
    out: list[Check] = []
    close = f["Close"]
    rsi = f["rsi"]

    # 1. 일봉 RSI 과매도
    r_min, r_now = float(rsi.iloc[-10:].min()), _last(rsi)
    out.append(Check("rsi_daily", g, "일봉 RSI 과매도 (≤30, 최근 10일)",
                     r_min <= 30 if _valid(r_min) else None,
                     f"최근 10일 최저 {_f(r_min)} · 현재 {_f(r_now)}"))

    # 2. 주봉 RSI 과매도
    w_rsi = ind.rsi(weekly["Close"], 14)
    w_min = float(w_rsi.iloc[-4:].min()) if w_rsi.notna().any() else float("nan")
    out.append(Check("rsi_weekly", g, "주봉 RSI 과매도 (≤30, 최근 4주)",
                     w_min <= 30 if _valid(w_min) else None,
                     f"최근 4주 최저 {_f(w_min)} · 현재 {_f(_last(w_rsi))}", weight=1.5))

    # 3. 강세 다이버전스: 가격은 더 낮은 저점, RSI 또는 MACD 는 더 높은 저점
    lows = _pivots(f["Low"], "low", left=SWING_N, right=3, lookback=120)
    if len(lows) < 2:
        out.append(Check("divergence", g, "강세 다이버전스 (RSI/MACD)", False,
                         "최근 120일 스윙 저점이 2개 미만", weight=1.5))
    else:
        (p1, v1), (p2, v2) = lows[-2], lows[-1]
        recent = p2 >= len(f) - 40
        lower_low = v2 < v1
        rsi_div = f["rsi"].iloc[p2] > f["rsi"].iloc[p1]
        macd_div = f["macd"].iloc[p2] > f["macd"].iloc[p1]
        which = [n for n, ok in (("RSI", rsi_div), ("MACD", macd_div)) if ok]
        passed = bool(recent and lower_low and which)
        d1, d2 = _date(f.index[p1]), _date(f.index[p2])
        if not lower_low:
            detail = f"최근 저점({d2})이 이전 저점({d1})보다 높음 · 다이버전스 조건 아님"
        elif not recent:
            detail = f"마지막 스윙 저점({d2})이 40일보다 오래됨"
        elif which:
            detail = f"저점 {_price(v1)}({d1}) → {_price(v2)}({d2}) 낮아졌지만 {'·'.join(which)} 저점은 높아짐"
        else:
            detail = f"저점 {_price(v1)} → {_price(v2)} · RSI·MACD 도 함께 낮아짐"
        out.append(Check("divergence", g, "강세 다이버전스 (RSI/MACD)", passed, detail, weight=1.5))

    # 4. 200일선 이격도: -20% 이하이거나 자기 역사 대비 -2σ 이하
    disp = close / f["sma200"] - 1.0
    d_now = _last(disp)
    if _valid(d_now):
        hist = disp.dropna()
        z = (d_now - hist.mean()) / hist.std() if len(hist) > 30 and hist.std() > 0 else float("nan")
        passed = d_now <= -0.20 or (_valid(z) and z <= -2.0)
        out.append(Check("disparity", g, "200일선 대비 과도한 하락 (≤-20% 또는 -2σ)", passed,
                         f"이격도 {_pct(d_now)} · 과거 대비 {_f(z, 2)}σ"))
    else:
        out.append(Check("disparity", g, "200일선 대비 과도한 하락 (≤-20% 또는 -2σ)", None,
                         "200일 이상 데이터 필요"))

    # 5. 투매(Capitulation): 거래량 2배+ 급증, 종가가 당일 범위 위쪽, 60일 최저가 부근
    low60 = f["Low"].rolling(60, min_periods=20).min()
    rng = (f["High"] - f["Low"]).replace(0, np.nan)
    close_pos = (f["Close"] - f["Low"]) / rng
    cand = (f["vol_ratio"] >= 2.0) & (close_pos >= 0.5) & (f["Low"] <= low60 * 1.02)
    hits = cand.iloc[-20:]
    if f["vol_ratio"].iloc[-20:].notna().any():
        if hits.any():
            day = hits[hits].index[-1]
            out.append(Check("capitulation", g, "투매 후 반등 캔들 (거래량 2배+, 최근 20일)", True,
                             f"{_date(day)} 거래량 평균의 {_f(float(f.loc[day, 'vol_ratio']))}배, "
                             f"아래꼬리/반등 마감", weight=1.5))
        else:
            out.append(Check("capitulation", g, "투매 후 반등 캔들 (거래량 2배+, 최근 20일)", False,
                             f"최근 20일 최대 거래량 비율 {_f(float(f['vol_ratio'].iloc[-20:].max()))}배",
                             weight=1.5))
    else:
        out.append(Check("capitulation", g, "투매 후 반등 캔들 (거래량 2배+, 최근 20일)", None,
                         "거래량 데이터 없음", weight=1.5))

    # 6. 볼린저 밴드 하단 이탈 후 복귀
    below = (close < f["bb_lower"]).iloc[-10:]
    back = _last(close) > _last(f["bb_lower"])
    if _valid(_last(f["bb_lower"])):
        detail = (f"최근 10일 중 {int(below.sum())}일 하단 이탈 · 현재 {'밴드 안' if back else '하단 아래'}")
        out.append(Check("bb_reentry", g, "볼린저 하단 이탈 후 복귀 (최근 10일)",
                         bool(below.any() and back), detail))
    else:
        out.append(Check("bb_reentry", g, "볼린저 하단 이탈 후 복귀 (최근 10일)", None, "데이터 부족"))

    # 7. 충분한 하락 (52주 고점 대비 -20% 이하)
    dd = _last(close) / _last(f["high252"]) - 1.0
    out.append(Check("drawdown", g, "52주 고점 대비 -20% 이상 하락", dd <= -0.20 if _valid(dd) else None,
                     f"52주 고점 대비 {_pct(dd)}"))

    # 8. 시장 공포 (VIX ≥ 30)
    if vix is not None and len(vix.dropna()):
        v_now, v_max = _last(vix.dropna()), float(vix.dropna().iloc[-10:].max())
        out.append(Check("vix", g, "시장 공포 · VIX 30 이상 (최근 10일)", v_max >= 30,
                         f"현재 {_f(v_now)} · 최근 10일 최고 {_f(v_max)}"))
    else:
        out.append(Check("vix", g, "시장 공포 · VIX 30 이상 (최근 10일)", None, "VIX 데이터 없음"))
    return out


def _stage1_checks(f: pd.DataFrame) -> list[Check]:
    g = "stage1"
    out: list[Check] = []
    close = _last(f["Close"])

    # 1. 하락 추세선 돌파: 최근 두 스윙 고점이 낮아지는 중이면 그 연장선 위로 올라섰는지
    highs = _pivots(f["High"], "high")
    if len(highs) < 2:
        out.append(Check("trendline", g, "하락 추세선 돌파", None, "최근 스윙 고점이 2개 미만"))
    else:
        (i1, h1), (i2, h2) = highs[-2], highs[-1]
        if h2 < h1:
            slope = (h2 - h1) / (i2 - i1)
            line = h2 + slope * (len(f) - 1 - i2)
            out.append(Check("trendline", g, "하락 추세선 돌파", close > line,
                             f"고점 {_price(h1)}→{_price(h2)} 연장선 현재 {_price(line)} · 종가 {_price(close)}"))
        else:
            out.append(Check("trendline", g, "하락 추세선 돌파", True,
                             f"최근 고점이 높아지는 중 ({_price(h1)}→{_price(h2)}) · 하락 추세선 없음"))

    # 2. MACD 가 시그널선 위
    m, s = f["macd"], f["signal"]
    if _valid(_last(m), _last(s)):
        above = (m > s)
        cross = above & ~above.shift(1, fill_value=False)
        recent = cross.iloc[-10:]
        detail = f"MACD {_f(_last(m), 2)} · 시그널 {_f(_last(s), 2)}"
        if recent.any():
            n = len(f) - 1 - int(np.flatnonzero(cross.to_numpy())[-1])
            detail += f" · {n}일 전 상향 교차"
        out.append(Check("macd_cross", g, "MACD 가 시그널선 위 (골든크로스)", bool(above.iloc[-1]), detail))
    else:
        out.append(Check("macd_cross", g, "MACD 가 시그널선 위 (골든크로스)", None, "데이터 부족"))

    # 3. RSI 50 회복
    r = _last(f["rsi"])
    out.append(Check("rsi50", g, "RSI 50 이상", r >= 50 if _valid(r) else None, f"RSI {_f(r)}"))

    # 4. 20일선 회복
    s20 = _last(f["sma20"])
    out.append(Check("above20", g, "20일 이동평균선 위", close > s20 if _valid(s20) else None,
                     f"종가 {_price(close)} · 20일선 {_price(s20)}"))
    return out


def _stage2_checks(f: pd.DataFrame) -> list[Check]:
    g = "stage2"
    out: list[Check] = []
    close = _last(f["Close"])

    # 1. 저점 높아짐 (Higher Low) + 그 저점을 지키는 중
    lows = _pivots(f["Low"], "low")
    if len(lows) < 2:
        out.append(Check("higher_low", g, "저점 높아짐 (Higher Low) 유지", None,
                         "최근 스윙 저점이 2개 미만", weight=1.5))
    else:
        (p1, l1), (p2, l2) = lows[-2], lows[-1]
        ok = l2 > l1 and close > l2
        out.append(Check("higher_low", g, "저점 높아짐 (Higher Low) 유지", ok,
                         f"저점 {_price(l1)}({_date(f.index[p1])}) → {_price(l2)}({_date(f.index[p2])})"
                         f" · 종가 {_price(close)}", weight=1.5))

    # 2. 직전 스윙 고점 돌파  3. 돌파 시 거래량
    highs = _pivots(f["High"], "high")
    if not highs:
        out.append(Check("breakout", g, "직전 스윙 고점 돌파", None, "최근 스윙 고점 없음", weight=1.5))
        out.append(Check("breakout_vol", g, "돌파 시 거래량 1.5배 이상", None, "최근 스윙 고점 없음"))
    else:
        hp, hv = highs[-1]
        broke = close > hv
        out.append(Check("breakout", g, "직전 스윙 고점 돌파", broke,
                         f"직전 고점 {_price(hv)}({_date(f.index[hp])}) · 종가 {_price(close)}", weight=1.5))
        after = f.iloc[hp + 1:]
        first = after.index[after["Close"] > hv]
        if broke and len(first):
            loc = f.index.get_loc(first[0])
            ratio = float(f["vol_ratio"].iloc[loc:loc + 3].max())
            out.append(Check("breakout_vol", g, "돌파 시 거래량 1.5배 이상", ratio >= 1.5,
                             f"{_date(first[0])} 돌파 · 거래량 평균의 {_f(ratio)}배"))
        else:
            out.append(Check("breakout_vol", g, "돌파 시 거래량 1.5배 이상", False, "아직 돌파 전"))

    # 4. 50일선 상승 전환 + 주가가 위
    s50, s50_ago = _last(f["sma50"]), _ago(f["sma50"], 10)
    if _valid(s50, s50_ago):
        out.append(Check("ma50_up", g, "50일선 위 + 50일선 상승", close > s50 and s50 > s50_ago,
                         f"50일선 {_price(s50)} (10일 전 대비 {_pct(s50 / s50_ago - 1)})"))
    else:
        out.append(Check("ma50_up", g, "50일선 위 + 50일선 상승", None, "60일 이상 데이터 필요"))

    # 5. 상승일 거래량 > 하락일 거래량 (최근 20일)
    tail = f.iloc[-21:]
    chg = tail["Close"].diff().iloc[1:]
    vol = tail["Volume"].iloc[1:]
    up_v, dn_v = float(vol[chg > 0].sum()), float(vol[chg < 0].sum())
    if up_v + dn_v > 0:
        ratio = up_v / dn_v if dn_v else float("inf")
        out.append(Check("updown_vol", g, "상승일 거래량 > 하락일 거래량 (20일)", up_v > dn_v,
                         f"상승일/하락일 거래량 비율 {_f(ratio, 2) if math.isfinite(ratio) else '∞'}"))
    else:
        out.append(Check("updown_vol", g, "상승일 거래량 > 하락일 거래량 (20일)", None, "거래량 데이터 없음"))

    # 6. OBV 상승
    o, o_ma, o_ago = _last(f["obv"]), _last(f["obv_sma50"]), _ago(f["obv"], 20)
    if _valid(o, o_ma, o_ago) and f["Volume"].iloc[-60:].sum() > 0:
        out.append(Check("obv", g, "OBV 상승 (50일 평균 위, 20일 전보다 높음)", o > o_ma and o > o_ago,
                         f"OBV 50일 평균 {'위' if o > o_ma else '아래'} · 20일 전보다 {'높음' if o > o_ago else '낮음'}"))
    else:
        out.append(Check("obv", g, "OBV 상승 (50일 평균 위, 20일 전보다 높음)", None, "거래량 데이터 부족"))
    return out


def _stage3_checks(f: pd.DataFrame, weekly: pd.DataFrame, bench: pd.Series | None,
                   wstage: tuple[int | None, str, str]) -> list[Check]:
    g = "stage3"
    out: list[Check] = []
    close = _last(f["Close"])

    # 1. 200일선 위 + 200일선 상승
    s200, s200_ago = _last(f["sma200"]), _ago(f["sma200"], 20)
    if _valid(s200, s200_ago):
        out.append(Check("ma200_up", g, "200일선 위 + 200일선 상승", close > s200 and s200 > s200_ago,
                         f"200일선 {_price(s200)} (20일 전 대비 {_pct(s200 / s200_ago - 1, 2)}) · "
                         f"종가 {_pct(close / s200 - 1)}", weight=1.5))
    else:
        out.append(Check("ma200_up", g, "200일선 위 + 200일선 상승", None, "220일 이상 데이터 필요", weight=1.5))

    # 2. 골든크로스 (50일선 > 200일선)
    s50 = f["sma50"]
    if _valid(_last(s50), s200):
        above = (s50 > f["sma200"]) & f["sma200"].notna()
        flips = above.ne(above.shift(1)) & f["sma200"].notna() & f["sma200"].shift(1).notna()
        detail = f"50일선 {_price(_last(s50))} · 200일선 {_price(s200)}"
        if flips.any():
            last_flip = flips[flips].index[-1]
            kind = "골든크로스" if above.loc[last_flip] else "데드크로스"
            detail += f" · 마지막 {kind} {_date(last_flip)}"
        out.append(Check("golden_cross", g, "골든크로스 상태 (50일선 > 200일선)", bool(above.iloc[-1]), detail))
    else:
        out.append(Check("golden_cross", g, "골든크로스 상태 (50일선 > 200일선)", None, "200일 이상 데이터 필요"))

    # 3. 정배열 20 > 60 > 120
    a, b, c = _last(f["sma20"]), _last(f["sma60"]), _last(f["sma120"])
    out.append(Check("alignment", g, "이동평균 정배열 (20 > 60 > 120일)",
                     (a > b > c) if _valid(a, b, c) else None,
                     f"20일 {_price(a)} · 60일 {_price(b)} · 120일 {_price(c)}"))

    # 4. MACD 0선 위
    m = _last(f["macd"])
    out.append(Check("macd_zero", g, "MACD 0선 위", m > 0 if _valid(m) else None, f"MACD {_f(m, 2)}"))

    # 5. ADX 25 이상 + +DI > -DI
    adx, pdi, mdi = _last(f["adx"]), _last(f["plus_di"]), _last(f["minus_di"])
    out.append(Check("adx", g, "추세 강도 ADX ≥ 25 (+DI > -DI)",
                     (adx >= 25 and pdi > mdi) if _valid(adx, pdi, mdi) else None,
                     f"ADX {_f(adx)} · +DI {_f(pdi)} · -DI {_f(mdi)}"))

    # 6. 시장 대비 상대강도
    if bench is not None and len(bench.dropna()) > 70:
        b_aligned = bench.reindex(f.index).ffill()
        rs = (f["Close"] / b_aligned).dropna()
        rs_ma = ind.sma(rs, 50)
        rs_chg = ind.pct_change_over(rs, 63)
        if _valid(_last(rs_ma), rs_chg):
            at_high = _last(rs) >= float(rs.iloc[-252:].max()) * 0.99
            out.append(Check("rel_strength", g, "시장 대비 상대강도 우위 (3개월)",
                             _last(rs) > _last(rs_ma) and rs_chg > 0,
                             f"3개월 상대성과 {_pct(rs_chg)} · RS선 50일 평균 "
                             f"{'위' if _last(rs) > _last(rs_ma) else '아래'}"
                             + (" · RS선 52주 신고가 부근" if at_high else "")))
        else:
            out.append(Check("rel_strength", g, "시장 대비 상대강도 우위 (3개월)", None, "데이터 부족"))
    else:
        out.append(Check("rel_strength", g, "시장 대비 상대강도 우위 (3개월)", None, "비교 지수 데이터 없음"))

    # 7. 와인스타인 2단계 (주봉 30주선 상승 + 주가 위)
    stage, name, desc = wstage
    out.append(Check("weinstein", g, "와인스타인 2단계 (주봉 30주선 상승 + 주가 위)",
                     (stage == 2) if stage is not None else None, f"{name} · {desc}", weight=1.5))
    return out


# ───────────────────────── 과거 날짜의 저점 점수 ─────────────────────────

def weekly_upto(df: pd.DataFrame, wk_full: pd.DataFrame, p: int) -> pd.DataFrame:
    """ind.to_weekly(df.iloc[:p+1]) 와 같은 결과를 빠르게 (완성된 주는 재사용, 진행 중인 주만 다시 집계)."""
    d = df.index[p]
    label = d.to_period("W-FRI").end_time.normalize()
    prior = wk_full[wk_full.index < label]
    part = df.iloc[: p + 1]
    part = part[part.index > label - pd.Timedelta(days=7)]
    if part.empty or part["Close"].dropna().empty:
        return prior
    row = pd.DataFrame({"Open": [part["Open"].iloc[0]], "High": [part["High"].max()],
                        "Low": [part["Low"].min()], "Close": [part["Close"].dropna().iloc[-1]],
                        "Volume": [part["Volume"].sum()]}, index=pd.DatetimeIndex([label]))
    return pd.concat([prior, row])


def bottom_history(f: pd.DataFrame, df: pd.DataFrame, ticker: str = "",
                   vix: pd.Series | None = None, days: int = 45) -> pd.DataFrame:
    """최근 days 거래일 각 날짜에 그날까지의 데이터로 계산한 저점 신호 점수.

    지표 표(f)는 한 번만 계산하고 날짜마다 앞부분만 잘라 판단하므로 analyze() 를 날마다
    다시 돌린 것과 같은 값이 나온다 (스윙 저점·주봉 RSI 도 그날까지로 다시 계산).
    열: close, bottom(0~1), bottom_n, bottom_total, atr_pct
    """
    wk_full = ind.to_weekly(df)
    v_all = align_vix(vix, ticker)
    rows = []
    for p in range(max(MIN_BARS - 1, len(f) - days), len(f)):
        d = f.index[p]
        v = v_all[v_all.index <= d] if v_all is not None else None
        checks = _bottom_checks(f.iloc[: p + 1], weekly_upto(df, wk_full, p), v)
        s = _score(checks)
        on = {c.key: bool(c.passed) for c in checks}
        rows.append({"date": d, "close": float(f["Close"].iloc[p]),
                     "bottom": 0.0 if math.isnan(s.score) else float(s.score),
                     "bottom_n": s.passed, "bottom_total": s.total,
                     "atr_pct": float(f["atr_pct"].iloc[p]),
                     "div": on.get("divergence", False), "vix_on": on.get("vix", False)})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame(
        columns=["close", "bottom", "bottom_n", "bottom_total", "atr_pct", "div", "vix_on"])


def double_bottom_recent(f: pd.DataFrame, days: int = 10) -> tuple[bool, str]:
    """최근 days 거래일 안에 쌍바닥(W)이 완성됐는지 (그날까지의 데이터로).

    두 번째 스윙 저점(앞뒤 4봉 중 최저, 4봉 뒤 확정)이 확정된 날 판정: 두 저점 간격 10~60거래일,
    두 번째 저점이 첫 저점의 -3%~+10%, 그 사이 종가 반등 5% 이상, 첫 저점이 120일 고점 대비
    -15% 이상 하락한 상태. (백테스트에서 쓴 정의와 같음)
    """
    low, close = f["Low"], f["Close"]
    n = len(f)
    left, right = 5, 3
    lag = (left + right) // 2  # swing_points 는 가운데 창(앞뒤 4봉)이라 4봉 뒤에 확정
    pos = np.flatnonzero(ind.swing_points(low, left=left, right=right, kind="low").to_numpy())
    max120 = close.rolling(120, min_periods=60).max().to_numpy()
    lv, cv = low.to_numpy(), close.to_numpy()
    for k in range(len(pos) - 1, 0, -1):
        p1, p2 = int(pos[k - 1]), int(pos[k])
        if p2 + lag > n - 1:
            continue  # 아직 확정 안 됨
        if p2 + lag < n - days:
            break
        l1, l2 = lv[p1], lv[p2]
        bounce = cv[p1:p2 + 1].max()
        declined = not np.isnan(max120[p1]) and cv[p1] <= 0.85 * max120[p1]
        if 10 <= p2 - p1 <= 60 and 0.97 * l1 <= l2 <= 1.10 * l1 and bounce >= 1.05 * l1 and declined:
            return True, (f"저점 {_price(l1)}({_date(f.index[p1])}) → {_price(l2)}({_date(f.index[p2])}), "
                          f"사이 반등 {_pct(bounce / l1 - 1)}")
    return False, ""


# ───────────────────────── 종합 ─────────────────────────

def _verdict(scores: dict[str, GroupScore], f: pd.DataFrame) -> tuple[str, str, list[str]]:
    def sc(k: str) -> float:
        v = scores[k].score
        return 0.0 if math.isnan(v) else v

    b, s1, s2, s3 = sc("bottom"), sc("stage1"), sc("stage2"), sc("stage3")
    notes: list[str] = []
    close, s200, s200_ago = _last(f["Close"]), _last(f["sma200"]), _ago(f["sma200"], 20)
    s50 = _last(f["sma50"])
    if _valid(s200, s200_ago):
        downtrend = close < s200 and s200 < s200_ago
    else:
        downtrend = _valid(s50) and close < s50

    if s3 >= 0.7:
        code, text = "stage3", "상승 추세 확정 (3단계)"
        if s1 < 0.5:
            notes.append("단기 지표는 약함 · 장기 상승 추세 속 조정 구간일 수 있음")
    elif s2 >= 0.6 and s1 >= 0.5:
        code, text = "stage2", "상승 전환 확인 (2단계)"
    elif s1 >= 0.6:
        code, text = "stage1", "상승 전환 초기 (1단계)"
        if b >= 0.4:
            notes.append("저점 신호도 함께 나타남 · 바닥권 반등 초기일 수 있음")
        if downtrend:
            notes.append("200일선은 아직 하락 중 · 약세장 반등(Bear Market Rally)일 가능성 주의")
    elif b >= 0.5:
        code, text = "bottoming", "저점 구간 후보 (매도세 소진 신호)"
        notes.append("추세 전환은 아직 확인되지 않음 · 분할 접근, 무효화 기준 확인")
    elif downtrend:
        code, text = "downtrend", "하락 추세 (뚜렷한 반전 신호 없음)"
        if b >= 0.25:
            notes.append("일부 저점 신호가 나타나기 시작함")
    else:
        code, text = "mixed", "방향성 불분명 (횡보·혼조)"
    return code, text, notes


def is_korean(ticker: str) -> bool:
    return (ticker or "").upper().endswith((".KS", ".KQ"))


def align_vix(vix: pd.Series | None, ticker: str = "",
              last_date: pd.Timestamp | None = None) -> pd.Series | None:
    """종목 날짜 기준으로 그날 알 수 있던 VIX 만 남긴다.

    미국 VIX 종가는 한국 장이 끝난 뒤에 나오므로, 한국 종목은 하루 늦춰
    (그날 한국 장에서는 전날 미국 종가까지만 알 수 있음) 미래 데이터가 섞이지 않게 한다.
    """
    if vix is None:
        return None
    v = vix.dropna()
    if is_korean(ticker):
        v = v.copy()
        v.index = v.index + pd.Timedelta(days=1)
    if last_date is not None:
        v = v[v.index <= pd.Timestamp(last_date)]
    return v


def analyze(df: pd.DataFrame, ticker: str = "", bench: pd.Series | None = None,
            vix: pd.Series | None = None, bench_name: str = "", name: str = "") -> Analysis:
    """일봉 OHLCV 를 분석한다 (오늘 지표만으로 판단, 2일 확인·저점 추적은 timing.analyze_full).

    bench: 비교 지수 종가 Series (상대강도·시장 환경용, 없으면 해당 항목 판단 불가)
    vix:   VIX 종가 Series (없으면 해당 항목 판단 불가). 한국 종목은 하루 늦춰 쓴다 (align_vix)
    """
    if len(df) < MIN_BARS:
        raise ValueError(f"데이터가 너무 짧습니다 ({len(df)}일). 최소 {MIN_BARS}일 필요, 1년 이상 권장.")
    return analyze_frame(build_frame(df), df, ticker=ticker, bench=bench, vix=vix,
                         bench_name=bench_name, name=name)


def analyze_frame(f: pd.DataFrame, df: pd.DataFrame, ticker: str = "", bench: pd.Series | None = None,
                  vix: pd.Series | None = None, bench_name: str = "", name: str = "",
                  weekly: pd.DataFrame | None = None) -> Analysis:
    """미리 계산한 지표 표(build_frame)로 분석. 지표는 모두 그날까지의 값만 쓰므로
    f.iloc[:p+1], df.iloc[:p+1] 로 자르면 p 일의 analyze() 와 같은 결과가 나온다."""
    if len(f) < MIN_BARS:
        raise ValueError(f"데이터가 너무 짧습니다 ({len(f)}일). 최소 {MIN_BARS}일 필요, 1년 이상 권장.")
    vix = align_vix(vix, ticker, f.index[-1])
    weekly = ind.to_weekly(df) if weekly is None else weekly
    wstage = weinstein_stage(weekly)

    checks = (_bottom_checks(f, weekly, vix) + _stage1_checks(f) + _stage2_checks(f)
              + _stage3_checks(f, weekly, bench, wstage))
    scores = {g: _score([c for c in checks if c.group == g]) for g in GROUPS}
    code, text, notes = _verdict(scores, f)

    close = _last(f["Close"])
    ctx: dict[str, str] = {}
    hi, lo = _last(f["high252"]), _last(f["low252"])
    ctx["52주 범위"] = f"고점 {_price(hi)} ({_pct(close / hi - 1)}) · 저점 {_price(lo)} ({_pct(close / lo - 1)})"
    ma = {n: s for n in (20, 60) if (s := ma_status(f, n)) is not None}
    for n, s in ma.items():
        ctx[f"{n}일선"] = s.text
    if bench is not None and len(bench.dropna()) > 220:
        bc = bench.dropna()
        b200 = ind.sma(bc, 200)
        b_up = _last(b200) > _ago(b200, 20)
        b_above = _last(bc) > _last(b200)
        ctx[f"시장({bench_name or '비교 지수'})"] = (
            f"200일선 {'위' if b_above else '아래'} · 200일선 {'상승' if b_up else '하락'} 중"
            + (" → 시장 상승 추세" if (b_up and b_above) else " → 시장 약세/혼조" if not b_above else ""))
    if vix is not None and len(vix.dropna()):
        v = _last(vix.dropna())
        mood = "극단적 공포" if v >= 40 else "공포" if v >= 30 else "경계" if v >= 20 else "안정"
        ctx["VIX"] = f"{_f(v)} ({mood})"

    lows = _pivots(f["Low"], "low")
    highs = _pivots(f["High"], "high")
    invalidation = None
    if lows:
        p, v = lows[-1]
        invalidation = (v, f.index[p])
        if close < v:
            notes.append(f"종가가 최근 스윙 저점 {_price(v)} 아래 · 저점이 다시 낮아지는 중")

    swings = {
        "lows": [(f.index[p], v) for p, v in lows[-2:]],
        "highs": [(f.index[p], v) for p, v in highs[-2:]],
    }

    return Analysis(
        ticker=ticker, last_date=f.index[-1], last_close=close, checks=checks, scores=scores,
        verdict_code=code, verdict=text, notes=notes, weinstein=(wstage[0], wstage[1]),
        context=ctx, invalidation=invalidation, frame=f, swings=swings, name=name, ma=ma,
    )
