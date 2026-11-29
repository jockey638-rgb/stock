"""저점 신호와 실제 저점의 시차 보정 + 판단 2일 확인.

백테스트(2017-12 ~ 2026-11, QQQ·SPY·SOXX·SOXL·KODEX 200·SK하이닉스·삼성전자 일별 walk-forward)
에서 찾은 규칙을 적용한다.

1. 저점 구간 추적 (BottomWatch)
   - 저점 신호 점수가 50% 이상인 날 구간이 시작되고, 마지막 50% 이상인 날부터 20거래일이
     지나면 끝난다.
   - 가격 보정: 구간이 시작된 날 종가에서 하루 평균 진폭(ATR, 가격 대비 %)의 1.4배(중앙값) ·
     3.1배(80%)까지 더 빠질 수 있다고 본다 (과거 49번 중 절반·80%가 각 범위 안).
   - 시점 보정: 구간 안의 최저 종가가 2거래일 동안 깨지지 않고, VIX 가 최근 10일 중 30 이상이었다면
     10일 고점보다 15% 이상 내려왔을 때 '저점 확인(잠정)'. 확인 뒤 그 최저 종가 아래로 마감하면
     확인을 취소하고 다시 기다린다.
     (큰 저점 24곳에서 실제 저점 2거래일 뒤가 중앙값, 10년간 확인 뒤 20일 안에 저점이 깨진 비율
     37% — 50% 첫 도달 시점 기준은 84%)
2. 판단 2일 확인: 1단계 이상이 걸린 판단 변경은 이틀 연속 같은 판단일 때만 바꾼다
   (하락·혼조·저점 사이 변경은 바로 반영). 판단이 바뀌는 횟수 −41%, 이후 성과는 같거나 조금 나음.
3. 신호 겹침: 심리(VIX 30↑) · 차트(RSI 다이버전스 또는 쌍바닥, 최근 10일) · 과매도(20일선 이격도 90 이하,
   최근 10일) 중 몇 개가 겹쳤는지. 유튜브에서 흔히 말하는 '2~3개 신호가 겹칠 때'를 검증한 결과
   (아래 OVERLAP_STATS) 와 함께 보여 준다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pandas as pd

from .signals import (MIN_BARS, Analysis, _price, align_vix, analyze_frame, bottom_history,
                      build_frame, double_bottom_recent)

BOTTOM_TH = 0.5  # 저점 구간 후보 기준 (signals._verdict 와 같음)
EPISODE_GAP = 20  # 마지막 50% 이상인 날부터 이 거래일 수가 지나면 구간 종료
RANGE_MID, RANGE_HIGH = 1.4, 3.1  # 추가 하락 범위 (ATR% 배수: 과거 중앙값 · 80%)
MAX_DROP = 0.9  # 범위 하한 (가격이 0 아래로 계산되지 않게)
CONFIRM_DAYS = 2  # 최저 종가가 이 거래일 수만큼 지켜지면 확인
VIX_PANIC, VIX_DROP = 30.0, 0.15  # 최근 10일 VIX 최고가 30 이상이면 고점 대비 15% 하락도 필요
HISTORY_SHORT, HISTORY_LONG = 21, 60  # 저점 점수 이력: 평소엔 21일, 구간 중이면 60일

RANK = {"downtrend": 0, "mixed": 0, "bottoming": 1, "bottom_confirmed": 1,
        "stage1": 2, "stage2": 3, "stage3": 4}

STRONG_TH = 0.6  # 저점 신호 60% 이상 = 강한 저점 신호 (표시만, 판단 기준은 50% 그대로)
# 10년 일별 백테스트 (2017-12 ~ 2026-11, 7종목): 저점 신호가 60%를 처음 넘은 날 매수
STRONG_NOTE = ("강한 저점 신호 (60% 이상): 과거 22번 · 20일 뒤 오른 비율 82% · 60일 평균 +22.5% "
               "(50% 기준은 76% · +12.3%). 단 한국 종목과 2022년 이후에는 60일 뒤 오른 비율이 40~55%로 약했음")


def is_strong(score: float | None) -> bool:
    return score is not None and score == score and score >= STRONG_TH


OVERSOLD_DISP = 0.90  # 20일선 이격도 90 이하 = 과매도
OVERLAP_DAYS = 10
# 10년 일별 백테스트 (2017-12 ~ 2026-11, 7종목): 겹침이 새로 생긴 날 산 뒤 20거래일
# (아무 날이나 샀을 때 오른 비율 60%)
OVERLAP_STATS = {
    frozenset({"심리", "차트", "과매도"}): "과거 15번 · 20일 뒤 오른 비율 80% · 5% 넘게 더 빠진 비율 33%",
    frozenset({"심리", "차트"}): "과거 51번 · 20일 뒤 오른 비율 78% · 5% 넘게 더 빠진 비율 35%",
    frozenset({"심리", "과매도"}): ("과거 35번 · 20일 뒤 오른 비율 63% · 60일 평균 +40%였지만 "
                                 "54%는 5% 넘게 더 빠짐"),
    frozenset({"차트", "과매도"}): "과거 31번 · 20일 뒤 오른 비율 61% (평소와 비슷, VIX 공포 없이 겹친 경우)",
}


@dataclass(frozen=True)
class Overlap:
    """저점 신호 겹침 (그날까지의 데이터로)."""
    psych: bool  # 심리: 최근 10일 VIX 최고 30 이상
    chart: bool  # 차트: 최근 10일 안 RSI 다이버전스 또는 쌍바닥
    oversold: bool  # 과매도: 최근 10일 안 20일선 이격도 90 이하
    disp20: float  # 오늘 20일선 이격도 (종가/20일선, 0.9 = 90)
    disp20_min: float  # 최근 10일 최저
    chart_detail: str = ""

    @property
    def names(self) -> list[str]:
        return [n for n, ok in (("심리", self.psych), ("차트", self.chart), ("과매도", self.oversold)) if ok]

    @property
    def count(self) -> int:
        return len(self.names)

    @property
    def label(self) -> str:
        """요약 표용: 2개 이상일 때만 (예: '2/3 심리·차트')."""
        return f"{self.count}/3 {'·'.join(self.names)}" if self.count >= 2 else "-"

    @property
    def strong(self) -> bool:
        """과거 성과가 평소보다 뚜렷하게 좋았던 겹침 (심리 + 차트 포함)."""
        return self.psych and self.chart

    def note(self) -> str | None:
        if self.count < 2:
            return None
        parts = []
        if self.psych:
            parts.append("심리(VIX 30↑)")
        if self.chart:
            parts.append(f"차트({self.chart_detail})" if self.chart_detail else "차트")
        if self.oversold:
            parts.append(f"과매도(20일선 이격도 최저 {self.disp20_min * 100:.0f})")
        stats = OVERLAP_STATS.get(frozenset(self.names), "")
        return f"신호 겹침 {self.count}/3: " + " · ".join(parts) + (f" — {stats}" if stats else "")


def overlap_at(f: pd.DataFrame, hist: pd.DataFrame) -> Overlap:
    """f: 그날까지의 지표 표, hist: 같은 날로 끝나는 저점 점수 이력(div, vix_on 열)."""
    recent = hist.iloc[-OVERLAP_DAYS:] if hist is not None and len(hist) else None
    psych = bool(recent["vix_on"].iloc[-1]) if recent is not None and "vix_on" in recent else False
    div = bool(recent["div"].any()) if recent is not None and "div" in recent else False
    w, w_detail = double_bottom_recent(f, OVERLAP_DAYS)
    disp = (f["Close"] / f["sma20"]).iloc[-OVERLAP_DAYS:]
    dmin = float(disp.min()) if disp.notna().any() else float("nan")
    detail = " · ".join(x for x in (("RSI 다이버전스" if div else ""), (f"쌍바닥 {w_detail}" if w else "")) if x)
    return Overlap(psych=psych, chart=div or w, oversold=bool(_ok(dmin) and dmin <= OVERSOLD_DISP),
                   disp20=float(disp.iloc[-1]), disp20_min=dmin, chart_detail=detail)


@dataclass(frozen=True)
class BottomWatch:
    """저점 구간 상태 (그날까지의 데이터로)."""
    start: pd.Timestamp  # 저점 신호 50% 첫 도달일
    start_close: float
    atr_pct: float  # 시작일 ATR (가격 대비, 0.03 = 3%)
    last_signal: pd.Timestamp  # 마지막으로 50% 이상이었던 날
    low_date: pd.Timestamp  # 구간 안 최저 종가 날
    low_close: float
    days_held: int  # 최저 종가 뒤 새 저점 없이 지난 거래일
    confirmed: bool
    confirm_date: pd.Timestamp | None
    vix_needed: bool  # 최근 10일 VIX 최고 ≥ 30 (공포장) 이라 VIX 하락도 확인 조건
    vix_ok: bool
    breaks: int  # 확인 뒤 저점이 깨진 횟수

    def drop(self, k: float) -> float:
        """시작일 종가 대비 예상 추가 하락률 (0.12 = −12%)."""
        return min(k * self.atr_pct, MAX_DROP) if _ok(self.atr_pct) else float("nan")

    @property
    def range_mid(self) -> float:
        return self.start_close * (1 - self.drop(RANGE_MID))

    @property
    def range_high(self) -> float:
        return self.start_close * (1 - self.drop(RANGE_HIGH))


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def watch_series(hist: pd.DataFrame, vix: pd.Series | None = None) -> list[BottomWatch | None]:
    """날짜순 저점 점수 이력(close, bottom, atr) → 날마다의 저점 구간 상태 (구간 밖이면 None).

    vix: 종목 날짜에 맞춘 VIX (signals.align_vix 결과). 없으면 VIX 조건 없이 2일 규칙만.
    """
    out: list[BottomWatch | None] = []
    if hist is None or hist.empty:
        return out
    dates = hist.index
    close = hist["close"].to_numpy(dtype=float)
    score = hist["bottom"].to_numpy(dtype=float)
    atr = hist["atr_pct"].to_numpy(dtype=float) if "atr_pct" in hist else [float("nan")] * len(hist)
    if vix is not None and len(vix):
        v = vix.reindex(vix.index.union(dates)).ffill().reindex(dates)
        vmax = v.rolling(10, min_periods=1).max().to_numpy()
        vnow = v.to_numpy()
    else:
        vmax = vnow = None
    st = None  # dict (가변 상태)
    for i in range(len(dates)):
        if st is not None and i - st["last_i"] > EPISODE_GAP:
            st = None
        if score[i] >= BOTTOM_TH:
            if st is None:
                st = {"start_i": i, "last_i": i, "low_i": i, "confirm_i": None, "breaks": 0}
            st["last_i"] = i
        if st is None:
            out.append(None)
            continue
        if close[i] < close[st["low_i"]]:
            if st["confirm_i"] is not None:
                st["breaks"] += 1
                st["confirm_i"] = None
            st["low_i"] = i
        held = i - st["low_i"]
        need = vmax is not None and _ok(vmax[i]) and vmax[i] >= VIX_PANIC
        vix_ok = (not need) or (_ok(vnow[i]) and vnow[i] <= (1 - VIX_DROP) * vmax[i])
        if st["confirm_i"] is None and held >= CONFIRM_DAYS and vix_ok:
            st["confirm_i"] = i
        s = st["start_i"]
        out.append(BottomWatch(
            start=dates[s], start_close=float(close[s]), atr_pct=float(atr[s]),
            last_signal=dates[st["last_i"]], low_date=dates[st["low_i"]],
            low_close=float(close[st["low_i"]]), days_held=int(held),
            confirmed=st["confirm_i"] is not None,
            confirm_date=dates[st["confirm_i"]] if st["confirm_i"] is not None else None,
            vix_needed=bool(need), vix_ok=bool(vix_ok), breaks=int(st["breaks"])))
    return out


def apply_watch(code: str, text: str, notes: list[str],
                w: BottomWatch | None) -> tuple[str, str, list[str]]:
    """그날의 판단에 저점 구간 상태를 반영 (1단계 이상이면 그대로)."""
    notes = list(notes)
    if w is None or RANK.get(code, 0) >= 2:
        return code, text, notes
    if w.confirmed:
        code, text = "bottom_confirmed", "저점 확인 (잠정)"
        notes = [n for n in notes if not n.startswith("추세 전환은 아직")]
        why = f"신호 뒤 최저 종가 {_price(w.low_close)}({w.low_date:%m-%d}) 이후 {w.days_held}거래일째 새 저점 없음"
        if w.vix_needed:
            why += " · VIX 가 10일 고점보다 15% 이상 내려옴"
        notes.insert(0, why)
        notes.insert(1, f"{_price(w.low_close)} 아래로 마감하면 확인 무효 · 아직 상승 전환(1단계) 전")
    else:
        rng = (f"과거 기준 추가 하락 범위({w.start:%m-%d} 종가 {_price(w.start_close)} 기준): "
               f"중앙 {_price(w.range_mid)} (−{w.drop(RANGE_MID) * 100:.0f}%) · "
               f"80% {_price(w.range_high)} (−{w.drop(RANGE_HIGH) * 100:.0f}%) · "
               f"하루 평균 진폭(ATR) {w.atr_pct * 100:.1f}%의 {RANGE_MID}·{RANGE_HIGH}배, "
               f"보통 5거래일·80%는 15거래일 안에 최저")
        wait = (f"저점 확인 대기: 최저 종가 {_price(w.low_close)}({w.low_date:%m-%d})가 "
                f"{CONFIRM_DAYS}거래일 지켜지면" + (" · VIX 가 10일 고점보다 15% 이상 내려오면" if w.vix_needed else "")
                + " 확인")
        notes += [rng, wait]
    return code, text, notes


def _level(rank: int) -> int:
    """2일 확인에서 비교하는 단계: 1단계 미만(하락·혼조·저점)은 모두 같은 단계로 본다."""
    return rank if rank >= 2 else 0


def hold_rank(prev_shown: int, prev_raw: int, raw: int) -> int:
    """판단 2일 확인: 1단계 이상이 걸린 변경은 이틀 연속 같은 단계일 때만 반영."""
    if _level(raw) == _level(prev_raw):
        return raw
    if raw < 2 and prev_shown < 2:
        return raw
    return prev_shown


def finalize(days: list[tuple[str, str, list[str]]]) -> list[tuple[str, str, list[str], bool]]:
    """날짜순 [(판단 코드, 문구, 메모)] → 2일 확인을 적용한 [(코드, 문구, 메모, 유지됨)].

    유지됨=True 면 오늘 지표만의 판단과 다르게 이전 판단을 유지한 것.
    """
    out = []
    last_by_rank: dict[int, tuple[str, str]] = {}
    shown = prev_raw = None
    for code, text, notes in days:
        raw = RANK.get(code, 0)
        shown = raw if shown is None else hold_rank(shown, prev_raw, raw)
        last_by_rank[raw] = (code, text)
        if shown == raw:
            out.append((code, text, notes, False))
        else:
            c, t = last_by_rank[shown]
            out.append((c, t, [f"오늘 지표만 보면 '{text}' · 판단은 2거래일 연속일 때 바꿉니다"] + notes, True))
        prev_raw = raw
    return out


def bottom_peak(hist: pd.DataFrame, days: int = 20) -> tuple[float, pd.Timestamp] | None:
    """최근 days 거래일 중 저점 신호 점수 최고값과 그 날 (같으면 가장 최근)."""
    if hist is None or hist.empty:
        return None
    h = hist["bottom"].iloc[-days:]
    mx = float(h.max())
    return mx, h[h == mx].index[-1]


def analyze_full(df: pd.DataFrame, ticker: str = "", bench: pd.Series | None = None,
                 vix: pd.Series | None = None, bench_name: str = "", name: str = "") -> Analysis:
    """앱·명령줄용 분석: 오늘 지표 판단 + 저점 구간 추적(시차·가격 보정) + 판단 2일 확인."""
    if len(df) < MIN_BARS:
        raise ValueError(f"데이터가 너무 짧습니다 ({len(df)}일). 최소 {MIN_BARS}일 필요, 1년 이상 권장.")
    f = build_frame(df)
    n = len(f)
    kw = dict(ticker=ticker, bench=bench, vix=vix, bench_name=bench_name, name=name)
    raws = [analyze_frame(f.iloc[: p + 1], df.iloc[: p + 1], **kw)
            for p in range(max(MIN_BARS - 1, n - 3), n)]
    hist = bottom_history(f, df, ticker, vix, days=HISTORY_SHORT)
    if len(hist) and (hist["bottom"] >= BOTTOM_TH).any():  # 저점 구간 중이면 시작일까지 더 거슬러 감
        hist = bottom_history(f, df, ticker, vix, days=HISTORY_LONG)
    states = dict(zip(hist.index, watch_series(hist, align_vix(vix, ticker))))
    days = [apply_watch(a.verdict_code, a.verdict, a.notes, states.get(a.last_date)) for a in raws]
    code, text, notes, _ = finalize(days)[-1]
    a = raws[-1]
    ov = overlap_at(f, hist)
    if is_strong(a.scores["bottom"].score):
        notes = list(notes) + [STRONG_NOTE]
    if ov.note():
        notes = list(notes) + [ov.note()]
    ctx = dict(a.context)
    ctx["20일선 이격도"] = (f"{ov.disp20 * 100:.1f} · 최근 10일 최저 {ov.disp20_min * 100:.1f}"
                        f" (90 이하면 과매도)")
    ctx["신호 겹침 (심리·차트·과매도)"] = (f"{ov.count}/3" + (f" · {'·'.join(ov.names)}" if ov.names else ""))
    peak = bottom_peak(hist)
    if peak is not None:
        today = a.scores["bottom"].score
        ctx["최근 20일 저점 신호 최고"] = (f"{peak[0] * 100:.0f}% ({peak[1]:%Y-%m-%d})"
                                    + (f" · 오늘 {today * 100:.0f}%" if _ok(today) else ""))
    return replace(a, verdict_code=code, verdict=text, notes=notes, context=ctx,
                   raw_verdict_code=a.verdict_code, raw_verdict=a.verdict,
                   watch=states.get(a.last_date), overlap=ov)
