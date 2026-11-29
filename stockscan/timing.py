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
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pandas as pd

from .signals import (MIN_BARS, Analysis, _price, align_vix, analyze_frame, bottom_history,
                      build_frame)

BOTTOM_TH = 0.5  # 저점 구간 후보 기준 (signals._verdict 와 같음)
EPISODE_GAP = 20  # 마지막 50% 이상인 날부터 이 거래일 수가 지나면 구간 종료
RANGE_MID, RANGE_HIGH = 1.4, 3.1  # 추가 하락 범위 (ATR% 배수: 과거 중앙값 · 80%)
MAX_DROP = 0.9  # 범위 하한 (가격이 0 아래로 계산되지 않게)
CONFIRM_DAYS = 2  # 최저 종가가 이 거래일 수만큼 지켜지면 확인
VIX_PANIC, VIX_DROP = 30.0, 0.15  # 최근 10일 VIX 최고가 30 이상이면 고점 대비 15% 하락도 필요
HISTORY_SHORT, HISTORY_LONG = 21, 60  # 저점 점수 이력: 평소엔 21일, 구간 중이면 60일

RANK = {"downtrend": 0, "mixed": 0, "bottoming": 1, "bottom_confirmed": 1,
        "stage1": 2, "stage2": 3, "stage3": 4}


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
    ctx = dict(a.context)
    peak = bottom_peak(hist)
    if peak is not None:
        today = a.scores["bottom"].score
        ctx["최근 20일 저점 신호 최고"] = (f"{peak[0] * 100:.0f}% ({peak[1]:%Y-%m-%d})"
                                    + (f" · 오늘 {today * 100:.0f}%" if _ok(today) else ""))
    return replace(a, verdict_code=code, verdict=text, notes=notes, context=ctx,
                   raw_verdict_code=a.verdict_code, raw_verdict=a.verdict,
                   watch=states.get(a.last_date))
