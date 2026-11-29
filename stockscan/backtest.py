"""저점 구간 백테스트 (walk-forward).

실제 저점 앞뒤의 매 거래일마다 '그날까지의 데이터만' 써서 analyze() 를 돌려,
저점 신호와 상승 전환 단계가 언제 나왔는지, 실제 저점·이후 흐름과 맞았는지 평가한다.
미래 데이터를 쓰지 않도록 매일 데이터를 잘라서 처음부터 다시 계산한다
(스윙 고점·저점은 오른쪽 봉이 지나야 확정되므로 잘라서 계산해야 실제와 같다).

명령줄:
    python -m stockscan.backtest QQQ SOXX SOXL 069500 000660 --dates 2018-12-24 2019-05-31 2020-03-20 2022-10-14 2025-04-08 2026-11-20
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .signals import align_vix, analyze, double_bottom_recent
from .timing import OVERLAP_DAYS, OVERSOLD_DISP, RANK, apply_watch, finalize, watch_series

LOOKBACK_BARS = 750  # 매일 최근 3년(앱 기본 기간)만 써서 앱과 같은 조건으로 계산
SEARCH = 15  # 입력한 날짜 ±15거래일 안에서 실제 저점(최저 종가)을 찾음
PRE, POST = 40, 90  # 저점 전 40거래일 ~ 저점 후 90거래일을 매일 분석
BOTTOM_TH = 0.5  # 저점 신호 점수 50% 이상 = 앱의 '저점 구간 후보' 기준
NEAR_PRE, NEAR_POST = 10, 5  # 저점 10거래일 전 ~ 5거래일 후 안에 나오면 '저점에서 나온 신호'
WARMUP = 25  # 저점 구간 추적·2일 확인을 위해 분석 시작 전 더 계산하는 거래일
STAGE_RANK = {1: 2, 2: 3, 3: 4}  # 1단계 이상 = rank 2 이상


def period_for(dates, today: pd.Timestamp | None = None) -> str:
    """백테스트에 필요한 시세 기간: 가장 이른 날짜 앞으로 1년(지표 계산) + 여유를 둔다."""
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    oldest = min(pd.Timestamp(d) for d in dates) if len(dates) else today
    years = (today - oldest).days / 365.25 + 1.3
    return "5y" if years <= 5 else "10y" if years <= 10 else "max"


def _sc(a, g: str) -> float:
    v = a.scores[g].score
    return 0.0 if v is None or math.isnan(v) else float(v)


def walk_forward(df: pd.DataFrame, start, end, bench: pd.Series | None = None,
                 vix: pd.Series | None = None, ticker: str = "",
                 min_history: int = 260, lookback: int | None = LOOKBACK_BARS,
                 warmup: int = 0) -> pd.DataFrame:
    """start~end 의 각 거래일에 그날까지의 데이터로 analyze() 한 결과 표.

    판단(verdict, rank)은 앱과 같게 저점 구간 추적(저점 확인)과 2일 확인을 적용한 값이고,
    raw_verdict 는 그날 지표만의 판단이다.
    lookback: 매일 쓰는 최근 봉 수. None 이면 그날까지의 데이터를 전부 쓴다
              (분석 화면과 같은 데이터로 계산할 때).
    warmup: 저점 구간·2일 확인 상태를 이어받기 위해 start 전에 더 계산할 거래일 수 (결과에는 안 나옴)
    """
    idx = df.index
    pos = np.flatnonzero((idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end)))
    if len(pos):
        pos = np.r_[np.arange(max(0, pos[0] - warmup), pos[0]), pos]
    rows, days = [], []
    for p in pos:
        if p + 1 < min_history:
            continue
        d = idx[p]
        sub = df.iloc[: p + 1] if lookback is None else df.iloc[max(0, p + 1 - lookback): p + 1]
        b = bench.loc[:d] if bench is not None else None
        v = vix.loc[:d] if vix is not None else None
        a = analyze(sub, ticker=ticker, bench=b, vix=v)
        days.append((a.verdict_code, a.verdict, a.notes))
        on = {c.key: bool(c.passed) for c in a.group_checks("bottom")}
        disp = (a.frame["Close"] / a.frame["sma20"]).iloc[-OVERLAP_DAYS:]
        rows.append({
            "date": d, "close": a.last_close,
            "bottom": _sc(a, "bottom"), "s1": _sc(a, "stage1"),
            "s2": _sc(a, "stage2"), "s3": _sc(a, "stage3"),
            "raw_verdict": a.verdict_code, "weinstein": a.weinstein[0],
            "bottom_hits": [c.label for c in a.group_checks("bottom") if c.passed],
            "bottom_n": a.scores["bottom"].passed, "bottom_total": a.scores["bottom"].total,
            "atr_pct": float(a.frame["atr_pct"].iloc[-1]),
            "vix_on": on.get("vix", False), "div": on.get("divergence", False),
            "w_recent": double_bottom_recent(a.frame, OVERLAP_DAYS)[0],
            "oversold": bool(disp.min() <= OVERSOLD_DISP) if disp.notna().any() else False,
        })
    if not rows:
        return pd.DataFrame()
    tl = pd.DataFrame(rows).set_index("date")
    states = watch_series(tl, align_vix(vix, ticker))
    final = finalize([apply_watch(c, t, n, w) for (c, t, n), w in zip(days, states)])
    tl["verdict"] = [c for c, _, _, _ in final]
    tl["verdict_text"] = [t for _, t, _, _ in final]
    tl["held"] = [h for _, _, _, h in final]
    tl["rank"] = [RANK.get(c, 0) for c in tl["verdict"]]
    tl["confirmed"] = [bool(w and w.confirmed) for w in states]
    tl["watch_start"] = [w.start if w else pd.NaT for w in states]
    tl["watch_low"] = [w.low_close if w else np.nan for w in states]
    tl["range_mid"] = [w.range_mid if w else np.nan for w in states]
    tl["range_high"] = [w.range_high if w else np.nan for w in states]
    chart = tl["div"].astype(bool).rolling(OVERLAP_DAYS, min_periods=1).max().astype(bool) | tl["w_recent"]
    tl["overlap"] = tl["vix_on"].astype(int) + chart.astype(int) + tl["oversold"].astype(int)
    return tl.loc[pd.Timestamp(start):]


def most_bottom_days(tl: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """저점 신호가 많이 켜진 날 순서 (켜진 개수 → 가중 점수 → 먼저 온 날)."""
    if tl.empty or "bottom_n" not in tl:
        return pd.DataFrame()
    t = tl.reset_index()
    t = t.sort_values(["bottom_n", "bottom", "date"], ascending=[False, False, True])
    return t.head(top).reset_index(drop=True)


def _most_text(ep: "Episode") -> str:
    if ep.most_date is None:
        return "-"
    ties = f" · 같은 개수 {ep.most_ties}일" if ep.most_ties > 1 else ""
    return (f"{ep.most_date:%Y-%m-%d} ({_rel(ep, ep.most_date)}) · {ep.most_total}개 중 {ep.most_n}개"
            f" · 점수 {float(ep.timeline.loc[ep.most_date, 'bottom']) * 100:.0f}%{ties}")


@dataclass
class Episode:
    ticker: str
    name: str
    target: pd.Timestamp  # 입력한 날짜
    low_date: pd.Timestamp | None = None
    low_close: float = float("nan")
    timeline: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    error: str = ""
    # 저점 신호
    bottom_peak: float = 0.0
    bottom_peak_date: pd.Timestamp | None = None
    bottom_first: pd.Timestamp | None = None  # 저점 근처에서 처음 50% 이상
    bottom_hits: list[str] = field(default_factory=list)
    most_date: pd.Timestamp | None = None  # 분석 기간 중 저점 신호가 가장 많이 켜진 날
    most_n: int = 0
    most_total: int = 0
    most_hits: list[str] = field(default_factory=list)
    most_ties: int = 0  # 같은 개수였던 날 수
    bottom_verdict: str = ""
    # 시차·가격 보정 (timing.py)
    confirm_date: pd.Timestamp | None = None  # 실제 저점 당일~30거래일 뒤 첫 저점 확인(잠정) 날
    early_confirms: int = 0  # 실제 저점 10거래일 전부터 그 전날까지 나왔다가 저점에서 무효가 된 확인 횟수
    overlap_first: pd.Timestamp | None = None  # 저점 10일 전 ~ 30일 후 처음으로 신호 2개 이상 겹친 날
    overlap_max: int = 0  # 그 구간 최대 겹침 수
    confirm_gain: float = float("nan")  # 확인 날 종가가 실제 저점보다 몇 % 위
    watch_start: pd.Timestamp | None = None  # 실제 저점이 속한 저점 구간의 시작(50% 첫 도달)
    range_mid: float = float("nan")  # 그 날 기준 추가 하락 범위 (중앙 · 80%)
    range_high: float = float("nan")
    # 상승 신호
    stage_dates: dict[int, pd.Timestamp | None] = field(default_factory=dict)
    stage_gain: dict[int, float] = field(default_factory=dict)  # 저점 대비 상승률(신호 시점)
    stage_after: dict[int, float] = field(default_factory=dict)  # 신호 후 40거래일 수익률
    false_starts: list[pd.Timestamp] = field(default_factory=list)  # 저점 전 1단계 이상
    whipsaws: int = 0  # 저점 후 1단계 이상 나왔다가 다시 하락 추세로 돌아간 횟수
    up_verdict: str = ""
    end_gain: float = float("nan")  # 저점 → 분석 마지막 날

    @property
    def label(self) -> str:
        return f"{self.target:%Y-%m}"

    def tdays(self, d: pd.Timestamp | None) -> int | None:
        """저점 기준 거래일 차이 (+면 저점 후)."""
        if d is None or self.low_date is None or self.timeline.empty:
            return None
        idx = self.timeline.index
        return int(idx.get_loc(d) - idx.get_loc(self.low_date))


def find_low(df: pd.DataFrame, target, search: int = SEARCH) -> pd.Timestamp | None:
    idx = df.index
    pos = int(idx.searchsorted(pd.Timestamp(target)))
    lo, hi = max(0, pos - search), min(len(df), pos + search + 1)
    if lo >= hi:
        return None
    return df["Close"].iloc[lo:hi].idxmin()


def evaluate(df: pd.DataFrame, target, ticker: str = "", name: str = "",
             bench: pd.Series | None = None, vix: pd.Series | None = None) -> Episode:
    ep = Episode(ticker=ticker, name=name, target=pd.Timestamp(target))
    first, last = df.index[0], df.index[-1]
    if not (first <= ep.target <= last + pd.Timedelta(days=7)):
        ep.error = f"해당 날짜의 시세가 없습니다 (데이터 범위 {first:%Y-%m-%d} ~ {last:%Y-%m-%d})"
        return ep
    low = find_low(df, target)
    if low is None:
        ep.error = "해당 날짜 근처 데이터가 없습니다"
        return ep
    ep.low_date, ep.low_close = low, float(df.loc[low, "Close"])
    p = df.index.get_loc(low)
    start = df.index[max(0, p - PRE)]
    end = df.index[min(len(df) - 1, p + POST)]
    tl = walk_forward(df, start, end, bench=bench, vix=vix, ticker=ticker, warmup=WARMUP)
    if tl.empty or low not in tl.index:
        ep.error = "저점 이전 데이터가 부족합니다 (1년 이상 필요)"
        return ep
    ep.timeline = tl
    lp = tl.index.get_loc(low)

    # ── 저점 신호: 저점 10거래일 전 ~ 5거래일 후 ──
    near = tl.iloc[max(0, lp - NEAR_PRE): lp + NEAR_POST + 1]
    ep.bottom_peak = float(near["bottom"].max())
    ep.bottom_peak_date = near["bottom"].idxmax()
    hit = near.index[near["bottom"] >= BOTTOM_TH]
    ep.bottom_first = hit[0] if len(hit) else None
    ep.bottom_hits = list(tl.loc[ep.bottom_peak_date, "bottom_hits"])
    most = most_bottom_days(tl, top=1)
    if len(most):
        best = most.iloc[0]
        ep.most_date, ep.most_n, ep.most_total = best["date"], int(best["bottom_n"]), int(best["bottom_total"])
        ep.most_hits = list(best["bottom_hits"])
        ep.most_ties = int((tl["bottom_n"] == ep.most_n).sum())
    # ── 시차·가격 보정: 저점이 속한 구간의 추가 하락 범위, 저점 10일 전 ~ 30일 후 첫 확인 ──
    if pd.notna(tl.loc[low, "watch_start"]):
        ep.watch_start = tl.loc[low, "watch_start"]
        ep.range_mid, ep.range_high = float(tl.loc[low, "range_mid"]), float(tl.loc[low, "range_high"])
    ov = tl["overlap"].iloc[max(0, lp - NEAR_PRE): lp + 31]
    ep.overlap_max = int(ov.max()) if len(ov) else 0
    if (ov >= 2).any():
        ep.overlap_first = ov.index[(ov >= 2).to_numpy()][0]
    conf = tl["confirmed"]
    new = conf & ~conf.shift(1, fill_value=False)
    ep.early_confirms = int(new.iloc[max(0, lp - NEAR_PRE): lp].sum())
    new = new.iloc[lp: lp + 31]
    if new.any():
        ep.confirm_date = new.index[new.to_numpy()][0]
        ep.confirm_gain = float(tl.loc[ep.confirm_date, "close"]) / ep.low_close - 1
    if ep.bottom_first is not None:
        ep.bottom_verdict = "부합"
    elif ep.bottom_peak >= 0.35:
        ep.bottom_verdict = "부분 부합"
    else:
        ep.bottom_verdict = "불일치"

    # ── 상승 신호: 저점 이후 처음으로 각 단계에 도달한 날 ──
    after = tl.iloc[lp:]
    for k, r in STAGE_RANK.items():
        hits = after.index[after["rank"] >= r]
        d = hits[0] if len(hits) else None
        ep.stage_dates[k] = d
        if d is not None:
            ep.stage_gain[k] = float(tl.loc[d, "close"]) / ep.low_close - 1
            dp = df.index.get_loc(d)
            if dp + 40 < len(df):
                ep.stage_after[k] = float(df["Close"].iloc[dp + 40]) / float(df["Close"].iloc[dp]) - 1
    before = tl.iloc[:lp]
    starts = before["rank"] >= 2
    ep.false_starts = list(before.index[starts & ~starts.shift(1, fill_value=False)])
    if ep.stage_dates.get(1) is not None:
        seg = after.loc[ep.stage_dates[1]:]
        stop = ep.stage_dates.get(2) or seg.index[-1]
        seg = seg.loc[:stop]
        up = seg["rank"] >= 2
        ep.whipsaws = int(((~up) & up.shift(1, fill_value=False) & (seg["verdict"] == "downtrend")).sum())
    ep.end_gain = float(tl["close"].iloc[-1]) / ep.low_close - 1

    s2 = ep.stage_dates.get(2)
    s1 = ep.stage_dates.get(1)
    if s2 is not None and ep.stage_after.get(2, 0.0) >= 0:
        ep.up_verdict = "부합"
    elif s2 is not None or s1 is not None:
        ep.up_verdict = "부분 부합"
    else:
        ep.up_verdict = "불일치"
    return ep


# ───────────────────────── 출력 ─────────────────────────

def _pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.1f}%"


def _d(ts) -> str:
    return "-" if ts is None else f"{ts:%Y-%m-%d}"


def _rel(ep: Episode, d) -> str:
    n = ep.tdays(d)
    if n is None:
        return ""
    return "저점 당일" if n == 0 else (f"저점 {-n}거래일 전" if n < 0 else f"저점 {n}거래일 후")


MARK = {"부합": "✅", "부분 부합": "△", "불일치": "❌"}


def _early_text(ep: Episode) -> str:
    return f" (저점 전 조기 확인 {ep.early_confirms}회는 저점에서 무효)" if ep.early_confirms else ""


def _confirm_text(ep: Episode) -> str:
    if ep.confirm_date is None:
        return "저점 후 30거래일 안에 없음" + _early_text(ep)
    return (f"{_d(ep.confirm_date)} ({_rel(ep, ep.confirm_date)}) · 실제 저점보다 {_pct(ep.confirm_gain)}"
            + _early_text(ep))


def _overlap_text(ep: Episode) -> str:
    if ep.overlap_first is None:
        return f"저점 10일 전 ~ 30일 후에 없음 (최대 {ep.overlap_max}/3)"
    return (f"{_d(ep.overlap_first)} ({_rel(ep, ep.overlap_first)}) 처음 · 구간 최대 {ep.overlap_max}/3"
            f" · 실제 저점보다 {_pct(float(ep.timeline.loc[ep.overlap_first, 'close']) / ep.low_close - 1)}")


def _range_text(ep: Episode) -> str:
    if ep.watch_start is None or not (ep.range_high == ep.range_high):
        return "저점이 저점 구간(50% 이상) 안에 없음"
    where = ("중앙 범위 안" if ep.low_close >= ep.range_mid else
             "80% 범위 안" if ep.low_close >= ep.range_high else "80% 범위보다 더 빠짐")
    return (f"{_d(ep.watch_start)} 기준 중앙 {ep.range_mid:,.2f} · 80% {ep.range_high:,.2f}"
            f" → 실제 저점 {ep.low_close:,.2f} ({where})")


def summary_row(ep: Episode) -> dict:
    row = {"종목": ep.name or ep.ticker, "구간": ep.label, "실제 저점": _d(ep.low_date)}
    if ep.error:
        row["저점 신호"] = row["상승 신호"] = f"⚠️ {ep.error}"
        return row
    row["저점 신호"] = f"{MARK[ep.bottom_verdict]} {ep.bottom_verdict} (최고 {ep.bottom_peak * 100:.0f}%)"
    row["저점 신호 최다일"] = (f"{ep.most_date:%Y-%m-%d} · {ep.most_n}/{ep.most_total}개 · {_rel(ep, ep.most_date)}"
                          if ep.most_date is not None else "-")
    row["저점 확인"] = (("-" if ep.confirm_date is None
                     else f"{ep.tdays(ep.confirm_date):+d}일 · 저점보다 {_pct(ep.confirm_gain)}")
                    + (f" · 조기 {ep.early_confirms}회" if ep.early_confirms else ""))
    row["신호 겹침"] = ("-" if ep.overlap_first is None else
                     f"{ep.tdays(ep.overlap_first):+d}일 · 최대 {ep.overlap_max}/3")
    row["상승 신호"] = f"{MARK[ep.up_verdict]} {ep.up_verdict}"
    for k in (1, 2, 3):
        d = ep.stage_dates.get(k)
        row[f"{k}단계"] = "-" if d is None else f"+{ep.tdays(d)}일 · {_pct(ep.stage_gain.get(k))}"
    row["저점 전 헛신호"] = f"{len(ep.false_starts)}회"
    row["저점→마지막"] = _pct(ep.end_gain)
    return row


def to_text(ep: Episode) -> str:
    title = f"[{ep.name or ep.ticker} ({ep.ticker}) · {ep.label} 저점]"
    if ep.error:
        return f"{title}\n  ⚠️ {ep.error}"
    lines = [title,
             f"  실제 저점: {_d(ep.low_date)} 종가 {ep.low_close:,.2f}",
             f"  저점 신호: {MARK[ep.bottom_verdict]} {ep.bottom_verdict} — 최고 {ep.bottom_peak * 100:.0f}% "
             f"({_d(ep.bottom_peak_date)}, {_rel(ep, ep.bottom_peak_date)})"
             + (f", 50% 첫 도달 {_d(ep.bottom_first)} ({_rel(ep, ep.bottom_first)})" if ep.bottom_first else ""),
             f"     켜진 항목: {', '.join(ep.bottom_hits) or '없음'}",
             f"  저점 신호가 가장 많이 켜진 날: {_most_text(ep)}",
             f"     켜진 항목: {', '.join(ep.most_hits) or '없음'}",
             f"  저점 확인(잠정): {_confirm_text(ep)}",
             f"  신호 겹침(2개 이상): {_overlap_text(ep)}",
             f"  추가 하락 범위: {_range_text(ep)}",
             f"  상승 신호: {MARK[ep.up_verdict]} {ep.up_verdict}"]
    for k in (1, 2, 3):
        d = ep.stage_dates.get(k)
        if d is None:
            lines.append(f"     {k}단계: 분석 기간 안에 없음")
        else:
            lines.append(f"     {k}단계: {_d(d)} ({_rel(ep, d)}) · 저점 대비 {_pct(ep.stage_gain.get(k))}"
                         f" · 이후 40거래일 {_pct(ep.stage_after.get(k))}")
    lines.append(f"  저점 전 헛신호(1단계 이상): {len(ep.false_starts)}회"
                 + (f" ({', '.join(_d(d) for d in ep.false_starts[:4])})" if ep.false_starts else ""))
    if ep.whipsaws:
        lines.append(f"  저점 후 1단계→다시 하락 추세: {ep.whipsaws}회")
    lines.append(f"  저점 → 분석 마지막 날({_d(ep.timeline.index[-1])}): {_pct(ep.end_gain)}")
    return "\n".join(lines)


def to_markdown(ep: Episode) -> str:
    """앱 화면용 (모바일에서 줄바꿈되도록 마크다운 목록)."""
    if ep.error:
        return f"⚠️ {ep.error}"
    lines = [f"- **실제 저점**: {_d(ep.low_date)} · 종가 {ep.low_close:,.2f}",
             f"- **저점 신호 {MARK[ep.bottom_verdict]} {ep.bottom_verdict}**: 최고 {ep.bottom_peak * 100:.0f}% "
             f"({_d(ep.bottom_peak_date)}, {_rel(ep, ep.bottom_peak_date)})"
             + (f" · 50% 첫 도달 {_d(ep.bottom_first)} ({_rel(ep, ep.bottom_first)})" if ep.bottom_first else ""),
             f"  - 켜진 항목: {', '.join(ep.bottom_hits) or '없음'}",
             f"- **저점 신호가 가장 많이 켜진 날**: {_most_text(ep)}",
             f"  - 켜진 항목: {', '.join(ep.most_hits) or '없음'}",
             f"- **저점 확인(잠정)**: {_confirm_text(ep)}",
             f"- **신호 겹침(2개 이상)**: {_overlap_text(ep)}",
             f"- **추가 하락 범위**: {_range_text(ep)}",
             f"- **상승 신호 {MARK[ep.up_verdict]} {ep.up_verdict}**"]
    for k in (1, 2, 3):
        d = ep.stage_dates.get(k)
        if d is None:
            lines.append(f"  - {k}단계: 분석 기간 안에 없음")
        else:
            lines.append(f"  - {k}단계: {_d(d)} ({_rel(ep, d)}) · 저점 대비 {_pct(ep.stage_gain.get(k))}"
                         f" · 이후 40거래일 {_pct(ep.stage_after.get(k))}")
    lines.append(f"- 저점 전 헛신호(1단계 이상): {len(ep.false_starts)}회"
                 + (f" ({', '.join(_d(d) for d in ep.false_starts[:4])})" if ep.false_starts else ""))
    if ep.whipsaws:
        lines.append(f"- 저점 후 1단계 → 다시 하락 추세: {ep.whipsaws}회")
    lines.append(f"- 저점 → 분석 마지막 날({_d(ep.timeline.index[-1])}): {_pct(ep.end_gain)}")
    return "\n".join(lines)


CRITERIA = """
- **저점 신호 ✅ 부합**: 실제 저점 10거래일 전 ~ 5거래일 후 사이에 저점 신호 점수가 50% 이상
  (앱의 '저점 구간 후보')인 날이 있음 · **△ 부분 부합**: 최고 35~50% · **❌ 불일치**: 35% 미만
- **상승 신호 ✅ 부합**: 저점 이후 2단계(상승 전환 확인)에 도달했고 그 뒤 40거래일 수익률이 플러스 ·
  **△ 부분 부합**: 1단계까지만 도달했거나 2단계 뒤 40거래일 수익률이 마이너스 ·
  **❌ 불일치**: 저점 후 90거래일 안에 1단계도 없음
- **1·2·3단계 칸**: 저점 후 몇 거래일 만에, 저점 대비 몇 % 오른 시점에 처음 나왔는지
- **저점 전 헛신호**: 실제 저점 전 40거래일 안에 1단계 이상 판단이 나왔다가 가격이 더 내려간 횟수
- **저점 신호 최다일**: 분석 기간(저점 40거래일 전 ~ 90거래일 후) 중 저점 신호 8개 가운데 가장 많이 켜진 날.
  개수가 같으면 가중 점수가 높은 날, 그래도 같으면 먼저 온 날
- **저점 확인(잠정)**: 저점 신호 구간 안의 최저 종가가 2거래일 동안 깨지지 않고, 최근 10일 VIX 최고가
  30 이상이었다면 VIX 가 그 고점보다 15% 이상 내려온 날. 칸에는 실제 저점 뒤 첫 확인이 몇 거래일 뒤였는지와
  그날 종가가 실제 저점보다 몇 % 위였는지. '조기'는 저점 전에 확인됐다가 저점이 깨지며 무효가 된 횟수
- **추가 하락 범위**: 저점 신호가 50%를 처음 넘은 날 종가에서 하루 평균 진폭(ATR, 가격 대비 %)의
  1.4배(과거 중앙값) · 3.1배(과거 80%)만큼 내린 가격
- **신호 겹침**: 심리(VIX 30↑) · 차트(최근 10일 RSI 다이버전스 또는 쌍바닥) · 과매도(최근 10일 20일선
  이격도 90 이하) 중 2개 이상이 처음 겹친 날 (실제 저점 10일 전 ~ 30일 후)과 그 구간 최대 겹침 수
- **판단(1·2·3단계)**: 1단계 이상이 걸린 판단 변경은 이틀 연속일 때만 반영 (앱과 같음)
- 한국 종목은 미국 VIX 를 하루 늦춰 씁니다 (미국 장은 한국 장이 끝난 뒤 열림)
- 매일 '그날까지의 데이터만'(최근 3년) 써서 다시 계산하므로 미래 정보를 쓰지 않습니다.
"""


def main(argv: list[str] | None = None) -> int:
    from .data import DataError, YahooSource, default_benchmark, fetch

    ap = argparse.ArgumentParser(prog="python -m stockscan.backtest",
                                 description="저점 구간에서 저점 신호·상승 신호가 맞았는지 백테스트")
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--dates", nargs="+", required=True, help="저점 근처 날짜 (YYYY-MM-DD)")
    ap.add_argument("--csv", help="일별 결과를 저장할 CSV 경로")
    args = ap.parse_args(argv)

    src = YahooSource()
    period = period_for(args.dates)
    vix = src.history("^VIX", period=period)["Close"]
    eps: list[Episode] = []
    for sym in args.symbols:
        try:
            ticker, df = fetch(sym, src, period=period)
        except DataError as e:
            print(f"[오류] {e}", file=sys.stderr)
            continue
        bench_df = src.history(default_benchmark(ticker), period=period)
        bench = bench_df["Close"] if len(bench_df) else None
        for d in args.dates:
            ep = evaluate(df, d, ticker=ticker, name=sym, bench=bench, vix=vix)
            eps.append(ep)
            print(to_text(ep), end="\n\n", flush=True)
    if eps:
        print(pd.DataFrame([summary_row(e) for e in eps]).to_string(index=False))
    if args.csv and eps:
        frames = [e.timeline.drop(columns="bottom_hits").assign(ticker=e.ticker, episode=e.label)
                  for e in eps if not e.timeline.empty]
        pd.concat(frames).to_csv(args.csv)
    return 0 if eps else 1


if __name__ == "__main__":
    sys.exit(main())
