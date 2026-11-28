"""저점 구간 백테스트 (walk-forward).

실제 저점 앞뒤의 매 거래일마다 '그날까지의 데이터만' 써서 analyze() 를 돌려,
저점 신호와 상승 전환 단계가 언제 나왔는지, 실제 저점·이후 흐름과 맞았는지 평가한다.
미래 데이터를 쓰지 않도록 매일 데이터를 잘라서 처음부터 다시 계산한다
(스윙 고점·저점은 오른쪽 봉이 지나야 확정되므로 잘라서 계산해야 실제와 같다).

명령줄:
    python -m stockscan.backtest QQQ SOXX SOXL 069500 000660 --dates 2025-04-07 2026-07-27
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .signals import analyze

LOOKBACK_BARS = 750  # 매일 최근 3년(앱 기본 기간)만 써서 앱과 같은 조건으로 계산
SEARCH = 15  # 입력한 날짜 ±15거래일 안에서 실제 저점(최저 종가)을 찾음
PRE, POST = 40, 90  # 저점 전 40거래일 ~ 저점 후 90거래일을 매일 분석
BOTTOM_TH = 0.5  # 저점 신호 점수 50% 이상 = 앱의 '저점 구간 후보' 기준
NEAR_PRE, NEAR_POST = 10, 5  # 저점 10거래일 전 ~ 5거래일 후 안에 나오면 '저점에서 나온 신호'
RANK = {"downtrend": 0, "mixed": 0, "bottoming": 1, "stage1": 2, "stage2": 3, "stage3": 4}
STAGE_RANK = {1: 2, 2: 3, 3: 4}  # 1단계 이상 = rank 2 이상


def _sc(a, g: str) -> float:
    v = a.scores[g].score
    return 0.0 if v is None or math.isnan(v) else float(v)


def walk_forward(df: pd.DataFrame, start, end, bench: pd.Series | None = None,
                 vix: pd.Series | None = None, ticker: str = "",
                 min_history: int = 260, lookback: int | None = LOOKBACK_BARS) -> pd.DataFrame:
    """start~end 의 각 거래일에 그날까지의 데이터로 analyze() 한 결과 표.

    lookback: 매일 쓰는 최근 봉 수. None 이면 그날까지의 데이터를 전부 쓴다
              (분석 화면과 같은 데이터로 계산할 때).
    """
    idx = df.index
    rows = []
    for p in np.flatnonzero((idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))):
        if p + 1 < min_history:
            continue
        d = idx[p]
        sub = df.iloc[: p + 1] if lookback is None else df.iloc[max(0, p + 1 - lookback): p + 1]
        b = bench.loc[:d] if bench is not None else None
        v = vix.loc[:d] if vix is not None else None
        a = analyze(sub, ticker=ticker, bench=b, vix=v)
        rows.append({
            "date": d, "close": a.last_close,
            "bottom": _sc(a, "bottom"), "s1": _sc(a, "stage1"),
            "s2": _sc(a, "stage2"), "s3": _sc(a, "stage3"),
            "verdict": a.verdict_code, "verdict_text": a.verdict,
            "rank": RANK.get(a.verdict_code, 0), "weinstein": a.weinstein[0],
            "bottom_hits": [c.label for c in a.group_checks("bottom") if c.passed],
            "bottom_n": a.scores["bottom"].passed, "bottom_total": a.scores["bottom"].total,
        })
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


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
    tl = walk_forward(df, start, end, bench=bench, vix=vix, ticker=ticker)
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


def summary_row(ep: Episode) -> dict:
    row = {"종목": ep.name or ep.ticker, "구간": ep.label, "실제 저점": _d(ep.low_date)}
    if ep.error:
        row["저점 신호"] = row["상승 신호"] = f"⚠️ {ep.error}"
        return row
    row["저점 신호"] = f"{MARK[ep.bottom_verdict]} {ep.bottom_verdict} (최고 {ep.bottom_peak * 100:.0f}%)"
    row["저점 신호 최다일"] = (f"{ep.most_date:%Y-%m-%d} · {ep.most_n}/{ep.most_total}개 · {_rel(ep, ep.most_date)}"
                          if ep.most_date is not None else "-")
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
    vix = src.history("^VIX", period="5y")["Close"]
    eps: list[Episode] = []
    for sym in args.symbols:
        try:
            ticker, df = fetch(sym, src, period="5y")
        except DataError as e:
            print(f"[오류] {e}", file=sys.stderr)
            continue
        bench_df = src.history(default_benchmark(ticker), period="5y")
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
