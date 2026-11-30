import json

import numpy as np
import pandas as pd
import pytest

from stockscan import analyze
from stockscan import indicators as ind
from stockscan.report import to_json, to_text
from stockscan.signals import weinstein_stage
from helpers import alternating, downtrend, from_returns, uptrend


def check(a, key):
    return next(c for c in a.checks if c.key == key)


def test_uptrend_is_stage3():
    a = analyze(uptrend(), ticker="UP")
    assert a.verdict_code == "stage3"
    assert a.weinstein[0] == 2
    assert check(a, "ma200_up").passed
    assert check(a, "golden_cross").passed
    assert a.scores["bottom"].score < 0.3


def test_downtrend_is_not_uptrend():
    a = analyze(downtrend(), ticker="DOWN")
    assert a.verdict_code in ("downtrend", "bottoming")
    assert a.weinstein[0] == 4
    assert not check(a, "ma200_up").passed
    assert not check(a, "golden_cross").passed
    assert a.scores["stage3"].score < 0.3


def test_short_history_rejected():
    with pytest.raises(ValueError):
        analyze(uptrend(n=40))


def test_missing_long_history_is_marked_unknown():
    a = analyze(uptrend(n=120))  # 200일선 계산 불가
    assert check(a, "ma200_up").passed is None
    assert check(a, "disparity").passed is None
    # 판단 불가 항목은 점수 분모에서 빠짐
    s3 = a.scores["stage3"]
    assert s3.total == sum(1 for c in a.group_checks("stage3") if c.passed is not None)


def test_capitulation_detected():
    df = from_returns(np.r_[alternating(200, 0.006, 0.005), np.full(60, -0.012),
                            alternating(10, 0.004, 0.004)])
    spike = df.index[-8]
    # 투매일: 신저가로 크게 밀렸다가 위쪽에서 마감, 거래량 4배
    prev_low = df["Low"].iloc[-70:-8].min()
    df.loc[spike, "Low"] = prev_low * 0.93
    df.loc[spike, "High"] = df.loc[spike, "Close"] * 1.01
    df.loc[spike, "Volume"] *= 4
    a = analyze(df)
    c = check(a, "capitulation")
    assert c.passed, c.detail
    assert spike.strftime("%Y-%m-%d") in c.detail


def test_bullish_divergence():
    rets = np.r_[
        alternating(200, 0.005, 0.005),   # 횡보
        np.full(10, -0.03),               # 급락 → 저점1 (RSI 매우 낮음)
        np.full(8, 0.02),                 # 반등
        alternating(100, 0.004, 0.008),   # 완만한 하락 → 저점2 (가격은 더 낮지만 RSI 는 높음)
        np.full(6, 0.01),                 # 반등 (피벗 확정)
    ]
    a = analyze(from_returns(rets))
    c = check(a, "divergence")
    assert c.passed, c.detail
    assert "RSI" in c.detail


def test_higher_low_breakout_with_volume():
    rets = np.r_[
        alternating(200, 0.005, 0.004),
        np.full(20, -0.012),   # 저점1
        np.full(15, 0.01),     # 고점
        np.full(8, -0.008),    # 저점2 (저점1 보다 높음)
        np.full(25, 0.009),    # 고점 돌파
    ]
    df = from_returns(rets)
    hp = len(rets) - 33  # 고점 위치
    peak = df["High"].iloc[hp]
    first_break = df.index[(df["Close"] > peak) & (np.arange(len(df)) > hp)][0]
    df.loc[first_break, "Volume"] *= 3
    a = analyze(df)
    assert check(a, "higher_low").passed, check(a, "higher_low").detail
    assert check(a, "breakout").passed, check(a, "breakout").detail
    assert check(a, "breakout_vol").passed, check(a, "breakout_vol").detail
    assert a.verdict_code in ("stage2", "stage3")
    assert a.invalidation is not None and a.invalidation[0] < a.last_close


def test_downtrend_line_break():
    rets = np.r_[alternating(150, 0.005, 0.004), np.full(15, 0.01), np.full(20, -0.01),
                 np.full(10, 0.008), np.full(20, -0.01), np.full(12, 0.015)]
    a = analyze(from_returns(rets))
    c = check(a, "trendline")
    assert c.passed, c.detail
    assert "연장선" in c.detail


def test_vix_and_relative_strength():
    df = from_returns(np.full(600, 0.0015), seed=3, noise=0.002)
    bench = from_returns(np.full(len(df), 0.0003), seed=9)["Close"]
    vix = pd.Series(np.r_[np.full(len(df) - 5, 18.0), np.full(5, 35.0)], index=df.index)
    a = analyze(df, ticker="UP", bench=bench, vix=vix, bench_name="BENCH")
    assert check(a, "vix").passed
    assert check(a, "rel_strength").passed
    assert "시장(BENCH)" in a.context and "VIX" in a.context
    assert check(analyze(df), "vix").passed is None


def test_weinstein_stages():
    def weekly(rets):
        return ind.to_weekly(from_returns(np.repeat(rets, 5)))

    assert weinstein_stage(weekly(np.full(80, 0.004)))[0] == 2
    assert weinstein_stage(weekly(np.full(80, -0.004)))[0] == 4
    # 오래 하락 후 30주선이 평평해지고 주가가 그 위로 → 1단계
    base = np.r_[np.full(40, -0.004), alternating(30, 0.002, 0.002), np.full(4, 0.004)]
    assert weinstein_stage(weekly(base))[0] in (1, 2)
    assert weinstein_stage(weekly(np.full(20, 0.004)))[0] is None


def test_reports_render():
    a = analyze(uptrend(), ticker="UP")
    text = to_text(a)
    assert "종합 판단" in text and "투자 조언이 아닙니다" in text
    data = json.loads(to_json([a]))
    assert data[0]["ticker"] == "UP"
    assert {c["group"] for c in data[0]["checks"]} == {"bottom", "stage1", "stage2", "stage3"}
    assert all(c["passed"] in (True, False, None) for c in data[0]["checks"])


# ───────── 20·60일선 탈환 · 이탈 ─────────

def test_ma_status_reclaim_and_states():
    from stockscan.signals import build_frame, ma_status
    # 오래 하락(20일선 아래) → 최근 3일 급반등으로 20일선 위
    rets = np.r_[np.full(150, 0.001), np.full(40, -0.006), np.full(3, 0.03)]
    f = build_frame(from_returns(rets, seed=0))
    s = ma_status(f, 20)
    assert s.state == "탈환" and 1 <= s.days <= 3 and s.gap > 0
    assert s.cross_date == f.index[-s.days]
    assert s.short == f"20일선 탈환({s.days}일)" and "올라섬" in s.text and "탈환" in s.text
    # 계속 하락 → 아래
    down = build_frame(from_returns(np.r_[np.full(150, 0.001), np.full(60, -0.006)], seed=0))
    d = ma_status(down, 20)
    assert d.state == "아래" and d.gap < 0 and d.rising is False and d.short == "20일선 아래"
    # 오래 상승 → 위
    up = build_frame(from_returns(np.full(200, 0.004), seed=0))
    u = ma_status(up, 60)
    assert u.state == "위" and u.rising is True
    # 최근 위에서 아래로 → 이탈
    dn = build_frame(from_returns(np.r_[np.full(150, 0.003), np.full(4, -0.03)], seed=0))
    assert ma_status(dn, 20).state == "이탈"


def test_analyze_has_ma_context_and_summary():
    from stockscan.report import summary_row
    a = analyze(uptrend())
    assert set(a.ma) == {20, 60}
    assert "20일선" in a.context and "60일선" in a.context
    assert summary_row(a)["이평선"].startswith("20일선 ")
