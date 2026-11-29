"""저점 구간 추적(시차·가격 보정), 판단 2일 확인, 한국 VIX 정렬, 과거 저점 점수 계산."""

import numpy as np
import pandas as pd
import pytest

from stockscan import indicators as ind
from stockscan import signals as S
from stockscan import timing as T
from helpers import from_returns


def crash_df(seed=4):
    """300일 완만한 상승 → 40일 급락 → 60일 반등 + 급락 때 치솟는 VIX."""
    rets = np.r_[np.full(300, 0.001), np.full(40, -0.012), np.full(60, 0.006)]
    df = from_returns(rets, seed=seed, noise=0.012)
    vix = pd.Series(np.r_[np.full(300, 18.0), np.linspace(18, 45, 40), np.linspace(45, 20, 60)],
                    index=df.index)
    return df, vix


# ───────── 한국 VIX 하루 늦춤 ─────────

def test_align_vix_lags_korea_only():
    idx = pd.bdate_range("2025-04-01", periods=5)
    vix = pd.Series([20, 22, 31, 45, 40.0], index=idx)
    us = S.align_vix(vix, "QQQ", idx[3])
    kr = S.align_vix(vix, "005930.KS", idx[3])
    assert us.iloc[-1] == 45 and us.index[-1] == idx[3]
    assert kr.iloc[-1] == 31  # 한국 4/4 장에서는 미국 4/3 종가까지만 알 수 있음
    assert S.align_vix(None, "005930.KS") is None


def test_korean_vix_item_ignores_same_day_us_close():
    df, _ = crash_df()
    df = df.iloc[:330]
    vix = pd.Series(18.0, index=df.index)
    vix.iloc[-1] = 45.0  # 마지막 날에만 VIX 급등
    vix_item = lambda a: next(c for c in a.checks if c.key == "vix").passed
    assert vix_item(S.analyze(df, ticker="QQQ", vix=vix)) is True
    assert vix_item(S.analyze(df, ticker="005930.KS", vix=vix)) is False


# ───────── 과거 날짜 저점 점수 (빠른 계산) ─────────

def test_weekly_upto_matches_to_weekly():
    df, _ = crash_df()
    wk = ind.to_weekly(df)
    for p in range(250, len(df), 7):
        a, b = ind.to_weekly(df.iloc[: p + 1]), S.weekly_upto(df, wk, p)
        assert a.index.equals(b.index) and np.allclose(a.values, b.values, equal_nan=True)


@pytest.mark.parametrize("ticker", ["TEST", "005930.KS"])
def test_bottom_history_matches_daily_analyze(ticker):
    df, vix = crash_df()
    df, vix = df.iloc[:360], vix.iloc[:360]  # 급락(300~340일)이 최근 50일 안에 들어오게
    h = S.bottom_history(S.build_frame(df), df, ticker, vix, days=50)
    assert len(h) == 50 and h.index[-1] == df.index[-1]
    for p in range(len(df) - 50, len(df), 3):
        a = S.analyze(df.iloc[: p + 1], ticker=ticker, vix=vix.loc[: df.index[p]])
        assert h.loc[df.index[p], "bottom"] == pytest.approx(a.scores["bottom"].score)
        assert h.loc[df.index[p], "bottom_n"] == a.scores["bottom"].passed
    assert (h["bottom"] >= 0.5).any()  # 급락 구간에서 저점 신호가 켜짐


# ───────── 저점 구간 추적 ─────────

def hist(closes, scores, atr_pct=0.02):
    idx = pd.bdate_range("2025-03-03", periods=len(closes))
    return pd.DataFrame({"close": closes, "bottom": scores, "atr_pct": atr_pct}, index=idx)


def test_watch_confirms_after_two_days_without_new_low_and_resets_on_break():
    h = hist([100, 95, 90, 92, 93, 94, 89, 91, 92, 93],
             [.6, .6, .6, .5, .4, .4, .4, .4, .4, .4])
    w = T.watch_series(h)
    assert w[0].start == h.index[0] and w[0].range_mid == pytest.approx(100 * (1 - 1.4 * 0.02))
    assert w[0].range_high == pytest.approx(100 * (1 - 3.1 * 0.02))
    huge = T.watch_series(hist([100, 90], [.6, .6], atr_pct=0.5))[0]
    assert huge.range_high == pytest.approx(10.0)  # 아무리 변동성이 커도 −90% 까지만
    assert [x.confirmed for x in w[:5]] == [False, False, False, False, True]  # 저점 2일 뒤
    assert w[4].low_close == 90 and w[4].confirm_date == h.index[4] and w[4].days_held == 2
    assert not w[6].confirmed and w[6].breaks == 1 and w[6].low_close == 89  # 저점 깨짐 → 취소
    assert w[8].confirmed and w[8].confirm_date == h.index[8]  # 새 저점 2일 뒤 다시 확인


def test_watch_needs_vix_to_cool_after_panic():
    h = hist([100, 95, 90, 92, 93, 94, 95], [.6, .6, .6, .5, .5, .5, .5])
    vix = pd.Series([30, 38, 40, 39, 38, 33, 30.0], index=h.index)
    w = T.watch_series(h, vix)
    assert w[4].vix_needed and not w[4].confirmed  # 2일 지났지만 VIX 38 > 40×0.85
    assert w[5].confirmed and w[5].confirm_date == h.index[5]  # VIX 33 ≤ 34


def test_watch_ends_twenty_days_after_last_signal():
    h = hist(list(np.linspace(100, 120, 30)), [.6] + [.2] * 29)
    w = T.watch_series(h)
    assert w[20] is not None and w[21] is None
    assert T.watch_series(hist([100, 101], [.1, .2])) == [None, None]


def test_apply_watch_sets_verdict_and_notes():
    h = hist([100, 95, 90, 92, 93], [.6, .6, .6, .5, .5])
    w = T.watch_series(h)
    code, text, notes = T.apply_watch("bottoming", "저점 구간 후보", ["추세 전환은 아직 확인되지 않음"], w[2])
    assert code == "bottoming" and any("추가 하락 범위" in n for n in notes)
    assert any("저점 확인 대기" in n for n in notes)
    code, text, notes = T.apply_watch("downtrend", "하락 추세", [], w[4])
    assert code == "bottom_confirmed" and text == "저점 확인 (잠정)"
    assert any("이탈" in n or "무효" in n for n in notes)
    assert T.apply_watch("stage1", "상승 전환 초기 (1단계)", [], w[4])[0] == "stage1"  # 1단계 이상은 그대로


# ───────── 판단 2일 확인 ─────────

def test_finalize_holds_stage_changes_for_two_days():
    seq = ["mixed", "stage1", "mixed", "stage1", "stage1", "mixed", "bottoming", "stage2", "stage2"]
    out = T.finalize([(c, c, []) for c in seq])
    assert [c for c, *_ in out] == ["mixed", "mixed", "mixed", "mixed", "stage1", "stage1",
                                    "bottoming", "bottoming", "stage2"]
    held = [h for *_, h in out]
    assert held == [False, True, False, True, False, True, False, True, False]
    assert out[1][2][0].startswith("오늘 지표만 보면 'stage1'")


def test_finalize_moves_freely_below_stage1():
    seq = ["downtrend", "bottoming", "bottom_confirmed", "mixed"]
    assert [c for c, *_ in T.finalize([(c, c, []) for c in seq])] == seq


# ───────── 전체 분석 ─────────

def test_analyze_full_during_crash_tracks_bottom():
    df, vix = crash_df()
    df, vix = df.iloc[:345], vix.iloc[:345]  # 급락 직후
    a = T.analyze_full(df, ticker="TEST", vix=vix)
    assert a.raw_verdict_code and a.watch is not None
    assert "최근 20일 저점 신호 최고" in a.context
    assert a.watch.range_high < a.watch.range_mid < a.watch.start_close
    assert any("추가 하락 범위" in n or "새 저점 없음" in n for n in a.notes)


def test_analyze_full_matches_analyze_outside_episodes():
    df, vix = crash_df()
    df, vix = df.iloc[:290], vix.iloc[:290]  # 상승 구간
    a, b = T.analyze_full(df, ticker="TEST", vix=vix), S.analyze(df, ticker="TEST", vix=vix)
    assert a.watch is None and a.scores == b.scores
    assert a.raw_verdict_code == b.verdict_code


# ───────── 신호 겹침 ─────────

def w_df():
    """상승 → 20% 하락(저점1) → 8% 반등 → 저점1보다 약간 높은 저점2 → 상승. 저점2 위치도 돌려줌."""
    rets = np.r_[np.full(200, 0.001), np.full(20, -0.011), np.full(10, 0.008), np.full(9, -0.007),
                 np.full(30, 0.006)]
    return from_returns(rets, seed=1), 219 + 10 + 9


def test_double_bottom_detected_after_second_low_is_confirmed():
    df, p2 = w_df()
    f = S.build_frame(df)
    found = {k: S.double_bottom_recent(f.iloc[: p2 + k + 1])[0] for k in (3, 4, 13, 14)}
    assert found == {3: False, 4: True, 13: True, 14: False}  # 4봉 뒤 확정, 10일 동안 유지
    assert "사이 반등" in S.double_bottom_recent(f.iloc[: p2 + 5])[1]


def test_v_shape_is_not_a_double_bottom():
    v = from_returns(np.r_[np.full(200, 0.001), np.full(20, -0.011), np.full(40, 0.006)], seed=1)
    f = S.build_frame(v)
    assert not any(S.double_bottom_recent(f.iloc[: t + 1])[0] for t in range(220, 260))


def test_overlap_labels_and_stats():
    ov = T.Overlap(psych=True, chart=True, oversold=False, disp20=0.95, disp20_min=0.93,
                   chart_detail="RSI 다이버전스")
    assert ov.count == 2 and ov.label == "2/3 심리·차트" and ov.strong
    assert "78%" in ov.note() and ov.note().startswith("신호 겹침 2/3")
    weak = T.Overlap(psych=False, chart=True, oversold=True, disp20=0.88, disp20_min=0.86)
    assert not weak.strong and "평소와 비슷" in weak.note()
    one = T.Overlap(psych=True, chart=False, oversold=False, disp20=1.0, disp20_min=1.0)
    assert one.label == "-" and one.note() is None


def test_analyze_full_reports_overlap_in_crash():
    df, vix = crash_df()
    df, vix = df.iloc[:345], vix.iloc[:345]
    a = T.analyze_full(df, ticker="TEST", vix=vix)
    assert a.overlap is not None and a.overlap.psych  # VIX 45
    assert "20일선 이격도" in a.context and "신호 겹침 (심리·차트·과매도)" in a.context
    if a.overlap.count >= 2:
        assert any(n.startswith("신호 겹침") for n in a.notes)
    from stockscan.report import summary_row
    assert summary_row(a)["겹침"] == a.overlap.label


def test_strong_bottom_signal_threshold_and_text():
    assert T.is_strong(0.6) and T.is_strong(0.74) and not T.is_strong(0.58)
    assert not T.is_strong(float("nan")) and not T.is_strong(None)
    assert "82%" in T.STRONG_NOTE and "한국" in T.STRONG_NOTE
    from stockscan.signals import GroupScore
    from stockscan.report import bottom_text

    class A:  # summary 에 필요한 최소 모양
        scores = {"bottom": GroupScore(passed=6, total=8, score=0.64)}
    assert bottom_text(A) == "6/8 · 64% 🔥강함"
    A.scores = {"bottom": GroupScore(passed=5, total=8, score=0.53)}
    assert bottom_text(A) == "5/8 · 53%"
