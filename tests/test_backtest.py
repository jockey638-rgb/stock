import numpy as np
import pandas as pd
import pytest

from stockscan import backtest as bt
from helpers import from_returns, uptrend


def v_shape(seed: int = 11):
    """긴 상승 → 급락(거래량·VIX 급증) → V자 반등. (일봉, VIX, 비교지수, 저점 위치)"""
    rets = np.r_[np.full(500, 0.0007), np.full(30, -0.002), np.full(10, -0.022),
                 np.full(4, 0.01), np.full(3, -0.015), np.full(80, 0.0045), np.full(40, 0.001)]
    df = from_returns(rets, seed=seed, noise=0.009)
    df.iloc[530:548, df.columns.get_loc("Volume")] *= 2.5
    lp = int(df["Close"].iloc[530:560].values.argmin()) + 530
    df.iloc[lp, df.columns.get_loc("Low")] = df["Close"].iloc[lp] * 0.95
    vix = pd.Series(16.0, index=df.index)
    vix.iloc[525:lp + 8] = 38.0
    bench = from_returns(np.full(len(df), 0.0004), seed=3, noise=0.007)["Close"]
    return df, vix, bench, lp


def test_walk_forward_has_no_lookahead():
    df, vix, bench, lp = v_shape()
    start, cut = df.index[lp - 20], df.index[lp + 10]
    short = bt.walk_forward(df.loc[:cut], start, cut, bench=bench, vix=vix)
    full = bt.walk_forward(df, start, cut, bench=bench, vix=vix)
    cols = ["close", "bottom", "s1", "s2", "s3", "verdict", "rank"]
    pd.testing.assert_frame_equal(short[cols], full[cols])  # 뒤에 데이터가 더 있어도 결과가 같아야 함


def test_find_low_picks_lowest_close_near_target():
    df, _, _, lp = v_shape()
    assert bt.find_low(df, df.index[lp + 5]) == df.index[lp]
    assert bt.find_low(df, df.index[lp - 12]) == df.index[lp]


def test_v_shape_signals_match():
    df, vix, bench, lp = v_shape()
    ep = bt.evaluate(df, df.index[lp + 3], ticker="TEST", name="합성", bench=bench, vix=vix)
    assert not ep.error
    assert ep.low_date == df.index[lp]
    assert ep.bottom_verdict == "부합" and ep.bottom_peak >= 0.5
    assert -bt.NEAR_PRE <= ep.tdays(ep.bottom_first) <= bt.NEAR_POST
    assert ep.up_verdict == "부합"
    d1, d2, d3 = (ep.stage_dates[k] for k in (1, 2, 3))
    assert d1 is not None and d2 is not None and d3 is not None
    assert ep.low_date < d1 <= d2 <= d3  # 단계 순서
    assert 0 < ep.stage_gain[1] <= ep.stage_gain[2] <= ep.stage_gain[3]
    assert ep.end_gain > 0.3


def test_crash_without_recovery_is_not_an_uptrend():
    rets = np.r_[np.full(500, 0.0007), np.full(15, -0.02), np.full(100, -0.003)]
    df = from_returns(rets, seed=5, noise=0.006)
    ep = bt.evaluate(df, df.index[514])
    assert ep.up_verdict in ("불일치", "부분 부합")
    assert ep.stage_dates.get(3) is None


def test_date_outside_data_reports_error():
    df, _, _, _ = v_shape()
    for d in (df.index[-1] + pd.Timedelta(days=60), df.index[0] - pd.Timedelta(days=30)):
        ep = bt.evaluate(df, d)
        assert "데이터 범위" in ep.error and ep.low_date is None


def test_short_history_reports_error():
    df = uptrend(n=200)
    ep = bt.evaluate(df, df.index[150])
    assert ep.error


def test_reports_render():
    df, vix, bench, lp = v_shape()
    ep = bt.evaluate(df, df.index[lp], ticker="TEST", name="합성", bench=bench, vix=vix)
    row = bt.summary_row(ep)
    assert row["저점 신호"].startswith("✅") and row["상승 신호"].startswith("✅")
    assert row["1단계"].startswith("+")
    text, md = bt.to_text(ep), bt.to_markdown(ep)
    assert "실제 저점" in text and "1단계" in text
    assert md.startswith("- **실제 저점**") and "  - 1단계" in md


def test_cli(monkeypatch, capsys, tmp_path):
    from stockscan.data import YahooSource

    df, vix, bench, lp = v_shape()

    def history(self, symbol, period="3y"):
        if symbol == "^VIX":
            return pd.DataFrame({"Open": vix, "High": vix, "Low": vix, "Close": vix, "Volume": 0.0})
        if symbol == "^GSPC":
            return pd.DataFrame({"Open": bench, "High": bench, "Low": bench, "Close": bench,
                                 "Volume": 0.0})
        return df if symbol == "TEST" else pd.DataFrame()

    monkeypatch.setattr(YahooSource, "history", history)
    out_csv = tmp_path / "bt.csv"
    assert bt.main(["TEST", "--dates", f"{df.index[lp]:%Y-%m-%d}", "--csv", str(out_csv)]) == 0
    out = capsys.readouterr().out
    assert "✅ 부합" in out and "저점 신호" in out
    saved = pd.read_csv(out_csv)
    assert {"bottom", "rank", "ticker", "episode"} <= set(saved.columns)


def test_most_bottom_day_is_recorded():
    df, vix, bench, lp = v_shape()
    ep = bt.evaluate(df, df.index[lp], ticker="TEST", name="합성", bench=bench, vix=vix)
    tl = ep.timeline
    assert ep.most_n == int(tl["bottom_n"].max()) and ep.most_n >= 4
    assert tl.loc[ep.most_date, "bottom_n"] == ep.most_n
    assert ep.most_ties == int((tl["bottom_n"] == ep.most_n).sum())
    # 같은 개수 중에서는 점수가 가장 높은 날
    same = tl[tl["bottom_n"] == ep.most_n]
    assert tl.loc[ep.most_date, "bottom"] == same["bottom"].max()
    assert "저점 신호 최다일" in bt.summary_row(ep)
    assert "가장 많이 켜진 날" in bt.to_markdown(ep) and "가장 많이 켜진 날" in bt.to_text(ep)
    top = bt.most_bottom_days(tl, top=3)
    assert len(top) == 3 and list(top["bottom_n"]) == sorted(top["bottom_n"], reverse=True)


def test_walk_forward_full_lookback_matches_current_analysis():
    from stockscan.signals import analyze

    df, vix, bench, lp = v_shape()
    df = df.iloc[: lp + 30]
    tl = bt.walk_forward(df, df.index[-10], df.index[-1], bench=bench, vix=vix,
                         min_history=60, lookback=None)
    a = analyze(df, bench=bench.loc[:df.index[-1]], vix=vix.loc[:df.index[-1]])
    assert len(tl) == 10
    assert tl["bottom"].iloc[-1] == a.scores["bottom"].score
    assert tl["bottom_n"].iloc[-1] == a.scores["bottom"].passed
