"""Plotly 차트: 가격(캔들+이동평균) / 거래량 / RSI / MACD 를 x축을 공유하는 4단 패널로 그린다.

색 규칙
- 캔들·거래량·MACD 히스토그램: 한국식 상승=빨강, 하락=파랑 (방향을 나타내는 두 색)
- 이동평균선 20/60/200: 서로 구분되는 3색 (색각이상 검증 통과 팔레트)
- RSI·MACD 선: 본문 글자색 계열 (다른 계열과 혼동되지 않게)
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .signals import Analysis, _price

PALETTE = {
    "light": {
        "up": "#ec4647", "down": "#257de0",
        "ma20": "#f47230", "ma60": "#00b894", "ma200": "#6a4ce2",
        "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
    },
    "dark": {
        "up": "#eb6263", "down": "#338ced",
        "ma20": "#e76624", "ma60": "#00a888", "ma200": "#9887ef",
        "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
    },
}


def _missing_days(idx: pd.DatetimeIndex) -> list[str]:
    """평일인데 거래가 없던 날(휴장일) → x축에서 빼서 캔들 사이 빈칸을 없앤다."""
    all_bdays = pd.bdate_range(idx.min(), idx.max())
    return [d.strftime("%Y-%m-%d") for d in all_bdays.difference(idx)]


def build_figure(a: Analysis, theme: str = "light", show_days: int = 260) -> go.Figure:
    c = PALETTE.get(theme, PALETTE["light"])
    f = a.frame
    up = f["Close"] >= f["Open"]

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.52, 0.13, 0.15, 0.20],
    )

    # ── 1. 가격 ──
    fig.add_trace(go.Candlestick(
        x=f.index, open=f["Open"], high=f["High"], low=f["Low"], close=f["Close"], name="가격",
        increasing=dict(line=dict(color=c["up"], width=1), fillcolor=c["up"]),
        decreasing=dict(line=dict(color=c["down"], width=1), fillcolor=c["down"]),
        showlegend=False,
    ), row=1, col=1)
    for n, label in ((20, "20일선"), (60, "60일선"), (200, "200일선")):
        fig.add_trace(go.Scatter(
            x=f.index, y=f[f"sma{n}"], name=label, mode="lines",
            line=dict(color=c[f"ma{n}"], width=1.6), hovertemplate="%{y:,.2f}",
        ), row=1, col=1)

    # 판단에 쓴 최근 스윙 고점·저점 표시
    for kind, symbol, pos in (("lows", "triangle-up", "bottom center"),
                              ("highs", "triangle-down", "top center")):
        pts = a.swings.get(kind, [])
        if pts:
            fig.add_trace(go.Scatter(
                x=[d for d, _ in pts], y=[v for _, v in pts], mode="markers",
                name="스윙 저점" if kind == "lows" else "스윙 고점",
                marker=dict(symbol=symbol, size=10, color=c["ink2"],
                            line=dict(width=2, color="rgba(0,0,0,0)")),
                hovertemplate="%{y:,.2f}", showlegend=False,
            ), row=1, col=1)

    if a.invalidation:
        v, _ = a.invalidation
        fig.add_hline(y=v, line=dict(color=c["ink2"], width=1, dash="dash"), row=1, col=1,
                      annotation_text=f"무효화 기준 {_price(v)}", annotation_position="bottom left",
                      annotation_font=dict(color=c["ink2"], size=11))

    # ── 2. 거래량 ──
    fig.add_trace(go.Bar(
        x=f.index, y=f["Volume"], name="거래량", showlegend=False,
        marker=dict(color=[c["up"] if u else c["down"] for u in up], opacity=0.55, line=dict(width=0)),
        hovertemplate="%{y:,.0f}",
    ), row=2, col=1)

    # ── 3. RSI ──
    fig.add_trace(go.Scatter(
        x=f.index, y=f["rsi"], name="RSI(14)", mode="lines", showlegend=False,
        line=dict(color=c["ink"], width=1.5), hovertemplate="%{y:.1f}",
    ), row=3, col=1)
    for lvl in (30, 50, 70):
        fig.add_hline(y=lvl, line=dict(color=c["axis"] if lvl != 50 else c["grid"], width=1), row=3, col=1)

    # ── 4. MACD ──
    hist = f["hist"]
    fig.add_trace(go.Bar(
        x=f.index, y=hist, name="히스토그램", showlegend=False,
        marker=dict(color=[c["up"] if (h or 0) >= 0 else c["down"] for h in hist.fillna(0)],
                    opacity=0.5, line=dict(width=0)),
        hovertemplate="%{y:.2f}",
    ), row=4, col=1)
    fig.add_trace(go.Scatter(x=f.index, y=f["macd"], name="MACD", mode="lines",
                             line=dict(color=c["ink"], width=1.5), hovertemplate="%{y:.2f}"), row=4, col=1)
    fig.add_trace(go.Scatter(x=f.index, y=f["signal"], name="시그널", mode="lines",
                             line=dict(color=c["ink2"], width=1.5), hovertemplate="%{y:.2f}"), row=4, col=1)
    fig.add_hline(y=0, line=dict(color=c["axis"], width=1), row=4, col=1)

    # ── 레이아웃 ──
    start = f.index[max(0, len(f) - show_days)]
    view = f.loc[start:]
    lo, hi = float(view["Low"].min()), float(view["High"].max())
    pad = (hi - lo) * 0.06

    fig.update_layout(
        height=760, margin=dict(l=8, r=8, t=36, b=8),
        hovermode="x unified", dragmode="pan",
        legend=dict(orientation="h", yanchor="bottom", y=1.005, xanchor="left", x=0,
                    font=dict(color=c["ink2"])),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.15, xaxis_rangeslider_visible=False,
    )
    breaks = [dict(bounds=["sat", "mon"]), dict(values=_missing_days(f.index))]
    fig.update_xaxes(range=[start, f.index[-1] + pd.Timedelta(days=2)], rangebreaks=breaks,
                     showgrid=False, linecolor=c["axis"], tickfont=dict(color=c["ink2"]),
                     showspikes=True, spikemode="across", spikethickness=1, spikecolor=c["ink2"],
                     spikedash="solid")
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False, tickfont=dict(color=c["ink2"]),
                     title_font=dict(color=c["ink2"], size=11))
    fig.update_yaxes(title_text="가격", range=[lo - pad, hi + pad],
                     tickformat=",.0f" if hi >= 100 else ",.2f", row=1, col=1)
    vmax = float(view["Volume"].max()) or 1.0
    fig.update_yaxes(title_text="거래량", showgrid=False, range=[0, vmax * 1.1], row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], tickvals=[30, 50, 70], row=3, col=1)
    m = view[["macd", "signal", "hist"]].stack().dropna()
    if len(m):
        mpad = (float(m.max()) - float(m.min())) * 0.08 or 1.0
        fig.update_yaxes(range=[float(m.min()) - mpad, float(m.max()) + mpad], row=4, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    return fig


STAGE_TICKS = ["하락·혼조", "저점 후보", "1단계", "2단계", "3단계"]


def build_backtest_figure(ep, theme: str = "light") -> go.Figure:
    """백테스트 한 구간: 종가(실제 저점·신호 표시) / 저점 신호 점수 / 판단 단계."""
    c = PALETTE.get(theme, PALETTE["light"])
    tl = ep.timeline
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.56, 0.2, 0.24])
    fig.add_trace(go.Scatter(x=tl.index, y=tl["close"], mode="lines", name="종가",
                             line=dict(color=c["ink"], width=1.6), hovertemplate="%{y:,.2f}",
                             showlegend=False), row=1, col=1)

    def mark(d, text, color, symbol, pos):
        if d is None or d not in tl.index:
            return
        fig.add_trace(go.Scatter(
            x=[d], y=[tl.loc[d, "close"]], mode="markers+text", text=[text], textposition=pos,
            textfont=dict(color=c["ink2"], size=11), name=text, showlegend=False,
            marker=dict(size=11, color=color, symbol=symbol, line=dict(width=2, color="rgba(0,0,0,0)")),
            hovertemplate=f"{text}<br>%{{x|%Y-%m-%d}} · %{{y:,.2f}}<extra></extra>"), row=1, col=1)

    mark(ep.low_date, "실제 저점", c["down"], "triangle-up", "bottom center")
    if ep.most_date is not None and ep.most_date == ep.bottom_first:
        mark(ep.bottom_first, "저점 신호(최다)", c["ma20"], "circle", "top center")
    else:
        mark(ep.bottom_first, "저점 신호", c["ma20"], "circle", "top center")
        mark(ep.most_date, "저점 신호 최다", c["ma20"], "star", "bottom center")
    for k, sym in ((1, "diamond"), (2, "diamond"), (3, "star")):
        mark(ep.stage_dates.get(k), f"{k}단계", c["up"], sym, "top center")
    if ep.low_date is not None:
        fig.add_vline(x=ep.low_date, line=dict(color=c["ink2"], width=1, dash="dot"))

    counts = (tl["bottom_n"].astype(int).astype(str) + "/" + tl["bottom_total"].astype(int).astype(str)
              if "bottom_n" in tl else None)
    fig.add_trace(go.Scatter(x=tl.index, y=tl["bottom"] * 100, mode="lines", name="저점 신호 점수",
                             line=dict(color=c["ma60"], width=1.6), customdata=counts,
                             hovertemplate="%{y:.0f}% · %{customdata}개" if counts is not None else "%{y:.0f}%",
                             showlegend=False), row=2, col=1)
    fig.add_hline(y=50, line=dict(color=c["axis"], width=1), row=2, col=1)
    fig.add_trace(go.Scatter(x=tl.index, y=tl["rank"], mode="lines", name="판단 단계",
                             line=dict(color=c["ma200"], width=1.6, shape="hv"),
                             customdata=tl["verdict_text"], hovertemplate="%{customdata}<extra></extra>",
                             showlegend=False), row=3, col=1)

    fig.update_layout(height=560, margin=dict(l=8, r=8, t=16, b=8), hovermode="x unified",
                      dragmode="pan", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    breaks = [dict(bounds=["sat", "mon"]), dict(values=_missing_days(tl.index))]
    fig.update_xaxes(rangebreaks=breaks, showgrid=False, linecolor=c["axis"],
                     tickfont=dict(color=c["ink2"]), showspikes=True, spikemode="across",
                     spikethickness=1, spikecolor=c["ink2"], spikedash="solid")
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False, tickfont=dict(color=c["ink2"]),
                     title_font=dict(color=c["ink2"], size=11))
    hi = float(tl["close"].max())
    fig.update_yaxes(title_text="종가", tickformat=",.0f" if hi >= 100 else ",.2f", row=1, col=1)
    fig.update_yaxes(title_text="저점 점수", range=[0, 100], tickvals=[0, 50, 100], ticksuffix="%",
                     row=2, col=1)
    fig.update_yaxes(title_text="판단", range=[-0.3, 4.3], tickvals=list(range(5)),
                     ticktext=STAGE_TICKS, row=3, col=1)
    return fig
