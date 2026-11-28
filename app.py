"""주식·ETF 저점 / 상승 전환 스캐너 - Streamlit 웹 앱.

로컬 실행:   streamlit run app.py
배포:        Streamlit Community Cloud 에서 이 저장소와 app.py 를 지정 (README 참고)
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from stockscan import report
from stockscan.chart import build_figure
from stockscan.data import DataError, YahooSource, default_benchmark, fetch, load_csv
from stockscan.signals import GROUPS, Analysis, _price, analyze

st.set_page_config(page_title="저점·상승전환 스캐너", page_icon="📈", layout="wide")

PERIODS = {"2y": "2년", "3y": "3년", "5y": "5년", "10y": "10년"}

# 판단 코드 → (배지 색, 아이콘)
VERDICT_STYLE = {
    "stage3": ("green", ":material/trending_up:"),
    "stage2": ("green", ":material/north_east:"),
    "stage1": ("blue", ":material/arrow_upward:"),
    "bottoming": ("orange", ":material/vertical_align_bottom:"),
    "downtrend": ("red", ":material/trending_down:"),
    "mixed": ("gray", ":material/trending_flat:"),
}
MARK = report.MARK


# ───────────────────────── 데이터 (1시간 캐시) ─────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def load_symbol(symbol: str, period: str) -> tuple[str, pd.DataFrame]:
    return fetch(symbol, YahooSource(), period=period)


@st.cache_data(ttl=3600, show_spinner=False)
def load_close(ticker: str, period: str) -> pd.Series | None:
    try:
        df = YahooSource().history(ticker, period=period)
    except DataError:
        return None
    return df["Close"] if len(df) else None


def theme_type() -> str:
    try:
        t = st.context.theme.type
    except Exception:
        t = None
    return t if t in ("light", "dark") else "light"


# ───────────────────────── 화면 구성 요소 ─────────────────────────

def render_detail(a: Analysis) -> None:
    color, icon = VERDICT_STYLE.get(a.verdict_code, ("gray", None))
    head_l, head_r = st.columns([3, 2], vertical_alignment="center")
    with head_l:
        st.subheader(a.ticker, anchor=False)
        st.caption(f"기준일 {a.last_date:%Y-%m-%d} · 종가 {_price(a.last_close)}")
    with head_r:
        st.badge(a.verdict, color=color, icon=icon)
        st.caption(f"와인스타인: {a.weinstein[1]}")

    for n in a.notes:
        st.markdown(f"- {n}")

    # 점수 카드: 데스크톱은 한 줄 4개, 모바일은 2개씩 줄바꿈
    with st.container(horizontal=True, wrap=True, gap="small"):
        for g in GROUPS:
            s = a.scores[g]
            with st.container(border=True, width=165):
                st.metric(GROUPS[g].split(" · ")[0], report.score_text(a, g), help=GROUPS[g])
                st.progress(min(max(s.score, 0.0), 1.0) if s.total else 0.0)

    st.plotly_chart(build_figure(a, theme=theme_type()), theme="streamlit",
                    config={"displayModeBar": False, "scrollZoom": False}, key=f"chart-{a.ticker}")
    st.caption("빨강=상승·파랑=하락 · ▲▼ 판단에 쓴 최근 스윙 저점·고점 · 점선=무효화 기준 · "
               "드래그로 이동, 더블클릭으로 원위치")

    left, right = st.columns(2)
    for i, g in enumerate(GROUPS):
        with (left if i % 2 == 0 else right):
            with st.container(border=True):
                st.markdown(f"**{GROUPS[g]}** · {report.score_text(a, g)}")
                for c in a.group_checks(g):
                    st.markdown(f"{MARK[c.passed]} {c.label}  \n"
                                f"<span style='opacity:.7;font-size:.88em'>{c.detail}</span>",
                                unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**시장 환경 · 참고**")
        for k, v in a.context.items():
            st.markdown(f"- {k}: {v}")
        if a.invalidation:
            v, d = a.invalidation
            st.markdown(f"- **무효화 기준**: 최근 스윙 저점 {_price(v)} ({d:%Y-%m-%d}) 이탈 시 "
                        "상승 전환 판단 무효")

    with st.expander("데이터 표 보기 (최근 60거래일)"):
        cols_map = {"Close": "종가", "Volume": "거래량", "sma20": "20일선", "sma60": "60일선",
                    "sma200": "200일선", "rsi": "RSI", "macd": "MACD", "signal": "시그널",
                    "adx": "ADX", "vol_ratio": "거래량 배율"}
        t = a.frame[list(cols_map)].rename(columns=cols_map).iloc[::-1].head(60)
        t.index = t.index.strftime("%Y-%m-%d")
        st.dataframe(t.round(2), width="stretch")


# ───────────────────────── 사이드바 입력 ─────────────────────────

with st.sidebar:
    st.header("설정")
    source = st.segmented_control("데이터", ["Yahoo Finance", "CSV 업로드"],
                                  default="Yahoo Finance", required=True)
    with st.form("query"):
        if source == "Yahoo Finance":
            symbols_raw = st.text_input(
                "종목 (쉼표로 여러 개)", value="005930, 069500, SPY",
                help="국내는 6자리 코드(코스피/코스닥 자동 판별), 미국은 티커(AAPL, QQQ). "
                     "지수: ^KS11 코스피, ^GSPC S&P500",
            )
            upload = None
        else:
            upload = st.file_uploader(
                "CSV 파일", type=["csv"],
                help="열: Date, Open, High, Low, Close, Volume (또는 일자, 시가, 고가, 저가, 종가, 거래량)",
            )
            symbols_raw = st.text_input("표시할 이름", value="CSV")
        period = st.selectbox("기간", list(PERIODS), index=1, format_func=PERIODS.get)
        bench_raw = st.text_input("비교 지수 (비우면 자동)", value="",
                                  help="자동: 코스피 종목→^KS11, 코스닥→^KQ11, 그 외→^GSPC")
        use_market = st.checkbox("시장 지표 사용 (비교 지수·VIX)", value=True)
        submitted = st.form_submit_button("분석하기", type="primary", width="stretch")
    st.caption("데이터는 1시간 동안 캐시됩니다. Yahoo 데이터는 15~20분 지연되거나 "
               "요청 제한으로 실패할 수 있습니다. 실패하면 CSV 업로드를 사용하세요.")

# ───────────────────────── 본문 ─────────────────────────

st.title("주식·ETF 저점 / 상승 전환 스캐너", anchor=False)
st.caption("기술적 지표로 '저점 신호(매도세 소진)'와 '상승 전환 1~3단계'를 점검합니다. "
           "투자 조언이 아니며, 밸류에이션·실적·매크로는 별도로 확인하세요.")

if "ran" not in st.session_state:
    st.session_state.ran = False
if submitted:
    st.session_state.ran = True
if not st.session_state.ran:
    st.info("왼쪽에서 종목을 입력하고 **분석하기**를 누르세요. (모바일은 왼쪽 위 ›› 메뉴)")
    st.stop()

jobs: list[tuple[str, pd.DataFrame]] = []
errors: list[str] = []
with st.spinner("시세를 가져오는 중..."):
    if source == "CSV 업로드":
        if upload is None:
            st.warning("CSV 파일을 올려 주세요.")
            st.stop()
        try:
            jobs.append((symbols_raw.strip() or "CSV", load_csv(upload.getvalue())))
        except DataError as e:
            errors.append(str(e))
    else:
        symbols = [s for s in (x.strip() for x in symbols_raw.replace("\n", ",").split(",")) if s]
        if not symbols:
            st.warning("종목을 하나 이상 입력해 주세요.")
            st.stop()
        for sym in symbols[:10]:
            try:
                jobs.append(load_symbol(sym, period))
            except DataError as e:
                errors.append(str(e))
        if len(symbols) > 10:
            errors.append("한 번에 최대 10개까지 분석합니다.")
    vix = load_close("^VIX", period) if use_market else None

for e in errors:
    st.error(e)

results: list[Analysis] = []
for ticker, df in jobs:
    bench_t = bench_raw.strip().upper() or default_benchmark(ticker)
    bench = None
    if use_market and bench_t != ticker.upper():
        bench = load_close(bench_t, period)
    try:
        results.append(analyze(df, ticker=ticker, bench=bench, vix=vix, bench_name=bench_t))
    except ValueError as e:
        st.error(f"{ticker}: {e}")

if not results:
    st.stop()

if len(results) > 1:
    st.markdown("#### 요약")
    summary = pd.DataFrame([report.summary_row(a) for a in results])
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={"종가": st.column_config.NumberColumn(format="accounting")})
    tabs = st.tabs([a.ticker for a in results])
    for tab, a in zip(tabs, results):
        with tab:
            render_detail(a)
else:
    render_detail(results[0])

st.divider()
st.caption(report.DISCLAIMER + " 기준값은 흔히 쓰는 경험칙이며 종목·시장에 따라 맞지 않을 수 있습니다.")
