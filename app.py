"""주식·ETF 저점 / 상승 전환 스캐너 - Streamlit 웹 앱.

로컬 실행:   streamlit run app.py
배포:        Streamlit Community Cloud 에서 이 저장소와 app.py 를 지정 (README 참고)
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from stockscan import report
from stockscan.chart import build_figure
from stockscan.data import DataError, YahooSource, default_benchmark, fetch, load_csv
from stockscan.signals import GROUPS, Analysis, _price, analyze
from stockscan.universe import (BUILTIN, Listing, fetch_korean_listings, merge, search_local,
                                search_yahoo)
from stockscan.web_storage import browser_store, loaded_value

st.set_page_config(page_title="저점·상승전환 스캐너", page_icon="📈", layout="wide")

PERIODS = {"2y": "2년", "3y": "3년", "5y": "5년", "10y": "10년"}
MAX_ITEMS = 20
DEFAULT_ITEMS = [("005930.KS", "삼성전자"), ("069500.KS", "KODEX 200"), ("SPY", "SPDR S&P 500 ETF")]
BUILTIN_BY_TICKER = {it.ticker: it for it in BUILTIN}
BUILTIN_BY_CODE = {it.code: it for it in BUILTIN}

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

ss = st.session_state
if "watch" not in ss:
    ss.watch = [t for t, _ in DEFAULT_ITEMS]  # '내 종목' 멀티셀렉트 값 (티커 목록)
    ss.names = dict(DEFAULT_ITEMS)  # 티커 → 표시 이름
    ss.watch_last = list(ss.watch)
    ss.wl_nonce = 0
    ss.wl_loaded = False
    ss.store_ok = True


# ───────────────────────── 데이터 (캐시) ─────────────────────────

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


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def _korean_listings() -> tuple[tuple[Listing, ...], tuple[str, ...]]:
    items, errors = fetch_korean_listings()
    return tuple(items), tuple(errors)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _yahoo_search(query: str) -> list[Listing]:
    return search_yahoo(query)


def universe() -> tuple[list[Listing], list[str]]:
    """검색 대상 목록. 국내 전체 목록을 못 받으면 기본 목록만 (10분 뒤 재시도)."""
    if ss.get("kr_retry_at", 0) > time.time():
        return list(BUILTIN), [ss.get("kr_error", "")]
    try:
        items, errors = _korean_listings()
    except DataError as e:
        ss.kr_retry_at, ss.kr_error = time.time() + 600, f"{e} · 주요 종목만 검색됩니다"
        return list(BUILTIN), [ss.kr_error]
    return merge(BUILTIN, items), list(errors)


def run_search(query: str) -> tuple[list[Listing], list[str]]:
    items, notes = universe()
    local = search_local(items, query, limit=10)
    found: list[Listing] = list(local)
    q = query.strip()
    if q.isascii() and len(q) >= 2 and len(local) < 6:  # 영문·티커면 해외 검색도
        try:
            found = merge(local, _yahoo_search(q))
        except DataError as e:
            notes.append(str(e))
    return found[:12], [n for n in notes if n]


def theme_type() -> str:
    try:
        t = st.context.theme.type
    except Exception:
        t = None
    return t if t in ("light", "dark") else "light"


# ───────────────────────── 내 종목 (브라우저 저장) ─────────────────────────

def label(t: str) -> str:
    """칩에 보일 이름 (좁은 사이드바라 이름만, 없으면 티커)."""
    return ss.names.get(t) or t


def short(text: str, n: int = 12) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _persist() -> None:
    ss.wl_save = [{"t": t, "n": ss.names.get(t, "")} for t in ss.watch]
    ss.wl_nonce += 1
    ss.watch_last = list(ss.watch)


def _undo() -> None:
    ss.watch = ss.pop("undo", ss.watch)
    _persist()


def _normalize(t: str) -> str:
    t = str(t).strip().upper()
    if t.isdigit() and len(t) == 6 and t in BUILTIN_BY_CODE:
        t = BUILTIN_BY_CODE[t].ticker
    if t in BUILTIN_BY_TICKER and t not in ss.names:
        ss.names[t] = BUILTIN_BY_TICKER[t].name
    return t


def _on_watch_change() -> None:
    before = list(ss.get("watch_last", []))
    cleaned: list[str] = []
    for t in ss.watch:
        t = _normalize(t)
        if t and t not in cleaned:
            cleaned.append(t)
    ss.watch = cleaned[:MAX_ITEMS]
    # 한 번에 2개 이상 지워지면 (전체 지우기 등) 되돌리기 제공
    if len(set(before) - set(ss.watch)) >= 2:
        ss.undo = before
    else:
        ss.pop("undo", None)
    _persist()


def _add(ticker: str, name: str) -> None:
    if ticker in ss.watch:
        return
    if len(ss.watch) >= MAX_ITEMS:
        ss.flash = f"내 종목은 최대 {MAX_ITEMS}개까지 저장됩니다."
        return
    ss.names[ticker] = name
    ss.watch = ss.watch + [ticker]
    _persist()


def _on_store_loaded() -> None:
    """브라우저에 저장된 목록을 처음 한 번 불러온다."""
    if ss.wl_loaded:
        return
    ss.wl_loaded = True
    v = loaded_value() or {}
    ss.store_ok = bool(v.get("ok", True))
    items = v.get("items")
    if items is None:  # 저장한 적 없음 → 기본 목록 유지
        return
    tickers: list[str] = []
    for it in items:
        t, n = (it.get("t"), it.get("n")) if isinstance(it, dict) else (it, "")
        if not t:
            continue
        t = str(t).strip().upper()
        if t not in tickers:
            tickers.append(t)
            if n:
                ss.names[t] = str(n)
            elif t in BUILTIN_BY_TICKER:
                ss.names[t] = BUILTIN_BY_TICKER[t].name
    ss.watch = tickers[:MAX_ITEMS]
    ss.watch_last = list(ss.watch)


def _commit() -> None:
    ss.committed = {"tickers": list(ss.watch), "period": ss.period,
                    "bench": ss.bench.strip().upper(), "market": ss.use_market}


# ───────────────────────── 결과 화면 ─────────────────────────

def render_detail(a: Analysis) -> None:
    color, icon = VERDICT_STYLE.get(a.verdict_code, ("gray", None))
    head_l, head_r = st.columns([3, 2], vertical_alignment="center")
    with head_l:
        st.subheader(a.title, anchor=False)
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


def render_results(results: list[Analysis]) -> None:
    if len(results) > 1:
        st.markdown("#### 요약")
        summary = pd.DataFrame([report.summary_row(a) for a in results])
        st.dataframe(summary, hide_index=True, width="stretch",
                     column_config={"종가": st.column_config.NumberColumn(format="accounting")})
        tabs = st.tabs([short(a.name or a.ticker) for a in results])
        for tab, a in zip(tabs, results):
            with tab:
                render_detail(a)
    else:
        render_detail(results[0])


# ───────────────────────── 사이드바 ─────────────────────────

with st.sidebar:
    st.header("설정")
    source = st.segmented_control("데이터", ["Yahoo Finance", "CSV 업로드"],
                                  default="Yahoo Finance", required=True)
    upload = None
    if source == "Yahoo Finance":
        st.markdown(f"**⭐ 내 종목** · {len(ss.watch)}/{MAX_ITEMS}")
        st.multiselect(
            "내 종목", options=ss.watch, key="watch", format_func=label,
            accept_new_options=True, max_selections=MAX_ITEMS, on_change=_on_watch_change,
            label_visibility="collapsed", placeholder="아래에서 검색하거나 티커를 직접 입력",
        )
        if ss.get("undo"):
            st.button(f"↩︎ 지운 {len(ss.undo)}개 되돌리기", on_click=_undo, width="stretch")
        st.button("분석하기", type="primary", width="stretch", on_click=_commit,
                  disabled=not ss.watch)
        st.caption("이 브라우저에 자동 저장됩니다. ✕ 로 삭제할 수 있어요." if ss.store_ok else
                   "이 브라우저에서는 저장할 수 없어 새로고침하면 처음 목록으로 돌아갑니다.")
        if ss.get("flash"):
            st.warning(ss.pop("flash"))

        st.markdown("**🔍 종목 검색**")
        query = st.text_input("종목 검색", key="query", label_visibility="collapsed",
                              placeholder="삼성전자, KODEX, 엔비디아, AAPL")
        if query.strip():
            with st.spinner("검색 중..."):
                found, notes = run_search(query)
            if found:
                st.caption("눌러서 내 종목에 추가")
                for it in found:
                    added = it.ticker in ss.watch
                    st.button(("✓ " if added else "＋ ") + it.label(), key=f"add-{it.ticker}",
                              on_click=_add, args=(it.ticker, it.name), disabled=added,
                              width="stretch")
            else:
                st.caption("검색 결과가 없습니다. 티커를 내 종목 칸에 직접 입력해도 됩니다.")
            for n in notes:
                st.caption(f"⚠️ {n}")
    else:
        upload = st.file_uploader(
            "CSV 파일", type=["csv"],
            help="열: Date, Open, High, Low, Close, Volume (또는 일자, 시가, 고가, 저가, 종가, 거래량)",
        )
        st.text_input("표시할 이름", value="CSV", key="csv_name")
        if st.button("CSV 분석하기", type="primary", width="stretch", disabled=upload is None):
            ss.csv_ran = True

    with st.expander("분석 옵션"):
        st.selectbox("기간", list(PERIODS), index=1, format_func=PERIODS.get, key="period")
        st.text_input("비교 지수 (비우면 자동)", value="", key="bench",
                      help="자동: 코스피 종목→^KS11, 코스닥→^KQ11, 그 외→^GSPC")
        st.checkbox("시장 지표 사용 (비교 지수·VIX)", value=True, key="use_market")
    st.caption("시세는 1시간 동안 캐시됩니다. Yahoo 데이터는 15~20분 지연되거나 "
               "요청 제한으로 실패할 수 있습니다. 실패하면 CSV 업로드를 사용하세요.")

    browser_store(save=ss.pop("wl_save", None), nonce=ss.wl_nonce, on_loaded=_on_store_loaded)

# 저장된 목록을 불러오면 한 번 자동으로 분석
if source == "Yahoo Finance" and "committed" not in ss and ss.wl_loaded and ss.watch:
    _commit()

# ───────────────────────── 본문 ─────────────────────────

st.title("주식·ETF 저점 / 상승 전환 스캐너", anchor=False)
st.caption("기술적 지표로 '저점 신호(매도세 소진)'와 '상승 전환 1~3단계'를 점검합니다. "
           "투자 조언이 아니며, 밸류에이션·실적·매크로는 별도로 확인하세요.")


def analyze_jobs(jobs: list[tuple[str, str, pd.DataFrame]], period: str, bench_raw: str,
                 use_market: bool) -> list[Analysis]:
    vix = load_close("^VIX", period) if use_market else None
    results = []
    for ticker, name, df in jobs:
        bench_t = bench_raw or default_benchmark(ticker)
        bench = load_close(bench_t, period) if use_market and bench_t != ticker.upper() else None
        try:
            results.append(analyze(df, ticker=ticker, bench=bench, vix=vix, bench_name=bench_t,
                                   name=name))
        except ValueError as e:
            st.error(f"{name or ticker}: {e}")
    return results


if source == "CSV 업로드":
    if not ss.get("csv_ran") or upload is None:
        st.info("왼쪽에서 CSV 파일을 올리고 **CSV 분석하기**를 누르세요.")
        st.stop()
    try:
        df = load_csv(upload.getvalue())
    except DataError as e:
        st.error(str(e))
        st.stop()
    name = ss.csv_name.strip() or "CSV"
    results = analyze_jobs([(name, "", df)], ss.period, ss.bench.strip().upper(), ss.use_market)
else:
    committed = ss.get("committed")
    if not committed or not committed["tickers"]:
        st.info("왼쪽 메뉴에서 종목을 검색해 **내 종목**에 추가하고 **분석하기**를 누르세요. "
                "(모바일은 왼쪽 위 ›› 메뉴)")
        st.stop()
    if committed["tickers"] != ss.watch:
        st.caption("내 종목이 바뀌었습니다. **분석하기**를 누르면 새 목록으로 다시 분석합니다.")
    jobs: list[tuple[str, str, pd.DataFrame]] = []
    with st.spinner("시세를 가져오는 중..."):
        for sym in committed["tickers"]:
            try:
                ticker, df = load_symbol(sym, committed["period"])
            except DataError as e:
                st.error(str(e))
                continue
            jobs.append((ticker, ss.names.get(sym, ""), df))
        results = analyze_jobs(jobs, committed["period"], committed["bench"], committed["market"])

if results:
    render_results(results)
    st.divider()
    st.caption(report.DISCLAIMER + " 기준값은 흔히 쓰는 경험칙이며 종목·시장에 따라 맞지 않을 수 있습니다.")
