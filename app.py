"""주식·ETF 저점 / 상승 전환 스캐너 - Streamlit 웹 앱.

로컬 실행:   streamlit run app.py
배포:        Streamlit Community Cloud 에서 이 저장소와 app.py 를 지정 (README 참고)
영구 저장:   Secrets 에 GITHUB_TOKEN(gist 권한) 을 넣으면 내 종목을 GitHub Gist 에 저장
"""

from __future__ import annotations

import hmac
import time

import pandas as pd
import streamlit as st

from stockscan import report
from stockscan.chart import build_figure
from stockscan.data import DataError, YahooSource, default_benchmark, fetch, load_csv
from stockscan.signals import GROUPS, Analysis, _price, analyze
from stockscan.universe import (BUILTIN, Listing, fetch_korean_listings, merge, resolve_many,
                                search_local, search_yahoo)
from stockscan.watchlist_store import GistStore, StoreError, clean_items
from stockscan.web_storage import browser_store, loaded_value

st.set_page_config(page_title="저점·상승전환 스캐너", page_icon="📈", layout="wide")

PERIODS = {"2y": "2년", "3y": "3년", "5y": "5년", "10y": "10년"}
DEFAULT_OPT = {"period": "3y", "bench": "", "market": True}
MAX_ITEMS = 20
DEFAULT_ITEMS = [("005930.KS", "삼성전자"), ("069500.KS", "KODEX 200"), ("SPY", "SPDR S&P 500 ETF")]
BUILTIN_BY_TICKER = {it.ticker: it for it in BUILTIN}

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


# ───────────────────────── 영구 저장소 ─────────────────────────

def _secret(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:  # secrets 파일이 없을 때
        return ""
    return str(value or "").strip()


@st.cache_resource(show_spinner=False)
def _gist_store(token: str, gist_id: str) -> GistStore:
    return GistStore(token, gist_id=gist_id or None)


def remote_store() -> GistStore | None:
    token = _secret("GITHUB_TOKEN")
    return _gist_store(token, _secret("WATCHLIST_GIST_ID")) if token else None


def can_edit() -> bool:
    """영구 저장(모두가 같은 목록을 보는 방식)일 때만 APP_PASSWORD 로 수정을 막는다."""
    return ss.mode != "remote" or not _secret("APP_PASSWORD") or ss.get("unlocked", False)


def _apply_items(items) -> None:
    tickers = []
    for it in clean_items(items, MAX_ITEMS):
        tickers.append(it["t"])
        if it["n"]:
            ss.names[it["t"]] = it["n"]
        elif it["t"] in BUILTIN_BY_TICKER:
            ss.names[it["t"]] = BUILTIN_BY_TICKER[it["t"]].name
    ss.watch = tickers
    ss.watch_last = list(tickers)


# ───────────────────────── 세션 시작 ─────────────────────────

if "watch" not in ss:
    ss.watch = [t for t, _ in DEFAULT_ITEMS]  # 내 종목 (티커 목록, 순서 = 분석 순서)
    ss.names = dict(DEFAULT_ITEMS)  # 티커 → 표시 이름
    ss.watch_last = list(ss.watch)
    ss.opt = dict(DEFAULT_OPT)
    ss.wl_nonce = 0
    ss.wl_loaded = False
    ss.store_ok = True
    ss.mode = "browser"  # remote = GitHub Gist 영구 저장, browser = 이 브라우저에만
    ss.remote_empty = False
    _store = remote_store()
    if _store is not None:
        try:
            with st.spinner("내 종목 불러오는 중..."):
                _items = _store.load()
            ss.mode = "remote"
            if _items is None:  # 아직 저장한 적 없음 → 브라우저에 있던 목록이 있으면 옮겨 옴
                ss.remote_empty = True
            else:
                _apply_items(_items)
                ss.wl_loaded = True
        except StoreError as e:
            ss.remote_error = str(e)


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


# ───────────────────────── 내 종목 편집 ─────────────────────────

def name_of(t: str) -> str:
    return ss.names.get(t) or t


def code_of(t: str) -> str:
    return t[:-3] if t.endswith((".KS", ".KQ")) else t


def short(text: str, n: int = 12) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _persist() -> None:
    items = [{"t": t, "n": ss.names.get(t, "")} for t in ss.watch]
    ss.watch_last = list(ss.watch)
    ss.wl_save, ss.wl_nonce = items, ss.wl_nonce + 1  # 브라우저에도 사본 저장
    if ss.mode == "remote":
        try:
            remote_store().save(items)
            ss.pop("save_error", None)
            ss.remote_empty = False
        except StoreError as e:
            ss.save_error = str(e)


def _add(ticker: str, name: str) -> None:
    if ticker in ss.watch:
        return
    if len(ss.watch) >= MAX_ITEMS:
        ss.flash = f"내 종목은 최대 {MAX_ITEMS}개까지 저장됩니다."
        return
    if name:
        ss.names[ticker] = name
    ss.watch = ss.watch + [ticker]
    ss.pop("undo", None)
    _persist()


def _add_direct() -> None:
    """이름·코드·티커 여러 개를 한 번에 추가 (쉼표·줄바꿈 구분)."""
    text = str(ss.get("dlg_direct", ""))
    ss.dlg_direct = ""
    if not text.strip():
        return
    listings, _ = universe()
    found, missing = resolve_many(listings, text)
    before = list(ss.watch)
    w, added, dup, over = list(ss.watch), [], 0, []
    for it in found:
        if it.ticker in w:
            dup += 1
        elif len(w) >= MAX_ITEMS:
            over.append(it.name or it.ticker)
        else:
            w.append(it.ticker)
            if it.name:
                ss.names[it.ticker] = it.name
            added.append(it.name or it.ticker)
    if added:
        ss.watch = w
        ss.undo = (before, f"방금 추가한 {len(added)}개")
        _persist()
    ss.add_result = {"added": added, "dup": dup, "over": over, "missing": missing}


def _remove(ticker: str) -> None:
    ss.undo = (list(ss.watch), f"방금 지운 '{name_of(ticker)}'")
    ss.watch = [t for t in ss.watch if t != ticker]
    _persist()


def _move(ticker: str, step: int) -> None:
    w = list(ss.watch)
    i = w.index(ticker)
    j = i + step
    if 0 <= j < len(w):
        w[i], w[j] = w[j], w[i]
        ss.watch = w
        _persist()


def _undo() -> None:
    if "undo" in ss:
        ss.watch = ss.pop("undo")[0]
        _persist()


def _on_store_loaded() -> None:
    """브라우저에 저장된 목록을 처음 한 번 읽었을 때."""
    v = loaded_value() or {}
    ss.store_ok = bool(v.get("ok", True))
    items = v.get("items")
    if ss.mode == "remote":
        # 영구 저장소가 비어 있으면, 전에 이 브라우저에 저장한 목록을 옮겨 온다
        if ss.get("remote_empty") and items:
            _apply_items(items)
            _persist()
            ss.migrated = True
        ss.wl_loaded = True
        return
    if ss.wl_loaded:
        return
    ss.wl_loaded = True
    if items is not None:
        _apply_items(items)


def _commit() -> None:
    ss.committed = {"tickers": list(ss.watch), **ss.opt}


def storage_status() -> tuple[str, str]:
    """(아이콘, 문구)"""
    if ss.mode == "remote":
        if ss.get("save_error"):
            return "⚠️", f"영구 저장 실패: {ss.save_error}"
        return "☁️", "영구 저장 중 (GitHub Gist) · 어느 기기에서 열어도 같은 목록"
    if ss.get("remote_error"):
        return "⚠️", f"영구 저장소 연결 실패: {ss.remote_error} · 지금은 이 브라우저에만 저장됩니다"
    if not ss.store_ok:
        return "⚠️", "이 브라우저에서는 저장할 수 없어 새로고침하면 처음 목록으로 돌아갑니다"
    return "💾", "이 브라우저에만 저장됩니다 · 영구 저장은 README 의 설정 방법 참고"


# ───────────────────────── 팝업 ─────────────────────────
# 어떤 팝업이 열려 있는지 session_state 에 기억한다. 화면 전체가 다시 그려져도 팝업이 유지되고,
# X·바깥 클릭·ESC 로 닫으면 _close_dialog 가 불린다.

def _open_dialog(name: str) -> None:
    ss.dialog = name


def _close_dialog() -> None:
    ss.dialog = None


@st.dialog("⭐ 내 종목 관리", width="large", on_dismiss=_close_dialog)
def manage_dialog() -> None:
    if not can_edit():
        st.write("내 종목을 바꾸려면 비밀번호를 입력하세요.")
        pw = st.text_input("비밀번호", type="password", key="dlg_pw")
        if st.button("확인", type="primary"):
            if hmac.compare_digest(pw.encode(), _secret("APP_PASSWORD").encode()):
                ss.unlocked = True
                st.rerun()
            st.error("비밀번호가 맞지 않습니다.")
        return

    icon, text = storage_status()
    st.caption(f"{icon} {text}")

    st.markdown("**🔍 검색해서 추가**")
    query = st.text_input("종목 검색", key="dlg_query", label_visibility="collapsed",
                          placeholder="삼성전자, KODEX, 반도체, 엔비디아, AAPL")
    if query.strip():
        with st.spinner("검색 중..."):
            found, notes = run_search(query)
        if found:
            for it in found:
                added = it.ticker in ss.watch
                st.button(("✓ " if added else "＋ ") + it.label(), key=f"dlg-add-{it.ticker}",
                          on_click=_add, args=(it.ticker, it.name), disabled=added,
                          width="stretch")
        else:
            st.caption("검색 결과가 없습니다. 아래 '이름·코드로 추가'를 써 보세요.")
        for n in notes:
            st.caption(f"⚠️ {n}")
    st.text_area("이름·코드로 추가 (여러 개는 쉼표나 줄바꿈으로 구분)", key="dlg_direct", height=90,
                 placeholder="예: 삼성전기, LG이노텍, 리노공업, 005930, AAPL")
    st.button("추가", key="dlg-direct-add", on_click=_add_direct, width="stretch")
    if ss.get("flash"):
        st.warning(ss.pop("flash"))
    res = ss.pop("add_result", None)
    if res:
        if res["added"]:
            st.success(f"{len(res['added'])}개 추가: " + ", ".join(res["added"]))
        if res["dup"]:
            st.caption(f"이미 있는 종목 {res['dup']}개는 건너뛰었습니다.")
        if res["over"]:
            st.warning(f"최대 {MAX_ITEMS}개라서 {len(res['over'])}개는 넣지 못했습니다: "
                       + ", ".join(res["over"]))
        if res["missing"]:
            st.warning("찾지 못한 종목: " + ", ".join(res["missing"])
                       + " · 이름을 정확히 쓰거나 6자리 코드로 넣어 보세요.")

    st.divider()
    st.markdown(f"**⭐ 내 종목** · {len(ss.watch)}/{MAX_ITEMS}")
    if "undo" in ss:
        st.button(f"↩︎ {ss.undo[1]} 되돌리기", key="dlg-undo", on_click=_undo)
    if not ss.watch:
        st.caption("비어 있습니다. 위에서 검색해 추가하세요.")
    last = len(ss.watch) - 1
    for i, t in enumerate(ss.watch):
        with st.container(horizontal=True, vertical_alignment="center", gap="small",
                          wrap=False, key=f"row-{t}"):
            st.markdown(f"**{name_of(t)}** <span style='opacity:.6'>{code_of(t)}</span>",
                        unsafe_allow_html=True, width="stretch")
            st.button("↑", key=f"up-{t}", on_click=_move, args=(t, -1), disabled=i == 0,
                      help="위로")
            st.button("↓", key=f"dn-{t}", on_click=_move, args=(t, 1), disabled=i == last,
                      help="아래로")
            st.button("삭제", key=f"del-{t}", on_click=_remove, args=(t,))
    if ss.get("save_error"):
        st.error(f"저장하지 못했습니다: {ss.save_error}")
    if st.button("완료", key="dlg-done", type="primary", width="stretch"):
        _close_dialog()
        st.rerun()  # 팝업을 닫고 화면 전체를 새로 그림


@st.dialog("⚙️ 분석 옵션", on_dismiss=_close_dialog)
def options_dialog() -> None:
    o = ss.opt
    period = st.selectbox("기간", list(PERIODS), index=list(PERIODS).index(o["period"]),
                          format_func=PERIODS.get,
                          help="200일선·52주 고점·30주선을 계산하려면 1년 이상 필요합니다. 기본 3년")
    bench = st.text_input("비교 지수 (비우면 자동)", value=o["bench"],
                          help="상대강도 계산에 쓰는 지수. 자동: 코스피 종목→^KS11, 코스닥→^KQ11, 그 외→^GSPC")
    market = st.checkbox("시장 지표 사용 (비교 지수·VIX)", value=o["market"],
                         help="끄면 '시장 대비 상대강도'와 'VIX' 항목은 판단하지 않습니다(➖)")
    with st.container(horizontal=True, gap="small"):
        apply = st.button("적용", type="primary", width="stretch")
        reset = st.button("기본값", width="stretch")
    if apply or reset:
        ss.opt = dict(DEFAULT_OPT) if reset else {
            "period": period, "bench": bench.strip().upper(), "market": market}
        if ss.get("committed"):  # 이미 분석 중이면 새 옵션으로 바로 다시 분석
            ss.committed.update(ss.opt)
        _close_dialog()
        st.rerun()


def options_summary() -> str:
    o = ss.opt
    return (f"기간 {PERIODS[o['period']]} · 비교 지수 {o['bench'] or '자동'} · "
            f"시장 지표 {'사용' if o['market'] else '안 씀'}")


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
        if ss.watch:
            st.markdown("<span style='font-size:.9em'>"
                        + " · ".join(name_of(t) for t in ss.watch) + "</span>",
                        unsafe_allow_html=True)
        else:
            st.caption("비어 있습니다. 아래 버튼으로 종목을 추가하세요.")
        st.button("⭐ 내 종목 관리", width="stretch", on_click=_open_dialog, args=("manage",))
    else:
        upload = st.file_uploader(
            "CSV 파일", type=["csv"],
            help="열: Date, Open, High, Low, Close, Volume (또는 일자, 시가, 고가, 저가, 종가, 거래량)",
        )
        st.text_input("표시할 이름", value="CSV", key="csv_name")

    st.button("⚙️ 분석 옵션", width="stretch", on_click=_open_dialog, args=("options",))
    st.caption(options_summary())

    if source == "Yahoo Finance":
        st.button("분석하기", type="primary", width="stretch", on_click=_commit,
                  disabled=not ss.watch)
        icon, text = storage_status()
        st.caption(f"{icon} {text}")
        if ss.pop("migrated", False):
            st.success("이 브라우저에 있던 목록을 영구 저장소로 옮겼습니다.")
    else:
        if st.button("CSV 분석하기", type="primary", width="stretch", disabled=upload is None):
            ss.csv_ran = True

    st.caption("시세는 1시간 동안 캐시됩니다. Yahoo 데이터는 15~20분 지연되거나 "
               "요청 제한으로 실패할 수 있습니다. 실패하면 CSV 업로드를 사용하세요.")
    browser_store(save=ss.pop("wl_save", None), nonce=ss.wl_nonce, on_loaded=_on_store_loaded)

if ss.get("dialog") == "manage" and source == "Yahoo Finance":
    manage_dialog()
elif ss.get("dialog") == "options":
    options_dialog()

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
    o = ss.opt
    results = analyze_jobs([(ss.csv_name.strip() or "CSV", "", df)], o["period"], o["bench"],
                           o["market"])
else:
    committed = ss.get("committed")
    if not committed or not committed["tickers"]:
        st.info("왼쪽 메뉴의 **⭐ 내 종목 관리**에서 종목을 추가하고 **분석하기**를 누르세요. "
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
