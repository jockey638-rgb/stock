"""주식·ETF 저점 / 상승 전환 스캐너 - Streamlit 웹 앱.

로컬 실행:   streamlit run app.py
배포:        Streamlit Community Cloud 에서 이 저장소와 app.py 를 지정 (README 참고)
내 종목:     저장소의 watchlist.txt (한 줄에 한 종목). 앱에서 바꿀 때마다 바로 GitHub 에 커밋된다
             (Secrets 의 GITHUB_TOKEN 에 public_repo 권한 필요). 브라우저에는 저장하지 않는다.
"""

from __future__ import annotations

import hmac
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

from stockscan import report
from stockscan import holdings_store as hs
from stockscan import live
from stockscan import sortable
from stockscan import watchlist_file as wf
from stockscan.backtest import CRITERIA as BT_CRITERIA
from stockscan.backtest import MARK as BT_MARK
from stockscan.backtest import Episode, evaluate, period_for
from stockscan.backtest import summary_row as bt_summary_row
from stockscan.backtest import to_markdown as bt_markdown
from stockscan.chart import PALETTE, build_backtest_figure, build_figure, build_recent_bottom_figure
from stockscan.data import DataError, YahooSource, default_benchmark, fetch, load_csv, market_open
from stockscan.signals import GROUPS, MIN_BARS, Analysis, _price, bottom_history
from stockscan.timing import analyze_full
from stockscan.universe import (BUILTIN, Listing, fetch_korean_listings, merge, resolve_many, toss_url,
                                resolve_one, search_local, search_yahoo)

st.set_page_config(page_title="저점·상승전환 스캐너", page_icon="📈", layout="wide")

PERIODS = {"2y": "2년", "3y": "3년", "5y": "5년", "10y": "10년"}
DEFAULT_OPT = {"period": "3y", "bench": "", "market": True}
DEFAULT_ITEMS = [("005930.KS", "삼성전자"), ("069500.KS", "KODEX 200"), ("SPY", "SPDR S&P 500 ETF")]
BUILTIN_BY_TICKER = {it.ticker: it for it in BUILTIN}
# 시세 캐시: 장중 10분, 장 밖 1시간, 실패는 5분 뒤 재시도. '🔄 시세 새로고침'은 바로 다시 받음
PRICE_TTL, PRICE_TTL_OPEN, ERROR_TTL = 3600, 600, 300
LIVE_EVERY = 60  # 현재가(요약 표·계좌·합계)는 1분마다 다시 받아 그 부분만 다시 그림
APP_VERSION = "2026-12-02 · 현재가 1분마다 자동 갱신"  # 배포 확인용 (사이드바 맨 아래에 표시)

# 판단 코드 → (배지 색, 아이콘)
VERDICT_STYLE = {
    "stage3": ("green", ":material/trending_up:"),
    "stage2": ("green", ":material/north_east:"),
    "stage1": ("blue", ":material/arrow_upward:"),
    "bottoming": ("orange", ":material/vertical_align_bottom:"),
    "bottom_confirmed": ("violet", ":material/check_circle:"),
    "downtrend": ("red", ":material/trending_down:"),
    "mixed": ("gray", ":material/trending_flat:"),
}
MARK = report.MARK

ss = st.session_state


# ───────────────────────── 검색 목록 (캐시) ─────────────────────────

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


# ───────────────────────── watchlist.txt ─────────────────────────

def _secret(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:  # secrets 파일이 없을 때
        return ""
    return str(value or "").strip()


def repo_file() -> wf.RepoFile | None:
    token = _secret("GITHUB_TOKEN")
    if not token:
        return None
    branch = _secret("GITHUB_BRANCH") or wf.detect_branch() or wf.DEFAULT_BRANCH
    return wf.RepoFile(token, repo=_secret("GITHUB_REPO") or wf.DEFAULT_REPO, branch=branch)


def _as_item(hit: Listing | None) -> dict | None:
    return {"t": hit.ticker, "n": hit.name} if hit else None


def load_watchlist() -> None:
    """세션을 시작할 때 watchlist.txt 를 읽는다 (GitHub 최신본 → 없으면 배포된 파일)."""
    text = None
    store = repo_file()
    if store is not None:
        try:
            text, _ = store.read()
        except wf.StoreError as e:
            ss.load_error = str(e)
        try:  # 바꾸기 전에 저장이 되는지 미리 알려 준다 (커밋은 만들지 않음)
            ss.store_problem = store.check()
        except wf.StoreError as e:
            ss.store_problem = str(e)
    if text is None:
        text = wf.read_local()
    if text is None:
        items, unknown = [{"t": t, "n": n} for t, n in DEFAULT_ITEMS], []
    else:
        items, unknown = wf.parse_text(
            text, resolve=lambda s: _as_item(resolve_one(BUILTIN, s)),
            fallback=lambda s: _as_item(resolve_one(universe()[0], s)))
    ss.watch = [i["t"] for i in items]
    for i in items:
        name = i["n"] or (BUILTIN_BY_TICKER[i["t"]].name if i["t"] in BUILTIN_BY_TICKER else "")
        if name:
            ss.names[i["t"]] = name
    ss.saved = list(ss.watch)
    ss.unknown_lines = unknown


def unsaved() -> bool:
    """내 종목 목록에 저장 안 된 변경이 있나."""
    return ss.watch != ss.get("saved", [])


def _save(what: str = "내 종목 업데이트") -> None:
    """바뀐 것이 있으면 watchlist.txt 를 GitHub 에 바로 커밋 (추가·삭제·순서 변경 때마다)."""
    if not unsaved():
        ss.pop("save_error", None)
        return
    store = repo_file()
    if store is None:
        ss.save_error = ("GITHUB_TOKEN 이 없어 앱에서 바꾼 내용은 저장되지 않습니다 "
                         "(이 화면에서만 유지)")
        return
    text = wf.format_text([{"t": t, "n": ss.names.get(t, "")} for t in ss.watch])
    try:
        store.write(text, message=f"{what} (앱에서 수정)")
        ss.saved = list(ss.watch)
        ss.pop("save_error", None)
        ss.pop("store_problem", None)
        ss.just_saved = True
    except wf.StoreError as e:
        ss.save_error = str(e)


# ───────────── 보유 정보 (비공개 Gist, 비밀번호를 넣어야 보임) ─────────────

def holdings_enabled() -> bool:
    """보유 정보는 GITHUB_TOKEN(gist 권한)이 있어야 저장·표시된다. 보기는 비밀번호 없이, 고치기는 can_edit()."""
    return bool(_secret("GITHUB_TOKEN"))


def holdings_visible() -> bool:
    return holdings_enabled()


def holdings_store() -> hs.GistHoldings | None:
    if not holdings_enabled():
        return None
    if "holdings_store" not in ss:  # Gist id 를 세션 동안 기억
        ss.holdings_store = hs.GistHoldings(_secret("GITHUB_TOKEN"))
    return ss.holdings_store


def _load_holdings() -> None:
    store = holdings_store()
    if store is None:
        return
    try:
        ss.holdings = store.read()
        ss.holdings_meta = dict(store.meta)
        ss.pop("holdings_error", None)
    except hs.HoldingsError as e:
        ss.holdings, ss.holdings_meta = {}, {}
        ss.holdings_error = str(e)


def _save_holdings(what: str) -> None:
    store = holdings_store()
    if store is None or not can_edit():
        return
    try:
        store.write(ss.get("holdings", {}), ss.get("holdings_meta", {}))
        ss.pop("holdings_error", None)
        ss.holdings_saved = what
    except hs.HoldingsError as e:
        ss.holdings_error = str(e)


def _unlock(pw: str) -> bool:
    if hmac.compare_digest(pw.encode(), _secret("APP_PASSWORD").encode()):
        ss.unlocked = True
        return True
    return False


def can_edit() -> bool:
    """APP_PASSWORD 가 있으면 내 종목을 바꿀 때 비밀번호를 묻는다."""
    return not _secret("APP_PASSWORD") or ss.get("unlocked", False)


def storage_status() -> tuple[str, str]:
    """(아이콘, 문구)"""
    if ss.get("save_error"):
        return "⚠️", f"저장 실패: {ss.save_error}"
    if ss.get("load_error"):
        return "⚠️", f"GitHub 에서 읽지 못해 배포된 파일을 사용 중: {ss.load_error}"
    if repo_file() is None:
        return "📄", ("watchlist.txt 읽기 전용 · 앱에서 바꾼 내용은 저장되지 않습니다 "
                     "(README 의 토큰 설정 참고)")
    if ss.get("store_problem"):
        return "⚠️", f"앱에서 바꾼 내용이 저장되지 않습니다: {ss.store_problem}"
    return "📄", "watchlist.txt · 바꾸면 바로 GitHub 에 자동 저장"


def save_ok() -> bool:
    return storage_status()[0] != "⚠️" and repo_file() is not None


# ───────────────────────── 세션 시작 ─────────────────────────

if "watch" not in ss:
    ss.names = {}  # 티커 → 표시 이름
    ss.opt = dict(DEFAULT_OPT)
    with st.spinner("내 종목 불러오는 중..."):
        load_watchlist()
        _load_holdings()


# ───────────────────────── 시세 (병렬 + 캐시) ─────────────────────────

@st.cache_resource(show_spinner=False)
def _price_cache() -> tuple[dict, threading.Lock]:
    return {}, threading.Lock()


def load_many(symbols: list[str], period: str) -> list[tuple[str, str | None, pd.DataFrame | None, str | None]]:
    """여러 종목 시세를 동시에(최대 4개씩) 가져온다. [(입력, 실제 티커, 일봉, 오류)]"""
    cache, lock = _price_cache()
    now = time.time()

    def fresh(key) -> bool:
        v = cache.get(key)
        if not v:
            return False
        ttl = ERROR_TTL if v[3] is not None else PRICE_TTL_OPEN if market_open(v[1] or key[0]) else PRICE_TTL
        return now - v[0] < ttl

    todo = [s for s in dict.fromkeys(symbols) if not fresh((s, period))]

    def work(sym: str):
        try:
            ticker, df = fetch(sym, YahooSource(), period=period)
            return sym, (time.time(), ticker, df, None)
        except DataError as e:
            return sym, (time.time(), None, None, str(e))

    if todo:
        with ThreadPoolExecutor(max_workers=min(4, len(todo))) as pool:
            for sym, value in pool.map(work, todo):
                with lock:
                    cache[(sym, period)] = value
    return [(s, *cache[(s, period)][1:]) for s in symbols]


def _refresh_prices(symbols: list[str], period: str) -> None:
    """'🔄 시세 새로고침': 이 종목들의 시세 캐시와 VIX·비교 지수를 지우고 다시 받게 한다."""
    cache, lock = _price_cache()
    with lock:
        for s in symbols:
            cache.pop((s, period), None)
    load_close.clear()
    load_quotes.clear()
    ss.prices_refreshed = True


def prices_as_of(symbols: list[str], period: str) -> pd.Timestamp | None:
    """이 종목들의 시세를 받은 시각 중 가장 이른 때 (한국 시간)."""
    cache, _ = _price_cache()
    ts = [cache[(s, period)][0] for s in symbols if (s, period) in cache]
    return pd.Timestamp(min(ts), unit="s", tz="UTC").tz_convert("Asia/Seoul") if ts else None


@st.cache_data(ttl=LIVE_EVERY - 10, show_spinner=False)
def load_quotes(tickers: tuple[str, ...]) -> dict[str, live.Quote]:
    """장이 열린 종목의 현재가 (국내 네이버 실시간, 해외 Yahoo). 모든 접속자가 함께 씀."""
    return live.live_quotes(list(tickers))


@st.cache_data(ttl=PRICE_TTL_OPEN, show_spinner=False)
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


# ───────────────────────── 내 종목 편집 ─────────────────────────

def name_of(t: str) -> str:
    return ss.names.get(t) or t


def code_of(t: str) -> str:
    return t[:-3] if t.endswith((".KS", ".KQ")) else t


def short(text: str, n: int = 12) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _add(ticker: str, name: str) -> None:
    if ticker in ss.watch:
        return
    if name:
        ss.names[ticker] = name
    ss.watch = ss.watch + [ticker]
    ss.pop("undo", None)
    _save(f"내 종목 추가: {name or ticker}")


def _add_direct() -> None:
    """이름·코드·티커 여러 개를 한 번에 추가 (쉼표·줄바꿈 구분)."""
    text = str(ss.get("dlg_direct", ""))
    ss.dlg_direct = ""
    if not text.strip():
        return
    listings, _ = universe()
    found, missing = resolve_many(listings, text)
    before = list(ss.watch)
    w, added, dup = list(ss.watch), [], 0
    for it in found:
        if it.ticker in w:
            dup += 1
        else:
            w.append(it.ticker)
            if it.name:
                ss.names[it.ticker] = it.name
            added.append(it.name or it.ticker)
    if added:
        ss.watch = w
        ss.undo = (before, f"방금 추가한 {len(added)}개")
        _save(f"내 종목 추가: {', '.join(added[:5])}" + (f" 외 {len(added) - 5}개" if len(added) > 5 else ""))
    ss.add_result = {"added": added, "dup": dup, "missing": missing}


def _remove(ticker: str) -> None:
    ss.undo = (list(ss.watch), f"방금 지운 '{name_of(ticker)}'")
    ss.watch = [t for t in ss.watch if t != ticker]
    _save(f"내 종목 삭제: {name_of(ticker)}")


def _drag_order() -> None:
    """끌어서 바꾼 순서 반영 (되돌리기 가능)."""
    try:
        new = sortable.apply_order(ss.watch, ss["watch_sort"]["order"]["order"])
    except (KeyError, TypeError):
        new = None
    if new is not None and new != ss.watch:
        ss.undo = (list(ss.watch), "방금 바꾼 순서")
        ss.watch = new
        _save("내 종목 순서 변경")


def _drag_remove() -> None:
    try:
        t = ss["watch_sort"]["remove"]["t"]
    except (KeyError, TypeError):
        t = None
    if t in ss.watch:
        _remove(t)


def _move(ticker: str, step: int) -> None:
    w = list(ss.watch)
    i = w.index(ticker)
    j = i + step
    if 0 <= j < len(w):
        w[i], w[j] = w[j], w[i]
        ss.watch = w
        _save("내 종목 순서 변경")


def _edit_holdings(key: str, order: list[str]) -> None:
    """보유 정보 표에서 고친 수량·매입가를 반영하고 비공개 Gist 에 저장."""
    edits = (ss.get(key) or {}).get("edited_rows", {})
    ss.holdings, changed = hs.apply_edits(ss.get("holdings", {}), order, edits)
    if changed:
        _save_holdings("보유 정보 저장: " + ", ".join(name_of(t) for t in changed))


def _set_meta(field: str, label: str) -> None:
    """계좌 총자산·주문가능 현금을 입력한 날짜와 함께 저장."""
    today = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")
    meta = {**ss.get("holdings_meta", {}), field: ss.get(f"dlg_{field}") or 0, f"{field}_at": today}
    ss.holdings_meta = hs.clean_meta(meta)
    _save_holdings(f"{label} 저장")


def _bulk_holdings() -> None:
    """'종목 수량 매입가' 여러 줄을 한 번에 반영."""
    text = str(ss.get("dlg_hold_bulk", ""))
    ss.dlg_hold_bulk = ""
    found, unknown = hs.parse_bulk(text, ss.watch, ss.names)
    if found:
        ss.holdings = {**ss.get("holdings", {}), **found}
        _save_holdings(f"보유 정보 {len(found)}종목 저장")
    ss.hold_bulk_result = (len(found), unknown)


def _undo() -> None:
    if "undo" in ss:
        ss.watch = ss.pop("undo")[0]
        _save("내 종목 되돌리기")


def _commit() -> None:
    ss.committed = {"tickers": list(ss.watch), **ss.opt}


# ───────────────────────── 팝업 ─────────────────────────
# 어떤 팝업이 열려 있는지 session_state 에 기억한다. 화면 전체가 다시 그려져도 팝업이 유지되고,
# 내 종목은 바꿀 때마다 바로 저장하고, 닫을 때(_close_dialog) 저장 못 한 것이 있으면 한 번 더 시도한다.

def _open_dialog(name: str) -> None:
    ss.dialog = name


def _close_dialog() -> None:
    ss.dialog = None
    _save()


try:  # 끌어서 순서 바꾸는 목록 (Streamlit 내장 커스텀 컴포넌트, 없으면 ↑↓ 버튼)
    _watch_sort = st.components.v2.component(sortable.NAME, css=sortable.CSS, js=sortable.JS)
except Exception:
    _watch_sort = None


@st.dialog("⭐ 내 종목 관리", width="large", on_dismiss=_close_dialog)
def manage_dialog() -> None:
    if not can_edit():
        st.write("내 종목을 바꾸려면 비밀번호를 입력하세요.")
        pw = st.text_input("비밀번호", type="password", key="dlg_pw")
        if st.button("확인", type="primary"):
            if _unlock(pw):
                st.rerun()
            st.error("비밀번호가 맞지 않습니다.")
        return

    icon, text = storage_status()
    if icon == "⚠️":
        st.error(f"{text}\n\n새로고침하면 바꾼 내용이 사라집니다. README 의 'GitHub 토큰' 설정을 확인하세요.")
        if unsaved() and repo_file() is not None:
            st.button("다시 저장", key="dlg-retry", on_click=_save)
    else:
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
        if res["missing"]:
            st.warning("찾지 못한 종목: " + ", ".join(res["missing"])
                       + " · 이름을 정확히 쓰거나 6자리 코드로 넣어 보세요.")

    st.divider()
    changed = unsaved()
    status = (" · <span style='color:#d28e05'>● 저장 안 됨</span>" if changed
              else " · <span style='opacity:.6'>✓ 저장됨</span>" if save_ok() else "")
    st.markdown(f"**⭐ 내 종목** · {len(ss.watch)}개{status}", unsafe_allow_html=True)
    if "undo" in ss:
        st.button(f"↩︎ {ss.undo[1]} 되돌리기", key="dlg-undo", on_click=_undo)
    if not ss.watch:
        st.caption("비어 있습니다. 위에서 검색해 추가하세요.")
    if ss.watch and _watch_sort is not None:
        st.caption("줄을 잡고 위아래로 끌면 순서가 바뀝니다 (모바일은 왼쪽 ⠿ 를 잡고 끌기). "
                   "요약 표도 이 순서로 나옵니다.")
        _watch_sort(key="watch_sort", data={"items": [{"t": t, "name": name_of(t), "code": code_of(t)}
                                                      for t in ss.watch]},
                    on_order_change=_drag_order, on_remove_change=_drag_remove)
    last = len(ss.watch) - 1
    for i, t in enumerate(ss.watch if _watch_sort is None else []):  # 오래된 Streamlit: ↑↓ 버튼
        with st.container(horizontal=True, vertical_alignment="center", gap="small",
                          wrap=False, key=f"row-{t}"):
            st.markdown(f"**{name_of(t)}** <span style='opacity:.6'>{code_of(t)}</span>",
                        unsafe_allow_html=True, width="stretch")
            st.button("↑", key=f"up-{t}", on_click=_move, args=(t, -1), disabled=i == 0,
                      help="위로")
            st.button("↓", key=f"dn-{t}", on_click=_move, args=(t, 1), disabled=i == last,
                      help="아래로")
            st.button("삭제", key=f"del-{t}", on_click=_remove, args=(t,))
    if ss.watch and holdings_enabled():
        st.divider()
        st.markdown("**💰 보유 정보** <span style='opacity:.6;font-size:.9em'>비공개 Gist 에 저장 · "
                    "비우면 보유 안 함</span>", unsafe_allow_html=True)
        if ss.get("holdings_error"):
            st.error(f"보유 정보 저장소: {ss.holdings_error}")
        hold = ss.get("holdings", {})
        table = pd.DataFrame({"종목": [name_of(t) for t in ss.watch],
                              "수량": [hold.get(t, {}).get("q") for t in ss.watch],
                              "매입가": [hold.get(t, {}).get("p") for t in ss.watch]})
        # 목록·보유 정보가 바뀌면 표를 새로 그림 (예전 수정 내용이 다른 줄에 남지 않게)
        sig = hash((tuple(ss.watch), tuple(sorted((t, tuple(sorted(h.items()))) for t, h in hold.items()))))
        key = f"dlg_hold_{sig & 0xFFFFFFFF:x}"
        st.data_editor(table, key=key, hide_index=True, width="stretch", num_rows="fixed",
                       on_change=_edit_holdings, args=(key, list(ss.watch)),
                       column_config={"종목": st.column_config.TextColumn("종목", disabled=True),
                                      "수량": st.column_config.NumberColumn("수량", min_value=0, step=1,
                                                                           format="localized"),
                                      "매입가": st.column_config.NumberColumn("매입가(평단)", min_value=0,
                                                                            format="localized")})
        st.text_area("여러 종목 한 번에 (한 줄에 '종목코드 수량 매입가')", key="dlg_hold_bulk", height=90,
                     placeholder="005930 10 70000\n069500 5 35000")
        st.button("보유 정보 넣기", key="dlg-hold-bulk", on_click=_bulk_holdings, width="stretch")
        meta = ss.get("holdings_meta", {})
        c1, c2 = st.columns(2)
        c1.number_input("계좌 총자산 (원, 선택)", min_value=0.0, step=10000.0,
                        value=float(meta.get("total_asset", 0.0)), format="%.0f",
                        key="dlg_total_asset", on_change=_set_meta, args=("total_asset", "총자산"),
                        help="증권사 앱의 계좌 총자산 (현금·예금 등 앱이 모르는 자산 포함). "
                             "요약 표 위 '💼 계좌'에 위험자산 비중과 추가 한도가 나옵니다.")
        c2.number_input("주문가능 현금 (원, 선택)", min_value=0.0, step=10000.0,
                        value=float(meta.get("cash", 0.0)), format="%.0f",
                        key="dlg_cash", on_change=_set_meta, args=("cash", "주문가능 현금"),
                        help="증권사 앱의 '주문가능금액'(예수금). 상품에 묶인 돈은 빼고 지금 바로 살 수 있는 현금. "
                             "매수·매도 뒤에는 다시 입력하세요.")
        res = ss.pop("hold_bulk_result", None)
        if res:
            n, unknown = res
            if n:
                st.success(f"{n}종목의 보유 정보를 저장했습니다.")
            if unknown:
                st.warning("내 종목에서 찾지 못한 줄: " + " / ".join(unknown))
    elif ss.watch:
        st.caption("💰 보유 정보(매입가·수익)는 Secrets 의 GITHUB_TOKEN(gist 권한)이 있어야 저장됩니다.")
    st.caption("바꿀 때마다 GitHub 의 watchlist.txt 에 바로 저장됩니다. "
               "새로고침하거나 다른 기기에서 열어도 같은 목록이 나옵니다.")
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

def render_detail(a: Analysis, links: bool = True) -> None:
    color, icon = VERDICT_STYLE.get(a.verdict_code, ("gray", None))
    head_l, head_r = st.columns([3, 2], vertical_alignment="center")
    with head_l:
        st.subheader(a.title, anchor=False)
        chg = day_change(a)
        chg_md = f" {_sign_md(f'{chg:+.2f}%')}" if chg is not None else ""
        q = quote(a) if links else None
        if q is not None:
            at = f"{pd.Timestamp(q.at):%H:%M} " if q.at else ""
            st.caption(f"현재가 {_price(q.price)}{chg_md} ({at}{q.source}) · "
                       f"신호는 일봉 기준 (기준일 {a.last_date:%Y-%m-%d} · 종가 {_price(a.last_close)})")
        else:
            st.caption(f"기준일 {a.last_date:%Y-%m-%d} · 종가 {_price(a.last_close)}{chg_md}")
        buy, gain = profit(a) if links and holdings_visible() else (None, "-")
        if buy:
            q = ss.get("holdings", {}).get(a.ticker, {}).get("q")
            amt = amounts(a)
            money = f" · 매입금액 {_price(amt[0])} · 평가금액 {_price(amt[1])}" if amt else ""
            st.caption(f"💰 보유 {'' if not q else f'{q:,.0f}주 · '}매입가 {_price(buy)}{money} · "
                       f"수익 {_sign_md(gain)}")
    with head_r:
        st.badge(a.verdict, color=color, icon=icon)
        b = a.scores["bottom"].score
        if b == b and b >= 0.6:
            st.badge(f"강한 저점 신호 · {b * 100:.0f}%", color="orange", icon=":material/local_fire_department:")
        ov = getattr(a, "overlap", None)
        if ov is not None and ov.count >= 2:
            st.badge(f"신호 겹침 {ov.label}", color="green" if (ov.strong or ov.count == 3) else "gray",
                     icon=":material/stacks:")
        st.caption(f"와인스타인: {a.weinstein[1]}")
        url = toss_url(a.ticker) if links else None
        if url:
            st.link_button("토스증권에서 보기", url, icon=":material/open_in_new:",
                           help="토스증권 웹(tossinvest.com)의 이 종목 상세 화면을 새 탭으로 엽니다")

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
    st.caption("빨강=상승·파랑=하락 · ▲▼ 판단에 쓴 최근 스윙 저점·고점 · 회색 점선=무효화 기준 · "
               "청록 점선=저점 확인 기준 또는 추가 하락 범위 · 드래그로 이동, 더블클릭으로 원위치")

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


def _pick_from_table() -> None:
    """요약 표에서 행을 누르면 그 종목을 상세 보기로."""
    try:
        rows = ss.summary_table.selection.rows
    except Exception:
        rows = []
    tickers = ss.get("result_tickers", [])
    if rows and rows[0] < len(tickers) and ss.get("detail_sel") != tickers[rows[0]]:
        ss.detail_sel = tickers[rows[0]]
        ss.pick_rerun = True  # 상세 화면은 fragment 밖이라 앱 전체를 다시 그려야 함


RECENT_DAYS = 10


def recent_bottom_table(results: list[Analysis], opts: dict) -> tuple[pd.DataFrame, list[str]]:
    """최근 10거래일 각 날짜에 그날까지의 데이터로 다시 계산한 저점 신호 점수(%)."""
    period, market = opts["period"], opts["market"]
    vix = load_close("^VIX", period) if market else None
    per = []
    for a in results:
        df = a.frame[["Open", "High", "Low", "Close", "Volume"]]
        per.append((a, bottom_history(a.frame, df, a.ticker, vix, days=RECENT_DAYS)))
    dates = sorted({d for _, tl in per for d in tl.index})[-RECENT_DAYS:]
    cols = [f"{d:%m-%d}" for d in dates]
    rows = []
    for a, tl in per:
        row = {"이름": a.name or a.ticker}
        vals = tl["bottom"].reindex(dates) * 100 if len(tl) else pd.Series(index=dates, dtype=float)
        for c, v in zip(cols, vals):
            row[c] = None if pd.isna(v) else int(round(float(v)))
        s = tl["bottom"] * 100 if len(tl) else pd.Series(dtype=float)
        row["변화"] = f"{s.iloc[-1] - s.iloc[0]:+.0f}%p" if len(s) > 1 else "-"
        rows.append(row)
    return pd.DataFrame(rows), cols


def render_recent_bottom(results: list[Analysis], opts: dict) -> None:
    sig = (tuple(a.ticker for a in results), tuple(f"{a.last_date:%Y%m%d}" for a in results),
           opts["period"], opts["bench"], opts["market"])
    data = ss.get("recent_bottom")
    shown = data is not None and data[0] == sig
    label = "📊 최근 10일 저점 신호 % 숨기기" if shown else "📊 최근 10일 저점 신호 % 보기"
    if st.button(label, key="recent-bottom-btn"):
        if shown:
            ss.pop("recent_bottom", None)
        else:
            with st.spinner(f"최근 {RECENT_DAYS}거래일을 하루씩 다시 분석하는 중... ({len(results)}종목)"):
                table, cols = recent_bottom_table(results, opts)
            ss.recent_bottom = (sig, table, cols)
        st.rerun()
    if shown:
        _, table, cols = data
        view = st.segmented_control("보기 방식", ["표", "그래프"], default="표", required=True,
                                    key="recent_bottom_view", label_visibility="collapsed")
        if view == "그래프":
            st.caption("각 날짜에 **그날까지의 데이터만으로** 다시 계산한 저점 신호 점수입니다. "
                       "점선 = 50% ('저점 구간 후보' 기준), 점 = 50% 이상인 날. 최근 값이 높은 종목부터.")
            st.plotly_chart(build_recent_bottom_figure(table, cols, theme=theme_type()),
                            theme="streamlit", config={"displayModeBar": False},
                            key="recent_bottom_chart")
        else:
            st.caption("각 날짜에 **그날까지의 데이터만으로** 다시 계산한 저점 신호 점수입니다. "
                       "50% 이상이면 '저점 구간 후보'. 변화 = 10거래일 전 대비 (%p).")
            cfg = {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100,
                                                      width="small") for c in cols}
            cfg["변화"] = st.column_config.TextColumn("10일 변화", width="small")
            st.dataframe(table, hide_index=True, width="stretch", column_config=cfg,
                         column_order=["이름", "변화", *cols], key="recent_bottom_table")


def _ma_cell(a: Analysis, n: int) -> float | None:
    """종가가 n일 이동평균선보다 몇 % 위(+)·아래(−)인지."""
    m = getattr(a, "ma", {}).get(n)
    return None if m is None else round(m.gap * 100, 1)


def quote(a: Analysis) -> live.Quote | None:
    """장중 현재가 (없으면 None → 일봉 종가 사용)."""
    return ss.get("live", {}).get(a.ticker)


def cur_price(a: Analysis) -> float:
    q = quote(a)
    return q.price if q else a.last_close


def profit(a: Analysis) -> tuple[float | None, str]:
    """(매입가, 수익 문구). 보유 정보가 없으면 (None, '-')."""
    h = ss.get("holdings", {}).get(a.ticker, {})
    p, q = h.get("p"), h.get("q")
    if not p:
        return None, "-"
    now = cur_price(a)
    pct = now / p - 1
    text = f"{pct * 100:+.2f}%"
    if q:
        text += f" ({(now - p) * q:+,.0f})"
    return p, text


def amounts(a: Analysis) -> tuple[float, float] | None:
    """(매입금액, 평가금액). 수량·매입가가 모두 있어야 계산."""
    h = ss.get("holdings", {}).get(a.ticker, {})
    if not (h.get("p") and h.get("q")):
        return None
    return h["q"] * h["p"], h["q"] * cur_price(a)


def _sign(v) -> int:
    """+ 이면 1, - 이면 -1, 그 외 0 (숫자 또는 '+1.2% (...)' 같은 문구)."""
    if v is None or (isinstance(v, float) and v != v):
        return 0
    if isinstance(v, str):
        t = v.strip()[:1]
        return 1 if t == "+" else -1 if t in ("-", "−") else 0
    return 1 if v > 0 else -1 if v < 0 else 0


def _sign_css(v) -> str:
    """한국식: 플러스 빨강, 마이너스 파랑 (차트와 같은 색, 다크 모드는 밝은 톤)."""
    c = PALETTE.get(theme_type(), PALETTE["light"])
    s = _sign(v)
    return f"color: {c['up']}" if s > 0 else f"color: {c['down']}" if s < 0 else ""


def _sign_md(text: str) -> str:
    """캡션 글자색: :red[...] / :blue[...]."""
    s = _sign(text)
    return f":red[{text}]" if s > 0 else f":blue[{text}]" if s < 0 else text


def _krw_holdings(results: list[Analysis]) -> tuple[int, float, float]:
    """국내 보유 종목 (종목 수, 매입금액 합, 평가금액 합)."""
    krw = [amounts(a) for a in results if a.ticker.upper().endswith((".KS", ".KQ"))]
    krw = [x for x in krw if x]
    return len(krw), sum(b for b, _ in krw), sum(v for _, v in krw)


def _won(x: float) -> str:
    return f"{x:,.0f}원"


def _entered(meta: dict, field: str) -> str:
    """'11/30 입력' (입력 날짜를 모르면 '직접 입력')."""
    at = meta.get(f"{field}_at")
    return f"{int(at[5:7])}/{int(at[8:10])} 입력" if at else "직접 입력"


def _card(label: str, value: str, sub: str, main: bool = False) -> str:
    border = "2px solid rgba(128,128,128,.7)" if main else "1px solid rgba(128,128,128,.35)"
    return (f"<div style='flex:1 1 170px;border:{border};border-radius:10px;padding:8px 12px'>"
            f"<div style='font-size:.82em;opacity:.75'>{label}</div>"
            f"<div style='font-size:1.4em;font-weight:700;line-height:1.35'>{value}</div>"
            f"<div style='font-size:.75em;opacity:.65'>{sub}</div></div>")


def render_account(results: list[Analysis]) -> None:
    """요약 표 위 '💼 계좌': 총자산 · 위험자산(비중) · 위험자산 추가 한도 · 주문가능 현금 · 바로 투자 가능."""
    meta = ss.get("holdings_meta", {})
    total, cash = meta.get("total_asset"), meta.get("cash")
    if not (total or cash):
        return
    n, _, risky = _krw_holdings(results)
    acc = hs.Account(total=total, risky=risky, cash=cash)
    lim = f"{acc.limit * 100:.0f}%"
    cards = []
    if total:
        cards.append(_card("총자산", _won(total), _entered(meta, "total_asset")))
    cards.append(_card(f"위험자산 (보유 {n}종목)", _won(risky),
                       f"비중 {acc.ratio * 100:.1f}% · 한도 {lim}" if total else "현재가 기준 평가금액"))
    if total:
        h = acc.headroom
        cards.append(_card("위험자산 추가 한도", _won(max(h, 0.0)),
                           f"총자산 × {lim} − 위험자산" if h >= 0 else f"⚠️ 한도 {_won(-h)} 초과"))
    cards.append(_card("주문가능 현금", _won(cash) if cash else "-",
                       _entered(meta, "cash") if cash else "⭐ 내 종목 관리에서 입력"))
    if total and cash:
        cards.append(_card("바로 투자 가능", _won(acc.buyable), "추가 한도와 주문가능 현금 중 작은 값", main=True))
    st.markdown("#### 💼 계좌")
    st.markdown("<div style='display:flex;flex-wrap:wrap;gap:8px;margin:0 0 6px'>" + "".join(cards) + "</div>",
                unsafe_allow_html=True)
    st.caption(f"위험자산 한도 {lim}는 퇴직연금(DC·IRP) 기준이며 계좌·상품에 따라 다를 수 있으니 증권사에서 "
               "확인하세요. 보유 정보에 넣은 국내 종목을 모두 위험자산으로 계산합니다 (채권혼합형·TDF 등 "
               "안전자산으로 분류되는 ETF가 있으면 실제 한도는 더 큽니다). 총자산·주문가능 현금은 직접 입력한 "
               "값이라 매매 뒤에는 '⭐ 내 종목 관리 → 💰 보유 정보'에서 다시 입력하세요.")


def render_totals(results: list[Analysis]) -> None:
    """요약 표 아래 합계란: 총자산 · 보유 평가금액(비중) · 매입금액 · 평가손익 · 그 외 자산."""
    n, buy, val = _krw_holdings(results)
    total = ss.get("holdings_meta", {}).get("total_asset")
    if not n and not total:
        return
    won = _won
    cols, cells = [], []
    if total:
        cols.append("총자산"); cells.append(f"**{won(total)}**")
    cols.append(f"보유 평가금액 ({n}종목)")
    cells.append(won(val) + (f" ({val / total * 100:.1f}%)" if total else ""))
    cols.append("매입금액"); cells.append(won(buy))
    if buy:
        pnl = f"{'+' if val >= buy else '-'}{won(abs(val - buy))} ({(val / buy - 1) * 100:+.2f}%)"
        cols.append("평가손익"); cells.append(_sign_md(pnl))
    if total:
        rest = total - val
        cols.append("그 외 (현금·상품 등)"); cells.append(won(rest) + f" ({rest / total * 100:.1f}%)")
    st.markdown("**💰 합계**\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n| "
                + " | ".join(cells) + " |")
    usd = [x for x in holdings_total(results) if "달러" in x]
    if usd:
        st.caption("해외 종목 (달러) · " + " | ".join(usd))


def holdings_total(results: list[Analysis]) -> list[str]:
    """통화별(원화: 국내 종목, 달러: 그 외) 매입·평가 합계와 손익."""
    sums: dict[str, list[float]] = {}
    for a in results:
        amt = amounts(a)
        if amt:
            cur = "원" if a.ticker.upper().endswith((".KS", ".KQ")) else "달러"
            acc = sums.setdefault(cur, [0.0, 0.0, 0])
            acc[0] += amt[0]; acc[1] += amt[1]; acc[2] += 1
    out = []
    for cur, (buy, val, n) in sums.items():
        fmt = (lambda x: f"{x:,.0f}") if cur == "원" else (lambda x: f"{x:,.2f}")
        pnl = f"{'+' if val >= buy else '-'}{fmt(abs(val - buy))}{cur} ({(val / buy - 1) * 100:+.2f}%)"
        out.append(f"{n}종목 매입 {fmt(buy)}{cur} · 평가 {fmt(val)}{cur} · 손익 {_sign_md(pnl)}")
    return out


def day_change(a: Analysis) -> float | None:
    """금일 등락률 (%): 장중에는 현재가 / 전일 종가 - 1, 그 외에는 마지막 종가 기준."""
    q = quote(a)
    if q is not None and q.change_pct is not None:
        return q.change_pct
    c = a.frame["Close"].dropna()
    if len(c) < 2 or not c.iloc[-2]:
        return None
    return round((float(c.iloc[-1]) / float(c.iloc[-2]) - 1) * 100, 2)


def summary_row(a: Analysis, links: bool = True) -> dict:
    """요약 표 한 줄: 이름, 저점, 20·60일선, 1·2·3단계(한 칸), 매입가, 현재가, 수익."""
    show = links and holdings_visible()
    buy, gain = profit(a) if show else (None, "-")
    amt = amounts(a) if show else None
    return {"이름": a.name or a.ticker, "토스": toss_url(a.ticker) if links else None,
            "저점": report.bottom_text(a),
            "20일선": _ma_cell(a, 20), "60일선": _ma_cell(a, 60),
            "단계": " · ".join(report.score_text(a, g) for g in ("stage1", "stage2", "stage3")), "매입가": _price(buy) if buy else "-",
            "현재가": cur_price(a), "등락률": day_change(a),
            "매입금액": _price(amt[0]) if amt else "-", "평가금액": _price(amt[1]) if amt else "-", "수익": gain}


def live_caption(results: list[Analysis]) -> None:
    qs = [ss.live[a.ticker] for a in results if a.ticker in ss.get("live", {})]
    if qs:
        src = "·".join(sorted({q.source for q in qs}))
        st.caption(f"⏱ 현재가 {pd.Timestamp.now(tz='Asia/Seoul'):%H:%M:%S} 기준 · {len(qs)}/{len(results)}종목 실시간"
                   f" ({src}) · 장중에는 1분마다 자동으로 바뀝니다. 저점·단계 신호와 20·60일선은 일봉 기준")
    else:
        st.caption("⏱ 지금 장이 열린 종목이 없어 현재가는 마지막 종가입니다 · 장중에는 1분마다 자동으로 바뀝니다")


def render_live(results: list[Analysis], links: bool = True) -> None:
    """계좌 · 요약 표 · 합계. 장중에 1분마다 이 부분만 다시 그린다 (현재가만 새로 받음)."""
    if ss.pop("pick_rerun", False):
        st.rerun()  # 요약 표에서 고른 종목의 상세 화면은 이 부분 밖이라 전체를 다시 그림
    ss.live = load_quotes(tuple(a.ticker for a in results)) if links else {}
    if links:
        live_caption(results)
    if holdings_visible() and links:
        render_account(results)
    st.markdown(f"#### 요약 · {len(results)}종목")
    st.caption("행을 누르면 아래에 그 종목의 상세 분석이 나옵니다. 열 이름을 누르면 정렬됩니다.")
    ss.result_tickers = [a.ticker for a in results]
    summary = pd.DataFrame([summary_row(a, links) for a in results])
    # 플러스 빨강 · 마이너스 파랑 (값은 그대로라 열 정렬은 숫자 기준)
    styled = (summary.style.map(_sign_css, subset=["20일선", "60일선", "등락률", "수익"])
              .format("{:+.1f}%", subset=["20일선", "60일선"], na_rep="-")
              .format("{:+.2f}%", subset=["등락률"], na_rep="-")
              .format(_price, subset=["현재가"]))
    st.dataframe(styled, hide_index=True, width="stretch", key="summary_table",
                 on_select=_pick_from_table, selection_mode="single-row",
                 column_order=("이름", "토스", "저점", "20일선", "60일선", "단계",
                               *(("매입가", "현재가", "등락률", "매입금액", "평가금액", "수익")
                                 if holdings_visible() else ("현재가", "등락률"))),
                 column_config={
                     "토스": st.column_config.LinkColumn(
                         "토스", display_text="열기 ↗", width="small",
                         help="토스증권 종목 상세 화면을 새 탭으로 엽니다 (국내·미국 종목·ETF)"),
                     "저점": st.column_config.TextColumn(
                         "저점", help="저점 신호: 켜진 항목 수 · 가중 점수. 50% 이상 = 저점 구간 후보, "
                         "60% 이상 = 🔥강한 저점 신호"),
                     "20일선": st.column_config.NumberColumn(
                         "20일선", format="%+.1f%%", help="종가가 20일 이동평균선보다 몇 % 위(+)·아래(−)인지. "
                         "탈환·이탈 날짜는 상세 화면 '시장 환경 · 참고'에"),
                     "60일선": st.column_config.NumberColumn(
                         "60일선", format="%+.1f%%", help="종가가 60일 이동평균선보다 몇 % 위(+)·아래(−)인지"),
                     "단계": st.column_config.TextColumn(
                         "1·2·3단계", help="켜진 항목 수: 상승 전환 1단계(초기) · 2단계(확인) · 3단계(확정)"),
                     "매입가": st.column_config.TextColumn(
                         "매입가", help="'⭐ 내 종목 관리 → 💰 보유 정보'에서 입력 (비공개 Gist 에 저장)"),
                     "현재가": st.column_config.NumberColumn(
                         "현재가", format="localized", help="장중에는 현재가 (국내 네이버 실시간·해외 Yahoo, "
                         "1분마다 갱신), 장 밖에서는 마지막 종가"),
                     "등락률": st.column_config.NumberColumn("등락률", help="금일 등락률 (전일 종가 대비)"),
                     "매입금액": st.column_config.TextColumn("매입금액", help="수량 × 매입가"),
                     "평가금액": st.column_config.TextColumn("평가금액", help="수량 × 현재가"),
                     "수익": st.column_config.TextColumn(
                         "수익", help="매입가 대비 수익률 (수량을 넣으면 평가손익 금액도)"),
                 })
    if holdings_visible() and links:
        render_totals(results)


def render_results(results: list[Analysis], opts: dict, links: bool = True) -> None:
    """links: 토스증권 링크 표시 (CSV 업로드는 티커가 아니라 표시 이름이라 끔)."""
    if len(results) == 1:
        ss.live = load_quotes((results[0].ticker,)) if links else {}
        render_recent_bottom(results, opts)
        render_detail(results[0], links=links)
        return
    if links:  # 현재가가 바뀌는 부분만 1분마다 다시 그림
        st.fragment(render_live, run_every=LIVE_EVERY)(results, links)
    else:
        render_live(results, links)
    render_recent_bottom(results, opts)
    by = {a.ticker: a for a in results}
    if ss.get("detail_sel") not in by:
        ss.detail_sel = results[0].ticker
    st.selectbox("상세 보기", list(by), key="detail_sel", format_func=lambda t: by[t].title)
    render_detail(by[ss.detail_sel], links=links)


# ───────────────────────── 백테스트 ─────────────────────────

VIEW_MAIN, VIEW_BT = "📈 분석", "🧪 백테스트"
ss.setdefault("bt_symbols", "QQQ, SOXX, SOXL, KODEX 200, SK하이닉스")
ss.setdefault("bt_dates", "2018-12-24, 2019-05-31, 2020-03-20, 2022-10-14, 2025-04-08, 2026-11-20")
for _k in ("bt_symbols", "bt_dates"):  # 다른 화면에 다녀와도 입력값 유지
    ss[_k] = ss[_k]


def _parse_dates(text: str) -> tuple[list[pd.Timestamp], list[str]]:
    out, bad = [], []
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        try:
            out.append(pd.Timestamp(tok))
        except (ValueError, TypeError):
            bad.append(tok)
    return out, bad


def run_backtest() -> None:
    listings, _ = universe()
    found, missing = resolve_many(listings, ss.bt_symbols)
    dates, bad = _parse_dates(ss.bt_dates)
    ss.bt_missing = missing + [f"날짜 '{b}' (YYYY-MM-DD 형식)" for b in bad]
    eps: list[Episode] = []
    if found and dates:
        total = len(found) * len(dates)
        period = period_for(dates)  # 2018·2020 같은 옛 날짜면 10년치 이상
        bar = st.progress(0.0, text=f"시세를 가져오는 중... ({len(found)}종목, "
                          f"{ {'5y': '5년치', '10y': '10년치'}.get(period, '전체 기간')})")
        fetched = load_many([f.ticker for f in found], period)
        vix = load_close("^VIX", period)
        n = 0
        for it, (sym, ticker, df, err) in zip(found, fetched):
            name = it.name or ss.names.get(sym, "") or sym
            if err:
                eps += [Episode(ticker=sym, name=name, target=d, error=err) for d in dates]
                n += len(dates)
                continue
            bench_t = default_benchmark(ticker)
            bench = load_close(bench_t, period) if bench_t != ticker.upper() else None
            for d in dates:
                bar.progress(n / total, text=f"{name} · {d:%Y-%m} 저점 구간 분석 중... ({n + 1}/{total})")
                eps.append(evaluate(df, d, ticker=ticker, name=name, bench=bench, vix=vix))
                n += 1
        bar.empty()
    ss.bt_results = eps


def render_backtest() -> None:
    st.subheader("🧪 저점 구간 백테스트", anchor=False)
    st.caption("입력한 날짜 앞뒤 15거래일 안의 최저 종가를 '실제 저점'으로 잡고, 저점 40거래일 전부터 "
               "90거래일 후까지 매일 그날까지의 데이터만으로 다시 분석해 신호가 언제 나왔는지 확인합니다.")
    if ss.pop("bt_run", False):
        run_backtest()
    eps = ss.get("bt_results")
    if eps is None:
        st.info("왼쪽에서 종목과 날짜를 확인하고 **백테스트 실행**을 누르세요. "
                "종목 5개 × 날짜 2개 기준 1분 안팎 걸립니다.")
        return
    for m in ss.get("bt_missing", []):
        st.warning(f"찾지 못함: {m}")
    if not eps:
        return
    st.markdown("#### 결과 요약")
    st.dataframe(pd.DataFrame([bt_summary_row(e) for e in eps]), hide_index=True, width="stretch")
    with st.expander("판정 기준"):
        st.markdown(BT_CRITERIA)
    for ep in eps:
        head = f"{ep.name} · {ep.label}"
        if ep.error:
            st.warning(f"{head}: {ep.error}")
            continue
        title = (f"{BT_MARK[ep.bottom_verdict]} 저점 · {BT_MARK[ep.up_verdict]} 상승 — {head} "
                 f"(저점 {ep.low_date:%Y-%m-%d})")
        with st.expander(title):
            st.markdown(bt_markdown(ep))
            st.plotly_chart(build_backtest_figure(ep, theme=theme_type()), theme="streamlit",
                            config={"displayModeBar": False, "scrollZoom": False},
                            key=f"bt-{ep.ticker}-{ep.label}")


# ───────────────────────── 사이드바 ─────────────────────────

with st.sidebar:
    st.header("설정")
    view = st.segmented_control("화면", [VIEW_MAIN, VIEW_BT], default=VIEW_MAIN, required=True,
                                key="view")
    source = None
    upload = None
    if view == VIEW_BT:
        st.text_area("종목 (쉼표로 구분)", key="bt_symbols", height=80,
                     help="이름·6자리 코드·티커 모두 됩니다")
        st.text_input("저점 근처 날짜 (쉼표로 구분)", key="bt_dates",
                      help="YYYY-MM-DD. 이 날짜 앞뒤 15거래일 안의 최저 종가를 실제 저점으로 잡습니다")
        st.button("백테스트 실행", type="primary", width="stretch",
                  on_click=lambda: ss.update(bt_run=True))
        st.caption("시세는 날짜에 맞춰 5년·10년치(더 오래되면 전체)를 가져와 1시간 동안 캐시합니다. "
                   "결과는 다른 화면에 다녀와도 유지됩니다.")
    else:
        source = st.segmented_control("데이터", ["Yahoo Finance", "CSV 업로드"],
                                      default="Yahoo Finance", required=True)
    if source == "Yahoo Finance":
        st.markdown(f"**⭐ 내 종목** · {len(ss.watch)}개")
        if ss.watch:
            names = [name_of(t) for t in ss.watch]
            more = f" 외 {len(names) - 12}개" if len(names) > 12 else ""
            st.markdown("<span style='font-size:.9em'>" + " · ".join(names[:12]) + more
                        + "</span>", unsafe_allow_html=True)
        else:
            st.caption("비어 있습니다. 아래 버튼으로 종목을 추가하세요.")
        st.button("⭐ 내 종목 관리", width="stretch", on_click=_open_dialog, args=("manage",))
    elif source == "CSV 업로드":
        upload = st.file_uploader(
            "CSV 파일", type=["csv"],
            help="열: Date, Open, High, Low, Close, Volume (또는 일자, 시가, 고가, 저가, 종가, 거래량)",
        )
        st.text_input("표시할 이름", value="CSV", key="csv_name")

    if view == VIEW_MAIN:
        st.button("⚙️ 분석 옵션", width="stretch", on_click=_open_dialog, args=("options",))
        st.caption(options_summary())

    if source == "Yahoo Finance":
        st.button("분석하기", type="primary", width="stretch", on_click=_commit,
                  disabled=not ss.watch)
        icon, text = storage_status()
        st.caption(f"{icon} {text}")
        if ss.pop("just_saved", False):
            st.toast("watchlist.txt 에 저장했습니다", icon="✅")
        if ss.get("holdings_saved"):
            st.toast(ss.pop("holdings_saved") + " (비공개 Gist)", icon="💾")
        if ss.get("unknown_lines"):
            st.warning("watchlist.txt 에서 알아보지 못한 줄: " + ", ".join(ss.unknown_lines))
    elif source == "CSV 업로드":
        if st.button("CSV 분석하기", type="primary", width="stretch", disabled=upload is None):
            ss.csv_ran = True

    st.caption("현재가는 장중 1분마다 자동으로 바뀝니다 (국내 네이버 실시간, 해외 Yahoo). 신호 계산용 일봉은 장중 10분, "
               "장 밖에서는 1시간 동안 캐시합니다 (결과 위 '🔄 시세 새로고침'으로 바로 다시 받기). "
               "Yahoo 데이터는 15~20분 지연되거나 요청 제한으로 실패할 수 있습니다. 실패하면 CSV 업로드를 사용하세요.")
    _commit_sha = wf.detect_commit()
    st.caption(f"앱 버전 {APP_VERSION}" + (f" · 커밋 {_commit_sha}" if _commit_sha else ""))

if ss.get("dialog") == "manage" and source == "Yahoo Finance":
    manage_dialog()
elif ss.get("dialog") == "options" and view == VIEW_MAIN:
    options_dialog()

# 앱을 열면 내 종목을 한 번 자동으로 분석
if source == "Yahoo Finance" and "committed" not in ss and ss.watch:
    _commit()

# ───────────────────────── 본문 ─────────────────────────

st.title("주식·ETF 저점 / 상승 전환 스캐너", anchor=False)
st.caption("기술적 지표로 '저점 신호(매도세 소진)'와 '상승 전환 1~3단계'를 점검합니다. "
           "투자 조언이 아니며, 밸류에이션·실적·매크로는 별도로 확인하세요.")

if view == VIEW_BT:
    render_backtest()
    st.stop()


@st.cache_resource(show_spinner=False)
def _analysis_cache() -> dict:
    return {}


def analyze_jobs(jobs: list[tuple[str, str, pd.DataFrame]], period: str, bench_raw: str,
                 use_market: bool) -> list[Analysis]:
    """분석 (오늘 판단 + 저점 구간 추적 + 판단 2일 확인). 같은 시세·옵션이면 이전 결과를 재사용."""
    vix = load_close("^VIX", period) if use_market else None
    cache = _analysis_cache()
    if len(cache) > 1000:  # 종목 수 제한이 없어져 여유 있게
        cache.clear()
    results = []

    def key_of(ticker: str, name: str, df: pd.DataFrame) -> tuple:
        return (ticker, name, period, bench_raw or default_benchmark(ticker), use_market, len(df),
                df.index[-1], float(df["Close"].iloc[-1]), None if vix is None else vix.index[-1])

    todo = sum(1 for t, n, df in jobs if len(df) >= MIN_BARS and key_of(t, n, df) not in cache)
    bar = st.progress(0.0, text="분석 중...") if todo >= 8 else None
    for k, (ticker, name, df) in enumerate(jobs):
        if bar is not None:
            bar.progress(k / len(jobs), text=f"분석 중... {k + 1}/{len(jobs)} · {name or ticker}"
                                             " (같은 날 다시 열면 바로 나옵니다)")
        bench_t = bench_raw or default_benchmark(ticker)
        bench = load_close(bench_t, period) if use_market and bench_t != ticker.upper() else None
        key = key_of(ticker, name, df)
        if key in cache:
            results.append(cache[key])
            continue
        try:
            a = analyze_full(df, ticker=ticker, bench=bench, vix=vix, bench_name=bench_t, name=name)
            cache[key] = a
            results.append(a)
        except ValueError as e:
            if len(df) < MIN_BARS:  # 새로 상장한 종목
                st.info(f"{name or ticker}: 상장 후 {len(df)}거래일이라 아직 분석할 수 없습니다 "
                        f"({MIN_BARS}거래일부터 분석)")
            else:
                st.error(f"{name or ticker}: {e}")
    if bar is not None:
        bar.empty()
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
    opts = o
    results = analyze_jobs([(ss.csv_name.strip() or "CSV", "", df)], o["period"], o["bench"],
                           o["market"])
else:
    committed = ss.get("committed")
    opts = committed
    if not committed or not committed["tickers"]:
        st.info("왼쪽 메뉴의 **⭐ 내 종목 관리**에서 종목을 추가하고 **분석하기**를 누르세요. "
                "(모바일은 왼쪽 위 ›› 메뉴)")
        st.stop()
    if committed["tickers"] != ss.watch:
        st.caption("내 종목이 바뀌었습니다. **분석하기**를 누르면 새 목록으로 다시 분석합니다.")
    with st.spinner(f"시세를 가져오는 중... ({len(committed['tickers'])}종목)"):
        fetched = load_many(committed["tickers"], committed["period"])
        failed = [f"{name_of(s)}: {err}" for s, _, _, err in fetched if err]
        jobs = [(t, ss.names.get(s, ""), df) for s, t, df, err in fetched if not err]
        results = analyze_jobs(jobs, committed["period"], committed["bench"], committed["market"])
    if failed:
        with st.expander(f"⚠️ 시세를 가져오지 못한 종목 {len(failed)}개", expanded=len(failed) <= 3):
            for f in failed:
                st.caption(f)
    as_of = prices_as_of(committed["tickers"], committed["period"])
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.caption((f"일봉 {as_of:%m/%d %H:%M} 기준" if as_of is not None else "일봉")
               + " (저점·단계 신호 계산용) · 장중에는 10분, 장 밖에서는 1시간마다 새로 받습니다"
               + (" · ✅ 방금 새로 받았습니다" if ss.pop("prices_refreshed", False) else ""))
    c2.button("🔄 시세 새로고침", key="refresh_prices", width="stretch", on_click=_refresh_prices,
              args=(committed["tickers"], committed["period"]),
              help="저장해 둔 시세를 버리고 지금 다시 받아 분석합니다 (가격이 바뀐 종목은 다시 분석해 시간이 걸릴 수 있음)")

if results:
    render_results(results, opts, links=source == "Yahoo Finance")
    st.divider()
    st.caption(report.DISCLAIMER + " 기준값은 흔히 쓰는 경험칙이며 종목·시장에 따라 맞지 않을 수 있습니다.")
