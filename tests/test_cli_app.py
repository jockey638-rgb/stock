"""CLI 와 Streamlit 앱 스모크 테스트 (Yahoo·국내 목록·GitHub 호출은 가짜로 대체)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockscan import universe
from stockscan import watchlist_file as wf
from stockscan.__main__ import main
from stockscan.data import NaverSource, YahooSource
from helpers import from_returns, uptrend

APP = str(Path(__file__).resolve().parents[1] / "app.py")
DEFAULT_TXT = "005930.KS 삼성전자\n069500.KS KODEX 200\nSPY SPDR S&P 500 ETF\n"


@pytest.fixture
def fake_yahoo(monkeypatch, tmp_path):
    def history(self, symbol, period="3y"):
        if symbol == "^VIX":
            return from_returns(np.zeros(600), start=20.0)
        if symbol.endswith(".KQ") or symbol.startswith("NOPE"):
            return pd.DataFrame()
        return uptrend(seed=len(symbol))

    def korean(**kw):
        return [universe.Listing("000001.KS", "테스트전자", "코스피", "주식")], []

    monkeypatch.setattr(YahooSource, "history", history)
    monkeypatch.setattr(NaverSource, "history", lambda self, symbol, period="3y": pd.DataFrame())
    monkeypatch.setattr(universe, "fetch_korean_listings", korean)
    monkeypatch.setattr(universe, "search_yahoo",
                        lambda q, limit=8: [universe.Listing("AAPL", "Apple Inc.", "NASDAQ", "주식")])
    # 앱이 읽는 watchlist.txt 를 테스트용 임시 파일로
    path = tmp_path / "watchlist.txt"
    path.write_text(DEFAULT_TXT, encoding="utf-8")
    monkeypatch.setenv("STOCKSCAN_WATCHLIST", str(path))
    return path


@pytest.fixture(autouse=True)
def no_live(monkeypatch):
    """현재가(네이버·Yahoo)는 기본적으로 받지 않음 (장중에 테스트해도 결과가 같게)."""
    from stockscan import live
    monkeypatch.setattr(live, "live_quotes", lambda tickers, now=None, session=None: {})


@pytest.fixture(autouse=True)
def no_gist(monkeypatch):
    """보유 정보 Gist 는 기본적으로 빈 저장소로 (실제 GitHub 호출 안 함)."""
    from stockscan import holdings_store as hs
    monkeypatch.setattr(hs.GistHoldings, "read", lambda self: {})
    monkeypatch.setattr(hs.GistHoldings, "write", lambda self, holdings, meta=None: None)


@pytest.fixture
def fake_repo(monkeypatch):
    """GitHub 의 watchlist.txt 를 메모리로 흉내 낸다."""
    state = {"text": DEFAULT_TXT, "writes": 0, "fail_read": None, "problem": None, "fail_write": None,
             "messages": []}

    def read(self):
        if state["fail_read"]:
            raise wf.StoreError(state["fail_read"])
        return state["text"], "sha"

    def write(self, text, message=""):
        if state["fail_write"]:
            raise wf.StoreError(state["fail_write"])
        state["text"] = text
        state["writes"] += 1
        state["messages"].append(message)

    monkeypatch.setattr(wf.RepoFile, "read", read)
    monkeypatch.setattr(wf.RepoFile, "write", write)
    monkeypatch.setattr(wf.RepoFile, "check", lambda self: state["problem"])
    return state


def sort_list(at):
    """'⭐ 내 종목' 끌어서 순서 바꾸는 목록 (커스텀 컴포넌트)."""
    return next((e for e in at.get("bidi_component") if e.proto.id.endswith("-watch_sort")), None)


def sort_items(at) -> list[str]:
    return [it["t"] for it in json.loads(sort_list(at).proto.json)["items"]]


def fire(at, name: str, value: dict):
    """목록 컴포넌트가 브라우저에서 보내는 상태 값(끌어서 놓기 'order', 삭제 'remove')을 흉내 낸다."""
    import time
    cid = sort_list(at).proto.id
    sent = getattr(at, "_sort_state", {})
    sent = {**sent, name: {**value, "at": time.time()}}  # 브라우저처럼 지금까지 보낸 값 전체를 보냄
    at._sort_state = sent
    tree = at._tree
    states = tree.get_widget_states

    def with_state():
        ws = states()
        w = ws.widgets.add()
        w.id = cid
        w.json_value = json.dumps(sent)
        return ws

    tree.get_widget_states = with_state
    return at.run()


def drag(at, order: list[str]):
    return fire(at, "order", {"order": order})


def remove(at, ticker: str):
    return fire(at, "remove", {"t": ticker})


def move_up(at, ticker: str):
    w = list(at.session_state["watch"])
    i = w.index(ticker)
    w[i - 1], w[i] = w[i], w[i - 1]
    return drag(at, w)


def test_cli_csv(tmp_path, capsys):
    path = tmp_path / "x.csv"
    uptrend().rename_axis("Date").to_csv(path)
    assert main(["--csv", str(path), "--no-market"]) == 0
    assert "종합 판단" in capsys.readouterr().out


def test_cli_json_with_fake_yahoo(fake_yahoo, capsys):
    assert main(["005930", "SPY", "NOPE", "--json"]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert [d["ticker"] for d in data] == ["005930.KS", "SPY"]
    assert "NOPE" in captured.err


def _app(secrets: dict | None = None):
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in (secrets or {}).items():
        at.secrets[k] = v
    return at.run()


def click(at, label=None, key=None):
    btn = next((b for b in at.button if (key and b.key == key) or (label and b.label == label)), None)
    assert btn is not None, [(b.label, b.key) for b in at.button]
    return btn.click().run()


def test_app_opens_with_file_and_auto_analyzes(fake_yahoo):
    at = _app()
    assert not at.exception, at.exception
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]
    assert any("요약 · 3종목" in m.value for m in at.markdown)
    assert at.selectbox(key="detail_sel").value == "005930.KS"
    assert any("읽기 전용" in c.value for c in at.caption)


def test_detail_selection_switches_chart(fake_yahoo):
    at = _app()
    at.selectbox(key="detail_sel").set_value("SPY").run()
    assert not at.exception, at.exception
    assert any("SPDR S&P 500 ETF (SPY)" in s.value for s in at.subheader)


def test_name_only_lines_and_unknown_lines(fake_yahoo):
    fake_yahoo.write_text("리노공업\n테스트전자\nKODEX 200\n없는종목\nNOPE1 실패종목\n", encoding="utf-8")
    at = _app()
    assert not at.exception, at.exception
    assert at.session_state["watch"] == ["058470.KQ", "000001.KS", "069500.KS", "NOPE1"]
    assert any("없는종목" in w.value for w in at.warning)
    assert any("가져오지 못한 종목 1개" in e.label for e in at.expander)  # NOPE1


def test_manage_dialog_search_add_move_remove_undo(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    assert not at.exception, at.exception
    at.text_input(key="dlg_query").set_value("테스트").run()
    at = click(at, key="dlg-add-000001.KS")
    assert at.session_state["watch"][-1] == "000001.KS"
    assert at.session_state["names"]["000001.KS"] == "테스트전자"

    at.text_input(key="dlg_query").set_value("apple").run()
    assert any(b.key == "dlg-add-AAPL" for b in at.button)

    at.text_area(key="dlg_direct").set_value("000660").run()
    at = click(at, key="dlg-direct-add")
    assert "000660.KS" in at.session_state["watch"]

    at = move_up(at, "000001.KS")
    w = at.session_state["watch"]
    assert w.index("000001.KS") < w.index("SPY")

    at = remove(at, "069500.KS")
    assert "069500.KS" not in at.session_state["watch"]
    at = click(at, key="dlg-undo")
    assert "069500.KS" in at.session_state["watch"]
    assert not at.exception, at.exception


def test_close_without_token_keeps_changes_but_warns(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    at = remove(at, "SPY")
    at = click(at, key="dlg-done")
    assert at.session_state["dialog"] is None
    assert at.session_state["watch"] == ["005930.KS", "069500.KS"]
    assert any("GITHUB_TOKEN 이 없어" in c.value for c in at.caption)
    assert fake_yahoo.read_text(encoding="utf-8") == DEFAULT_TXT  # 로컬 파일은 건드리지 않음


TOSS_LIST = ("삼성전기, LG이노텍, 효성중공업, HD현대일렉트릭, 일진전기, 삼양식품, 아모레퍼시픽, "
             "에이피알, 달바글로벌, 리노공업, ISC, LIG디펜스앤에어로스페이스")


def test_bulk_add_by_names_with_undo(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    at.text_area(key="dlg_direct").set_value(TOSS_LIST + ", 삼성전자, 없는종목명").run()
    at = click(at, key="dlg-direct-add")
    assert not at.exception, at.exception
    w = at.session_state["watch"]
    assert w[3:] == ["009150.KS", "011070.KS", "298040.KS", "267260.KS", "103590.KS", "003230.KS",
                     "090430.KS", "278470.KS", "483650.KS", "058470.KQ", "095340.KQ", "079550.KS"]
    assert any("12개 추가" in s.value for s in at.success)
    assert any("없는종목명" in x.value for x in at.warning)
    assert any("이미 있는 종목 1개" in c.value for c in at.caption)
    at = click(at, key="dlg-undo")
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]


def test_bulk_add_has_no_item_limit(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    codes = ", ".join(f"{i:06d}" for i in range(100001, 100061))  # 60개
    at.text_area(key="dlg_direct").set_value(codes).run()
    at = click(at, key="dlg-direct-add")
    assert len(at.session_state["watch"]) == 63  # 기존 3 + 60, 제한 없음
    assert not any("넣지 못했습니다" in x.value for x in at.warning)
    assert any("내 종목** · 63개" in m.value for m in at.markdown)


def test_options_dialog_applies_and_reanalyzes(fake_yahoo):
    at = click(_app(), "⚙️ 분석 옵션")
    next(s for s in at.selectbox if s.label == "기간").set_value("5y").run()
    next(c for c in at.checkbox if c.label.startswith("시장 지표")).uncheck().run()
    at = click(at, "적용")
    assert not at.exception, at.exception
    assert at.session_state["opt"] == {"period": "5y", "bench": "", "market": False}
    assert at.session_state["committed"]["period"] == "5y"
    assert any("기간 5년" in c.value and "안 씀" in c.value for c in at.caption)
    at = click(at, "분석하기")
    assert at.session_state["opt"]["period"] == "5y"


def test_repo_mode_saves_each_change_immediately(fake_yahoo, fake_repo):
    secrets = {"GITHUB_TOKEN": "tok"}
    at = _app(secrets)
    assert any("바로 GitHub 에 자동 저장" in c.value for c in at.caption)
    at = click(at, "⭐ 내 종목 관리")
    at = remove(at, "SPY")
    assert fake_repo["writes"] == 1 and "SPY" not in fake_repo["text"]  # 팝업을 닫지 않아도 저장
    at.text_area(key="dlg_direct").set_value("리노공업").run()
    at = click(at, key="dlg-direct-add")
    assert fake_repo["writes"] == 2 and "058470.KQ 리노공업" in fake_repo["text"]
    at = move_up(at, "058470.KQ")
    assert fake_repo["writes"] == 3
    assert fake_repo["messages"] == ["내 종목 삭제: SPDR S&P 500 ETF (앱에서 수정)",
                                     "내 종목 추가: 리노공업 (앱에서 수정)",
                                     "내 종목 순서 변경 (앱에서 수정)"]
    assert any("저장됨" in m.value for m in at.markdown)
    # 팝업을 닫지 않고 새로고침(새 세션)해도, 다른 기기에서 열어도 같은 목록
    at2 = _app(secrets)
    assert at2.session_state["watch"] == ["005930.KS", "058470.KQ", "069500.KS"]
    # 바뀐 게 없으면 닫을 때 다시 저장하지 않음
    at2 = click(click(at2, "⭐ 내 종목 관리"), key="dlg-done")
    assert fake_repo["writes"] == 3


def test_drag_to_reorder_saves_and_can_undo(fake_yahoo, fake_repo):
    at = click(_app({"GITHUB_TOKEN": "tok"}), "⭐ 내 종목 관리")
    assert sort_items(at) == ["005930.KS", "069500.KS", "SPY"]
    assert any("잡고 위아래로 끌면" in c.value for c in at.caption)
    assert not any(b.key and str(b.key).startswith(("up-", "dn-", "del-")) for b in at.button)
    at = drag(at, ["SPY", "005930.KS", "069500.KS"])
    assert not at.exception, at.exception
    assert at.session_state["watch"] == ["SPY", "005930.KS", "069500.KS"]
    assert sort_items(at) == ["SPY", "005930.KS", "069500.KS"]
    assert fake_repo["writes"] == 1 and fake_repo["messages"] == ["내 종목 순서 변경 (앱에서 수정)"]
    assert fake_repo["text"].index("SPY") < fake_repo["text"].index("005930.KS")
    at = drag(at, ["SPY", "005930.KS"])  # 목록 구성이 다르면 무시
    assert at.session_state["watch"] == ["SPY", "005930.KS", "069500.KS"] and fake_repo["writes"] == 1
    at = click(at, key="dlg-undo")
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"] and fake_repo["writes"] == 2
    at = drag(at, ["SPY", "005930.KS", "069500.KS"])  # 되돌린 뒤 같은 순서로 다시 끌어도 반영
    assert at.session_state["watch"] == ["SPY", "005930.KS", "069500.KS"] and fake_repo["writes"] == 3
    at = remove(at, "069500.KS")
    assert at.session_state["watch"] == ["SPY", "005930.KS"] and "069500.KS" not in fake_repo["text"]
    at = click(at, key="dlg-undo")
    at = drag(at, ["005930.KS", "SPY", "069500.KS"])  # 예전에 보낸 삭제 값이 다시 적용되지 않음
    assert at.session_state["watch"] == ["005930.KS", "SPY", "069500.KS"]


def test_repo_search_add_and_undo_save_immediately(fake_yahoo, fake_repo):
    at = click(_app({"GITHUB_TOKEN": "tok"}), "⭐ 내 종목 관리")
    at.text_input(key="dlg_query").set_value("테스트").run()
    at = click(at, key="dlg-add-000001.KS")
    assert "000001.KS 테스트전자" in fake_repo["text"]
    at = remove(at, "069500.KS")
    at = click(at, key="dlg-undo")
    assert fake_repo["writes"] == 3 and "069500.KS" in fake_repo["text"]


def test_repo_without_write_permission_warns_before_editing(fake_yahoo, fake_repo):
    fake_repo["problem"] = "토큰에 저장소 쓰기 권한이 없습니다 (public_repo 또는 Contents: Read and write 필요)"
    at = _app({"GITHUB_TOKEN": "tok"})
    assert any("저장되지 않습니다" in c.value and "쓰기 권한" in c.value for c in at.caption)
    at = click(at, "⭐ 내 종목 관리")
    assert any("새로고침하면 바꾼 내용이 사라집니다" in e.value for e in at.error)


def test_repo_save_failure_shows_error_and_retry(fake_yahoo, fake_repo):
    fake_repo["fail_write"] = "토큰에 저장소 쓰기 권한이 없습니다"
    at = click(_app({"GITHUB_TOKEN": "tok"}), "⭐ 내 종목 관리")
    at = remove(at, "SPY")
    assert fake_repo["writes"] == 0
    assert any("저장 실패" in e.value for e in at.error)
    assert any("저장 안 됨" in m.value for m in at.markdown)
    fake_repo["fail_write"] = None
    at = click(at, key="dlg-retry")
    assert fake_repo["writes"] == 1 and "SPY" not in fake_repo["text"]
    assert not at.error


def test_repo_read_failure_uses_deployed_file(fake_yahoo, fake_repo):
    fake_repo["fail_read"] = "GitHub 토큰이 올바르지 않거나 만료되었습니다"
    at = _app({"GITHUB_TOKEN": "bad"})
    assert not at.exception, at.exception
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]
    assert any("배포된 파일을 사용 중" in c.value for c in at.caption)


def test_password_protects_editing(fake_yahoo, fake_repo):
    secrets = {"GITHUB_TOKEN": "tok", "APP_PASSWORD": "1234"}
    at = click(_app(secrets), "⭐ 내 종목 관리")
    assert sort_list(at) is None
    at.text_input(key="dlg_pw").set_value("wrong").run()
    at = click(at, "확인")
    assert any("맞지 않습니다" in e.value for e in at.error)
    at.text_input(key="dlg_pw").set_value("1234").run()
    at = click(at, "확인")
    assert at.session_state["unlocked"] is True
    assert sort_items(at) == ["005930.KS", "069500.KS", "SPY"]


def test_backtest_view_runs(fake_yahoo):
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["view"] = "🧪 백테스트"
    at.run()
    assert not at.exception, at.exception
    assert any("백테스트 실행" in i.value for i in at.info)
    at.text_area(key="bt_symbols").set_value("SPY, 테스트전자, 없는종목")
    at.text_input(key="bt_dates").set_value("2023-06-01, 날짜아님")
    at = click(at.run(), "백테스트 실행")
    assert not at.exception, at.exception
    eps = at.session_state["bt_results"]
    assert [e.ticker for e in eps] == ["SPY", "000001.KS"]
    assert all(not e.error and e.low_date is not None for e in eps)
    assert any("없는종목" in w.value for w in at.warning)
    assert any("날짜아님" in w.value for w in at.warning)
    assert any("결과 요약" in m.value for m in at.markdown)
    assert len(at.expander) >= 3  # 판정 기준 + 종목별


def test_recent_10_day_bottom_signal_button(fake_yahoo):
    at = _app()
    at = click(at, "📊 최근 10일 저점 신호 % 보기")
    assert not at.exception, at.exception
    table = next(d for d in at.dataframe if "변화" in d.value.columns)
    df = table.value
    date_cols = [c for c in df.columns if c not in ("이름", "변화")]
    assert len(date_cols) == 10 and list(df["이름"]) == ["삼성전자", "KODEX 200", "SPDR S&P 500 ETF"]
    # 값은 0~100 (%). 마지막 날 값이 현재 분석 점수와 같은지는 test_backtest 에서 확인
    assert all(0 <= v <= 100 for c in date_cols for v in df[c].dropna())
    assert df["변화"].str.endswith("%p").all()
    # 그래프로 보기: 종목별 작은 패널 + 50% 기준선
    at.segmented_control(key="recent_bottom_view").set_value("그래프").run()
    assert not at.exception, at.exception
    assert not any("변화" in d.value.columns for d in at.dataframe)
    fig = json.loads(at.get("plotly_chart")[0].proto.spec)
    titles = [a["text"] for a in fig["layout"]["annotations"]]
    assert len(titles) == 3 and all(t.endswith("%") for t in titles)
    at.segmented_control(key="recent_bottom_view").set_value("표").run()
    assert any("변화" in d.value.columns for d in at.dataframe)
    at = click(at, "📊 최근 10일 저점 신호 % 숨기기")
    assert not any("변화" in d.value.columns for d in at.dataframe)


def test_summary_columns_and_toss_link_in_detail(fake_yahoo):
    at = _app()
    summary = next(d for d in at.dataframe if "20일선" in d.value.columns).value
    assert list(summary.columns[:4]) == ["이름", "토스", "저점", "20일선"]
    assert list(summary["토스"]) == ["https://www.tossinvest.com/stocks/A005930/order",
                                     "https://www.tossinvest.com/stocks/A069500/order",
                                     "https://www.tossinvest.com/stocks/SPY/order"]
    assert {"60일선", "단계", "현재가", "등락률"} <= set(summary.columns)
    assert all(isinstance(v, float) for v in summary["등락률"])
    assert all(len(v.split(" · ")) == 3 and all("/" in x for x in v.split(" · ")) for v in summary["단계"])
    assert list(summary["수익"]) == ["-", "-", "-"]  # 보유 정보 없음 (토큰 없으면 열도 숨김)
    assert all(isinstance(v, float) for v in summary["20일선"]) and all(isinstance(v, float) for v in summary["60일선"])
    buttons = at.get("link_button")
    assert [b.proto.url for b in buttons] == ["https://www.tossinvest.com/stocks/A005930/order"]
    at.selectbox(key="detail_sel").set_value("SPY").run()
    assert at.get("link_button")[0].proto.url.endswith("/stocks/SPY/order")


@pytest.fixture
def fake_holdings(monkeypatch):
    """비공개 Gist 대신 메모리."""
    from stockscan import holdings_store as hs
    state = {"data": {"005930.KS": {"q": 10.0, "p": 100.0}, "SPY": {"p": 50.0}}, "writes": 0,
             "meta": {"total_asset": 10000.0, "total_asset_at": "2026-11-28", "cash": 500.0}}

    def read(self):
        self.meta = dict(state["meta"])
        return dict(state["data"])
    monkeypatch.setattr(hs.GistHoldings, "read", read)

    def write(self, holdings, meta=None):
        state["data"] = hs.clean(holdings)
        if meta is not None:
            state["meta"] = hs.clean_meta(meta)
        state["writes"] += 1
    monkeypatch.setattr(hs.GistHoldings, "write", write)
    return state


def summary_of(at):
    return next(d for d in at.dataframe if "20일선" in d.value.columns)


def test_holdings_shown_without_password_and_saved_to_gist(fake_yahoo, fake_repo, fake_holdings):
    secrets = {"GITHUB_TOKEN": "tok", "APP_PASSWORD": "1234"}
    at = _app(secrets)
    assert not at.exception, at.exception
    assert at.session_state["holdings"] == {"005930.KS": {"q": 10.0, "p": 100.0}, "SPY": {"p": 50.0}}
    tbl = summary_of(at)
    assert {"매입가", "현재가", "수익"} <= set(tbl.proto.column_order)  # 비밀번호 없이 바로 보임
    row = tbl.value.iloc[0]
    assert row["매입가"] == "100.00" and row["수익"].startswith(f"{(row['현재가'] / 100 - 1) * 100:+.2f}%")
    assert "(" in row["수익"] and "(" not in tbl.value.iloc[2]["수익"]  # 수량 없으면 금액 없이 %만
    assert tbl.value.iloc[1]["수익"] == "-"
    assert any("💰 보유 10주 · 매입가" in c.value and "매입금액 1,000" in c.value for c in at.caption)
    assert {"매입금액", "평가금액"} <= set(tbl.proto.column_order)
    assert row["매입금액"] == "1,000" and row["평가금액"].replace(",", "").replace(".", "").isdigit()
    assert tbl.value.iloc[2]["매입금액"] == "-"  # 수량이 없으면 금액 없음
    totals = next(m.value for m in at.markdown if m.value.startswith("**💰 합계**"))
    assert "| 총자산 |" in totals and "**10,000원**" in totals and "| 매입금액 |" in totals
    assert "1,000원" in totals and "그 외 (현금·상품 등)" in totals and "평가손익" in totals
    assert not any("매입가·수익 보기" in b.label for b in at.button)
    # 요약 표 위 계좌: 총자산 · 위험자산 · 추가 한도(10,000 × 70% − 평가금액) · 주문가능 현금 · 바로 투자 가능
    assert any(m.value == "#### 💼 계좌" for m in at.markdown)
    cards = next(m.value for m in at.markdown if "위험자산 추가 한도" in m.value)
    val = 10 * row["현재가"]
    assert "10,000원" in cards and "11/28 입력" in cards and f"{val:,.0f}원" in cards
    assert f"{7000 - val:,.0f}원" in cards and "500원" in cards and "바로 투자 가능" in cards
    assert f"비중 {val / 100:.1f}%" in cards
    # 고치기는 비밀번호 (APP_PASSWORD 설정 시)
    at = click(at, "⭐ 내 종목 관리")
    assert not any(t.key == "dlg_hold_bulk" for t in at.text_area)
    at.text_input(key="dlg_pw").set_value("1234").run()
    at = click(at, "확인")
    at.text_area(key="dlg_hold_bulk").set_value("069500 3 30000\nNOPE 1 1").run()
    at = click(at, key="dlg-hold-bulk")
    assert fake_holdings["writes"] == 1 and fake_holdings["data"]["069500.KS"] == {"q": 3.0, "p": 30000.0}
    assert any("1종목" in x.value for x in at.success) and any("NOPE 1 1" in w.value for w in at.warning)
    at.number_input(key="dlg_total_asset").set_value(20000.0).run()
    meta = fake_holdings["meta"]
    assert meta["total_asset"] == 20000.0 and meta["cash"] == 500.0 and fake_holdings["writes"] == 2
    assert meta["total_asset_at"] != "2026-11-28" and len(meta["total_asset_at"]) == 10  # 오늘 날짜
    at.number_input(key="dlg_cash").set_value(0.0).run()
    assert "cash" not in fake_holdings["meta"] and fake_holdings["writes"] == 3
    # 공개 watchlist.txt 에는 보유 정보가 들어가지 않음
    at = remove(at, "SPY")
    assert "SPY" not in fake_repo["text"] and "30000" not in fake_repo["text"] and "100" not in fake_repo["text"]


def test_holdings_need_github_token(fake_yahoo):
    at = _app()
    assert "매입가" not in summary_of(at).proto.column_order
    at = click(at, "⭐ 내 종목 관리")
    assert any("GITHUB_TOKEN(gist 권한)" in c.value for c in at.caption)
    assert not any(t.key == "dlg_hold_bulk" for t in at.text_area)


def test_analysis_is_cached_between_reruns(fake_yahoo, monkeypatch):
    from stockscan import timing

    calls = []
    real = timing.analyze_full

    def counting(*a, **k):
        calls.append(k.get("ticker"))
        return real(*a, **k)

    monkeypatch.setattr(timing, "analyze_full", counting)
    at = _app()
    first = len(calls)
    assert first == 3
    at = click(at, "분석하기")
    at.selectbox(key="detail_sel").set_value("SPY").run()
    assert len(calls) == first  # 같은 시세·옵션이면 다시 계산하지 않음
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]


def test_refresh_button_fetches_prices_again(fake_yahoo, monkeypatch):
    fetched = []
    real = YahooSource.history

    def counting(self, symbol, period="3y"):
        fetched.append(symbol)
        return real(self, symbol, period)

    monkeypatch.setattr(YahooSource, "history", counting)
    at = _app()
    first = [s for s in fetched if not s.startswith("^")]
    assert sorted(first) == ["005930.KS", "069500.KS", "SPY"]
    assert any(c.value.startswith("일봉 ") and " 기준" in c.value for c in at.caption)
    at.selectbox(key="detail_sel").set_value("SPY").run()
    assert len([s for s in fetched if not s.startswith("^")]) == 3  # 다시 그려도 캐시 사용
    at = click(at, key="refresh_prices")
    assert not at.exception, at.exception
    assert len([s for s in fetched if not s.startswith("^")]) == 6  # 새로고침하면 다시 받음
    assert fetched.count("^VIX") == 2  # VIX 도 다시
    assert any("방금 새로 받았습니다" in c.value for c in at.caption)


def test_live_prices_update_summary_account_and_detail(fake_yahoo, fake_repo, fake_holdings, monkeypatch):
    from stockscan import live
    quotes = {"005930.KS": live.Quote(250.0, 200.0, "2026-12-02T10:15:00+09:00", "네이버")}
    asked = []

    def fake(tickers, now=None, session=None):
        asked.append(list(tickers))
        return dict(quotes)
    monkeypatch.setattr(live, "live_quotes", fake)
    at = _app({"GITHUB_TOKEN": "tok"})
    assert not at.exception, at.exception
    assert asked and asked[0] == ["005930.KS", "069500.KS", "SPY"]
    row = summary_of(at).value.iloc[0]
    assert row["현재가"] == 250.0 and row["등락률"] == 25.0  # 전일 200 → 250
    assert row["평가금액"] == "2,500" and row["수익"].startswith("+150.00%")  # 10주 × 250, 매입가 100
    assert any("현재가 " in c.value and "1/3종목 실시간 (네이버)" in c.value for c in at.caption)
    cards = next(m.value for m in at.markdown if "위험자산 추가 한도" in m.value)
    assert "2,500원" in cards and "비중 25.0%" in cards  # 총자산 10,000 대비
    assert any(c.value.startswith("현재가 250.00") and "10:15 네이버" in c.value for c in at.caption)
    other = summary_of(at).value.iloc[1]
    assert other["현재가"] != 250.0  # 현재가가 없는 종목은 일봉 종가


def test_no_live_prices_outside_market_hours(fake_yahoo):
    at = _app()
    assert any("장이 열린 종목이 없어" in c.value for c in at.caption)


def test_verdict_styles_cover_all_codes():
    import ast
    src = Path(APP).read_text(encoding="utf-8")
    styles = ast.literal_eval(src.split("VERDICT_STYLE = ", 1)[1].split("\n}\n", 1)[0] + "\n}")
    from stockscan.timing import RANK
    assert set(RANK) <= set(styles)



def test_backtest_default_dates():
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_data.clear(); st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["view"] = "🧪 백테스트"
    at.run()
    assert at.session_state["bt_dates"] == ("2018-12-24, 2019-05-31, 2020-03-20, "
                                            "2022-10-14, 2025-04-08, 2026-11-20")
