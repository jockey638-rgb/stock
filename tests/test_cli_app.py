"""CLI 와 Streamlit 앱 스모크 테스트 (Yahoo·국내 목록·GitHub 호출은 가짜로 대체)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockscan import universe
from stockscan import watchlist_file as wf
from stockscan.__main__ import main
from stockscan.data import YahooSource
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
    monkeypatch.setattr(universe, "fetch_korean_listings", korean)
    monkeypatch.setattr(universe, "search_yahoo",
                        lambda q, limit=8: [universe.Listing("AAPL", "Apple Inc.", "NASDAQ", "주식")])
    # 앱이 읽는 watchlist.txt 를 테스트용 임시 파일로
    path = tmp_path / "watchlist.txt"
    path.write_text(DEFAULT_TXT, encoding="utf-8")
    monkeypatch.setenv("STOCKSCAN_WATCHLIST", str(path))
    return path


@pytest.fixture
def fake_repo(monkeypatch):
    """GitHub 의 watchlist.txt 를 메모리로 흉내 낸다."""
    state = {"text": DEFAULT_TXT, "writes": 0, "fail_read": None}

    def read(self):
        if state["fail_read"]:
            raise wf.StoreError(state["fail_read"])
        return state["text"], "sha"

    def write(self, text, message=""):
        state["text"] = text
        state["writes"] += 1

    monkeypatch.setattr(wf.RepoFile, "read", read)
    monkeypatch.setattr(wf.RepoFile, "write", write)
    return state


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

    at = click(at, key="up-000001.KS")
    w = at.session_state["watch"]
    assert w.index("000001.KS") < w.index("SPY")

    at = click(at, key="del-069500.KS")
    assert "069500.KS" not in at.session_state["watch"]
    at = click(at, key="dlg-undo")
    assert "069500.KS" in at.session_state["watch"]
    assert not at.exception, at.exception


def test_close_without_token_keeps_changes_but_warns(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    at = click(at, key="del-SPY")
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


def test_bulk_add_respects_limit_of_50(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    codes = ", ".join(f"{i:06d}" for i in range(100001, 100061))  # 60개
    at.text_area(key="dlg_direct").set_value(codes).run()
    at = click(at, key="dlg-direct-add")
    assert len(at.session_state["watch"]) == 50
    assert any("넣지 못했습니다" in x.value and "13개" in x.value for x in at.warning)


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


def test_repo_mode_saves_txt_on_close(fake_yahoo, fake_repo):
    secrets = {"GITHUB_TOKEN": "tok"}
    at = _app(secrets)
    assert any("GitHub 에 자동 저장" in c.value for c in at.caption)
    at = click(at, "⭐ 내 종목 관리")
    at = click(at, key="del-SPY")
    at.text_area(key="dlg_direct").set_value("리노공업").run()
    at = click(at, key="dlg-direct-add")
    assert fake_repo["writes"] == 0  # 팝업을 닫기 전에는 저장하지 않음
    at = click(at, key="dlg-done")
    assert fake_repo["writes"] == 1
    assert "058470.KQ 리노공업" in fake_repo["text"] and "SPY" not in fake_repo["text"]
    # 다른 기기(새 세션)에서도 같은 목록
    at2 = _app(secrets)
    assert at2.session_state["watch"] == ["005930.KS", "069500.KS", "058470.KQ"]
    # 바뀐 게 없으면 다시 저장하지 않음
    at2 = click(click(at2, "⭐ 내 종목 관리"), key="dlg-done")
    assert fake_repo["writes"] == 1


def test_repo_read_failure_uses_deployed_file(fake_yahoo, fake_repo):
    fake_repo["fail_read"] = "GitHub 토큰이 올바르지 않거나 만료되었습니다"
    at = _app({"GITHUB_TOKEN": "bad"})
    assert not at.exception, at.exception
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]
    assert any("배포된 파일을 사용 중" in c.value for c in at.caption)


def test_password_protects_editing(fake_yahoo, fake_repo):
    secrets = {"GITHUB_TOKEN": "tok", "APP_PASSWORD": "1234"}
    at = click(_app(secrets), "⭐ 내 종목 관리")
    assert not any(b.key and str(b.key).startswith("del-") for b in at.button)
    at.text_input(key="dlg_pw").set_value("wrong").run()
    at = click(at, "확인")
    assert any("맞지 않습니다" in e.value for e in at.error)
    at.text_input(key="dlg_pw").set_value("1234").run()
    at = click(at, "확인")
    assert at.session_state["unlocked"] is True
    assert any(b.key == "del-SPY" for b in at.button)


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
    at = click(at, "📊 최근 10일 저점 신호 % 숨기기")
    assert not any("변화" in d.value.columns for d in at.dataframe)
