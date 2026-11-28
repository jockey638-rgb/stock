"""CLI 와 Streamlit 앱 스모크 테스트 (Yahoo·국내 목록·GitHub 호출은 가짜로 대체)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockscan import universe
from stockscan.__main__ import main
from stockscan.data import YahooSource
from stockscan.watchlist_store import GistStore
from helpers import from_returns, uptrend

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def fake_yahoo(monkeypatch):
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


@pytest.fixture
def fake_gist(monkeypatch):
    """GistStore 를 메모리 저장소로 바꾼다. 반환값 dict 의 'items' 가 저장 내용."""
    saved: dict = {"items": None, "saves": 0}

    def load(self):
        return None if saved["items"] is None else [dict(i) for i in saved["items"]]

    def save(self, items):
        saved["items"] = [dict(i) for i in items]
        saved["saves"] += 1

    monkeypatch.setattr(GistStore, "load", load)
    monkeypatch.setattr(GistStore, "save", save)
    return saved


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


def click(at, label):
    btn = next((b for b in at.button if b.label == label), None)
    assert btn is not None, [b.label for b in at.button]
    return btn.click().run()


def test_app_initial_screen(fake_yahoo):
    at = _app()
    assert not at.exception, at.exception
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]
    assert any("내 종목 관리" in i.value for i in at.info)
    assert any("이 브라우저에만" in c.value for c in at.caption)


def test_app_analyze_default_list(fake_yahoo):
    at = click(_app(), "분석하기")
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert [t.label for t in at.tabs] == ["삼성전자", "KODEX 200", "SPDR S&P 50…"]


def test_manage_dialog_search_add_move_remove_undo(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    assert not at.exception, at.exception
    at.text_input(key="dlg_query").set_value("테스트").run()
    next(b for b in at.button if b.key == "dlg-add-000001.KS").click().run()
    assert at.session_state["watch"][-1] == "000001.KS"
    assert at.session_state["names"]["000001.KS"] == "테스트전자"

    # 영문 검색은 Yahoo 결과도 합쳐서 보여 줌
    at.text_input(key="dlg_query").set_value("apple").run()
    assert any(b.key == "dlg-add-AAPL" for b in at.button)

    # 직접 입력 (6자리 코드는 내장 목록의 티커로 바뀜)
    at.text_area(key="dlg_direct").set_value("000660").run()
    next(b for b in at.button if b.key == "dlg-direct-add").click().run()
    assert "000660.KS" in at.session_state["watch"]

    next(b for b in at.button if b.key == "up-000001.KS").click().run()
    w = at.session_state["watch"]
    assert w.index("000001.KS") < w.index("SPY")

    next(b for b in at.button if b.key == "del-069500.KS").click().run()
    assert "069500.KS" not in at.session_state["watch"]
    next(b for b in at.button if b.key == "dlg-undo").click().run()
    assert "069500.KS" in at.session_state["watch"]
    assert not at.exception, at.exception


def test_options_dialog_applies_and_reanalyzes(fake_yahoo):
    at = click(_app(), "분석하기")
    at = click(at, "⚙️ 분석 옵션")
    at.selectbox[0].set_value("5y").run()
    at.checkbox[0].uncheck().run()
    at = click(at, "적용")
    assert not at.exception, at.exception
    assert at.session_state["opt"] == {"period": "5y", "bench": "", "market": False}
    assert at.session_state["committed"]["period"] == "5y"
    assert any("기간 5년" in c.value and "안 씀" in c.value for c in at.caption)
    # 옵션 팝업을 닫은 뒤에도 값이 유지됨 (다른 버튼을 눌러 다시 그려도)
    at = click(at, "분석하기")
    assert at.session_state["opt"]["period"] == "5y"


def test_permanent_storage_roundtrip(fake_yahoo, fake_gist):
    secrets = {"GITHUB_TOKEN": "tok"}
    at = _app(secrets)
    assert at.session_state["mode"] == "remote"
    assert any("영구 저장 중" in c.value for c in at.caption)
    at = click(at, "⭐ 내 종목 관리")
    next(b for b in at.button if b.key == "del-SPY").click().run()
    assert fake_gist["items"] == [{"t": "005930.KS", "n": "삼성전자"}, {"t": "069500.KS", "n": "KODEX 200"}]

    # 새 세션(다른 기기)에서 열어도 같은 목록이 불러와지고 자동 분석됨
    at2 = _app(secrets)
    assert not at2.exception, at2.exception
    assert at2.session_state["watch"] == ["005930.KS", "069500.KS"]
    assert [t.label for t in at2.tabs] == ["삼성전자", "KODEX 200"]


def test_password_protects_editing(fake_yahoo, fake_gist):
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


def test_remote_failure_falls_back_to_browser(fake_yahoo, monkeypatch):
    from stockscan.watchlist_store import StoreError

    def broken(self):
        raise StoreError("GitHub 토큰이 올바르지 않거나 만료되었습니다")

    monkeypatch.setattr(GistStore, "load", broken)
    at = _app({"GITHUB_TOKEN": "bad"})
    assert not at.exception, at.exception
    assert at.session_state["mode"] == "browser"
    assert any("영구 저장소 연결 실패" in c.value for c in at.caption)


TOSS_LIST = ("삼성전기, LG이노텍, 효성중공업, HD현대일렉트릭, 일진전기, 삼양식품, 아모레퍼시픽, "
             "에이피알, 달바글로벌, 리노공업, ISC, LIG디펜스앤에어로스페이스")


def test_bulk_add_by_names_with_undo(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    at.text_area(key="dlg_direct").set_value(TOSS_LIST + ", 삼성전자, 없는종목명").run()
    next(b for b in at.button if b.key == "dlg-direct-add").click().run()
    assert not at.exception, at.exception
    w = at.session_state["watch"]
    assert len(w) == 3 + 12
    assert w[3:] == ["009150.KS", "011070.KS", "298040.KS", "267260.KS", "103590.KS", "003230.KS",
                     "090430.KS", "278470.KS", "483650.KS", "058470.KQ", "095340.KQ", "079550.KS"]
    assert at.session_state["names"]["079550.KS"] == "LIG디펜스앤에어로스페이스"
    assert any("12개 추가" in s.value for s in at.success)
    assert any("없는종목명" in x.value for x in at.warning)
    assert any("이미 있는 종목 1개" in c.value for c in at.caption)
    # 한 번에 되돌리기
    next(b for b in at.button if b.key == "dlg-undo").click().run()
    assert at.session_state["watch"] == ["005930.KS", "069500.KS", "SPY"]


def test_bulk_add_respects_limit(fake_yahoo):
    at = click(_app(), "⭐ 내 종목 관리")
    codes = ", ".join(f"{i:06d}" for i in range(100001, 100030))  # 29개
    at.text_area(key="dlg_direct").set_value(codes).run()
    next(b for b in at.button if b.key == "dlg-direct-add").click().run()
    assert len(at.session_state["watch"]) == 20
    assert any("넣지 못했습니다" in x.value for x in at.warning)
