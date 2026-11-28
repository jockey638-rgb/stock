"""CLI 와 Streamlit 앱 스모크 테스트 (Yahoo·국내 목록 호출은 가짜 데이터로 대체)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockscan import universe
from stockscan.__main__ import main
from stockscan.data import YahooSource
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


def _app():
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_initial_screen(fake_yahoo):
    at = _app()
    assert not at.exception, at.exception
    # 기본 목록이 내 종목에 들어 있고, 분석 전 안내가 보임
    assert at.multiselect[0].value == ["005930.KS", "069500.KS", "SPY"]
    assert any("분석하기" in i.value for i in at.info)


def test_app_analyze_default_list(fake_yahoo):
    at = _app()
    next(b for b in at.button if b.label == "분석하기").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 3
    assert [t.label for t in at.tabs] == ["삼성전자", "KODEX 200", "SPDR S&P 50…"]


def test_app_search_and_add(fake_yahoo):
    at = _app()
    at.text_input(key="query").set_value("테스트").run()
    add = [b for b in at.button if b.key == "add-000001.KS"]
    assert add, [b.label for b in at.button]
    add[0].click().run()
    assert not at.exception, at.exception
    assert "000001.KS" in at.multiselect[0].value
    # 영문 검색은 Yahoo 결과도 합쳐서 보여줌
    at.text_input(key="query").set_value("apple").run()
    assert any(b.key == "add-AAPL" for b in at.button)
    # 추가한 종목 포함해 분석
    next(b for b in at.button if b.label == "분석하기").click().run()
    assert not at.exception, at.exception
    assert "테스트전자" in [t.label for t in at.tabs]


def test_app_remove_item(fake_yahoo):
    at = _app()
    at.multiselect[0].unselect("069500.KS").run()
    assert not at.exception, at.exception
    assert at.multiselect[0].value == ["005930.KS", "SPY"]


def test_app_bulk_remove_can_be_undone(fake_yahoo):
    at = _app()
    at.multiselect[0].set_value(["SPY"]).run()
    undo = [b for b in at.button if "되돌리기" in b.label]
    assert undo, [b.label for b in at.button]
    undo[0].click().run()
    assert not at.exception, at.exception
    assert at.multiselect[0].value == ["005930.KS", "069500.KS", "SPY"]
    assert not [b for b in at.button if "되돌리기" in b.label]
