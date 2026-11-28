"""CLI 와 Streamlit 앱 스모크 테스트 (Yahoo 호출은 가짜 데이터로 대체)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockscan.__main__ import main
from stockscan.data import YahooSource
from helpers import from_returns, uptrend

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def fake_yahoo(monkeypatch):
    def history(self, symbol, period="3y"):
        if symbol == "^VIX":
            df = from_returns(np.zeros(600), start=20.0)
            return df
        if symbol.endswith(".KQ") or symbol == "NOPE":
            return pd.DataFrame()
        return uptrend(seed=len(symbol))

    monkeypatch.setattr(YahooSource, "history", history)


def test_cli_csv(tmp_path, capsys):
    path = tmp_path / "x.csv"
    uptrend().rename_axis("Date").to_csv(path)
    assert main(["--csv", str(path), "--no-market"]) == 0
    out = capsys.readouterr().out
    assert "종합 판단" in out


def test_cli_json_with_fake_yahoo(fake_yahoo, capsys):
    assert main(["005930", "SPY", "NOPE", "--json"]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert [d["ticker"] for d in data] == ["005930.KS", "SPY"]
    assert "NOPE" in captured.err


def test_app_initial_screen():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("분석하기" in i.value for i in at.info)


def test_app_analysis_with_fake_yahoo(fake_yahoo):
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value("005930, SPY")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 2
    assert any("요약" in m.value for m in at.markdown)
