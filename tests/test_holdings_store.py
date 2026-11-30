"""보유 정보 비공개 저장 (GitHub secret Gist) · 표 편집 · 한 번에 입력."""

import json

import pytest

from stockscan import holdings_store as hs


class Resp:
    def __init__(self, status, body=None):
        self.status_code = status
        self._body = body
        self.content = b"x" if body is not None else b""

    def json(self):
        return self._body


class FakeGist:
    def __init__(self, status=None):
        self.gists = {}  # id -> {"files": {...}, "public": bool}
        self.calls = []
        self.status = status

    def request(self, method, url, headers=None, timeout=None, params=None, json=None):
        path = url.split("api.github.com")[1]
        self.calls.append((method, path, json))
        if self.status:
            return Resp(self.status, {})
        if method == "GET" and path == "/gists":
            return Resp(200, [{"id": i, "files": {k: {} for k in g["files"]}} for i, g in self.gists.items()])
        if method == "GET":
            g = self.gists[path.rsplit("/", 1)[1]]
            return Resp(200, {"files": {k: {"content": v["content"]} for k, v in g["files"].items()}})
        if method == "POST":
            gid = f"g{len(self.gists) + 1}"
            self.gists[gid] = {"files": json["files"], "public": json["public"]}
            return Resp(201, {"id": gid})
        if method == "PATCH":
            gid = path.rsplit("/", 1)[1]
            self.gists[gid]["files"].update(json["files"])
            return Resp(200, {"id": gid})
        raise AssertionError(method)


def test_gist_roundtrip_creates_secret_gist_once():
    fake = FakeGist()
    store = hs.GistHoldings("tok", session=fake)
    assert store.read() == {}
    store.write({"005930.KS": {"q": 10, "p": 70000}, "SPY": {"p": 0}})
    (gid, g), = fake.gists.items()
    assert g["public"] is False and hs.FILENAME in g["files"]
    saved = json.loads(g["files"][hs.FILENAME]["content"])
    assert saved == {"version": 1, "holdings": {"005930.KS": {"p": 70000.0, "q": 10.0}}, "meta": {}}  # 0 은 빠짐
    store.write({"005930.KS": {"q": 20, "p": 65000}})
    assert [c[0] for c in fake.calls].count("POST") == 1  # 두 번째는 PATCH
    again = hs.GistHoldings("tok", session=fake)  # 새 세션도 같은 Gist 를 찾음
    assert again.read() == {"005930.KS": {"q": 20.0, "p": 65000.0}}


@pytest.mark.parametrize("status, text", [(401, "토큰이 올바르지"), (403, "gist 권한"), (404, "gist 권한"),
                                          (500, "HTTP 500")])
def test_gist_errors(status, text):
    with pytest.raises(hs.HoldingsError, match=text):
        hs.GistHoldings("tok", session=FakeGist(status=status)).read()


def test_clean_and_apply_edits():
    assert hs.clean({"a": {"q": "3", "p": None}, "b": {"q": 0}, "c": "x"}) == {"A": {"q": 3.0}}
    order = ["A", "B", "C"]
    new, changed = hs.apply_edits({"A": {"q": 10.0, "p": 100.0}}, order,
                                  {1: {"수량": 5, "매입가": 2000}, "0": {"매입가": None}})
    assert new == {"A": {"q": 10.0}, "B": {"q": 5.0, "p": 2000.0}} and changed == ["B", "A"]
    new, _ = hs.apply_edits(new, order, {0: {"수량": 0}})
    assert "A" not in new
    assert hs.apply_edits({}, order, {9: {"수량": 1}}) == ({}, [])


def test_parse_bulk_matches_codes_tickers_and_names():
    watch = ["005930.KS", "069500.KS", "SPY"]
    names = {"005930.KS": "삼성전자", "069500.KS": "KODEX 200", "SPY": "SPDR"}
    text = ("005930 10 70,000\n"
            "KODEX 200 5주 35000원\n"
            "spy 2 512.5\n"
            "000660 1 100\n"
            "엉터리 줄\n")
    found, unknown = hs.parse_bulk(text, watch, names)
    assert found == {"005930.KS": {"q": 10.0, "p": 70000.0}, "069500.KS": {"q": 5.0, "p": 35000.0},
                     "SPY": {"q": 2.0, "p": 512.5}}
    assert unknown == ["000660 1 100", "엉터리 줄"]  # 내 종목에 없거나 형식이 다름



def test_meta_total_asset_roundtrip():
    fake = FakeGist()
    store = hs.GistHoldings("tok", session=fake)
    store.write({"005930.KS": {"q": 1, "p": 2}}, {"total_asset": "150000000"})
    again = hs.GistHoldings("tok", session=fake)
    assert again.read() == {"005930.KS": {"q": 1.0, "p": 2.0}} and again.meta == {"total_asset": 150000000.0}
    again.write({})  # meta 를 안 주면 기존 값 유지
    third = hs.GistHoldings("tok", session=fake)
    third.read()
    assert third.meta == {"total_asset": 150000000.0}
    assert hs.clean_meta({"total_asset": 0}) == {} and hs.clean_meta(None) == {}


def test_meta_keeps_cash_and_entry_dates():
    meta = hs.clean_meta({"total_asset": "1000", "total_asset_at": "2026-11-30", "cash": 250,
                          "cash_at": "어제", "junk": 1})
    assert meta == {"total_asset": 1000.0, "total_asset_at": "2026-11-30", "cash": 250.0}
    assert hs.clean_meta({"cash": 0, "cash_at": "2026-11-30"}) == {}  # 값을 지우면 날짜도 지움


def test_account_headroom_and_buyable():
    acc = hs.Account(total=1000.0, risky=150.0, cash=300.0)
    assert acc.ratio == pytest.approx(0.15)
    assert acc.headroom == pytest.approx(550.0)  # 1000 × 70% − 150
    assert acc.buyable == pytest.approx(300.0)  # 현금이 더 적음
    assert hs.Account(total=1000.0, risky=150.0, cash=None).buyable == pytest.approx(550.0)
    over = hs.Account(total=1000.0, risky=800.0, cash=300.0)
    assert over.headroom == pytest.approx(-100.0) and over.buyable == 0.0  # 한도 초과
    none = hs.Account(total=None, risky=150.0, cash=None)
    assert none.ratio is None and none.headroom is None and none.buyable is None
