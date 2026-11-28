import json

import pytest

from stockscan.watchlist_store import API, FILENAME, GistStore, StoreError, clean_items


class Resp:
    def __init__(self, status: int, body):
        self.status_code = status
        self._body = body
        self.content = json.dumps(body).encode()

    def json(self):
        return self._body


class FakeGitHub:
    """GitHub Gist API 의 필요한 부분만 흉내 낸다."""

    def __init__(self, status: int | None = None, other_gists: int = 0):
        self.gists: dict[str, dict] = {}
        self.calls: list[tuple] = []
        self.status = status
        for i in range(other_gists):  # 저장 파일이 없는 다른 Gist 들
            self.gists[f"other{i}"] = {"files": {f"note{i}.md": "hi"}, "public": True}

    def request(self, method, url, headers=None, timeout=None, params=None, json=None):
        assert headers["Authorization"] == "Bearer tok"
        path = url.replace(API, "")
        self.calls.append((method, path))
        if self.status:
            return Resp(self.status, {"message": "nope"})
        if method == "GET" and path == "/gists":
            listing = [{"id": gid, "files": {fn: {"filename": fn} for fn in g["files"]}}
                       for gid, g in self.gists.items()]
            page, per = params["page"], params["per_page"]
            return Resp(200, listing[(page - 1) * per: page * per])
        gid = path.rsplit("/", 1)[-1]
        if method == "GET":
            if gid not in self.gists:
                return Resp(404, {})
            files = {fn: {"filename": fn, "content": c} for fn, c in self.gists[gid]["files"].items()}
            return Resp(200, {"id": gid, "files": files})
        if method == "POST":
            gid = f"g{len(self.gists) + 1}"
            self.gists[gid] = {"files": {fn: f["content"] for fn, f in json["files"].items()},
                               "public": json["public"], "description": json["description"]}
            return Resp(201, {"id": gid})
        if method == "PATCH":
            for fn, f in json["files"].items():
                self.gists[gid]["files"][fn] = f["content"]
            return Resp(200, {"id": gid})
        raise AssertionError(method)


def test_first_save_creates_secret_gist_then_reloads():
    gh = FakeGitHub(other_gists=3)
    store = GistStore("tok", session=gh)
    assert store.load() is None  # 아직 저장한 적 없음
    store.save([{"t": "005930.KS", "n": "삼성전자"}, {"t": "spy", "n": ""}])
    created = [g for g in gh.gists.values() if FILENAME in g["files"]]
    assert len(created) == 1 and created[0]["public"] is False

    # 다른 세션(새 인스턴스)에서도 같은 Gist 를 찾아 읽는다
    again = GistStore("tok", session=gh)
    assert again.load() == [{"t": "005930.KS", "n": "삼성전자"}, {"t": "SPY", "n": ""}]
    again.save([{"t": "NVDA", "n": "엔비디아"}])
    assert ("PATCH", f"/gists/{again.gist_id}") in gh.calls
    assert GistStore("tok", session=gh).load() == [{"t": "NVDA", "n": "엔비디아"}]
    assert sum(1 for g in gh.gists.values() if FILENAME in g["files"]) == 1  # 새로 만들지 않음


def test_explicit_gist_id_skips_search():
    gh = FakeGitHub()
    GistStore("tok", session=gh).save([{"t": "SPY"}])
    gid = next(iter(gh.gists))
    gh.calls.clear()
    assert GistStore("tok", gist_id=gid, session=gh).load() == [{"t": "SPY", "n": ""}]
    assert ("GET", "/gists") not in gh.calls


@pytest.mark.parametrize("status, text", [(401, "토큰"), (403, "gist 권한"), (500, "HTTP 500")])
def test_http_errors_become_store_errors(status, text):
    with pytest.raises(StoreError, match=text):
        GistStore("tok", session=FakeGitHub(status=status)).load()


def test_connection_error():
    class Down:
        def request(self, *a, **k):
            raise ConnectionError("offline")

    with pytest.raises(StoreError, match="연결 실패"):
        GistStore("tok", session=Down()).save([])


def test_corrupt_content():
    gh = FakeGitHub()
    gh.gists["x"] = {"files": {FILENAME: "{not json"}, "public": False}
    with pytest.raises(StoreError, match="형식"):
        GistStore("tok", session=gh).load()


def test_clean_items():
    raw = [{"t": " aapl ", "n": "애플"}, "spy", {"ticker": "AAPL"}, {"n": "이름만"}, None,
           {"t": "005930.ks", "name": "삼성전자"}]
    assert clean_items(raw) == [{"t": "AAPL", "n": "애플"}, {"t": "SPY", "n": ""},
                                {"t": "005930.KS", "n": "삼성전자"}]
    assert clean_items(None) == []
    assert len(clean_items([str(i) for i in range(100)], limit=20)) == 20


def test_requires_token():
    with pytest.raises(ValueError):
        GistStore("")
