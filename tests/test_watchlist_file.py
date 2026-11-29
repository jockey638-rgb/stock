import base64
import json

import pytest

from stockscan import watchlist_file as wf
from stockscan.universe import BUILTIN, Listing, resolve_one


def builtin(s):
    hit = resolve_one(BUILTIN, s)
    return {"t": hit.ticker, "n": hit.name} if hit else None


EXTRA = [Listing("091160.KS", "KODEX 반도체", "코스피", "ETF"),
         Listing("000001.KS", "테스트전자", "코스피", "주식")]


def slow(s):
    hit = resolve_one(EXTRA, s)
    return {"t": hit.ticker, "n": hit.name} if hit and hit.name else None


def test_parse_formats_and_comments():
    text = """# 주석
005930.KS 삼성전자

009150            ← 6자리 코드만
058470 리노공업
SPY SPDR S&P 500 ETF
aapl
KODEX 200
LIG넥스원
리노공업
"""
    items, unknown = wf.parse_text(text.replace("            ← 6자리 코드만", ""), resolve=builtin)
    assert [(i["t"], i["n"]) for i in items] == [
        ("005930.KS", "삼성전자"),
        ("009150.KS", "삼성전기"),          # 코드만 → 내장 목록 이름·시장
        ("058470.KQ", "리노공업"),          # 코스닥 종목도 .KQ 로
        ("SPY", "SPDR S&P 500 ETF"),
        ("AAPL", "애플"),                   # 티커만 → 내장 목록 이름
        ("069500.KS", "KODEX 200"),         # 'KODEX' 를 티커로 오해하지 않음
        ("079550.KS", "LIG디펜스앤에어로스페이스"),  # 예전 이름(별칭)도 인식
    ]                                       # 마지막 '리노공업' 은 중복이라 제외
    assert unknown == []


def test_parse_uses_slow_fallback_only_for_unknown_names():
    calls = []

    def tracked(s):
        calls.append(s)
        return slow(s)

    text = "005930.KS 삼성전자\nKODEX 반도체\n테스트전자\n없는종목\nTIGER 없는ETF"
    items, unknown = wf.parse_text(text, resolve=builtin, fallback=tracked)
    assert [i["t"] for i in items] == ["005930.KS", "091160.KS", "000001.KS"]
    assert unknown == ["없는종목", "TIGER 없는ETF"]
    assert "005930.KS 삼성전자" not in calls  # 티커 줄은 느린 목록을 쓰지 않음


def test_parse_limit_and_unknown_without_resolver():
    text = "\n".join(f"T{i}" for i in range(60))
    items, _ = wf.parse_text(text, limit=50)
    assert len(items) == 50
    assert len(wf.parse_text(text)[0]) == 60  # 기본은 개수 제한 없음
    assert wf.parse_text("리노공업")[1] == ["리노공업"]  # resolver 없으면 이름은 못 찾음


def test_format_roundtrip():
    items = [{"t": "005930.KS", "n": "삼성전자"}, {"t": "SPY", "n": ""}, {"t": "^KS11", "n": "코스피 지수"}]
    text = wf.format_text(items)
    assert text.startswith("# 내 종목 목록")
    back, unknown = wf.parse_text(text, resolve=builtin)
    assert [i["t"] for i in back] == ["005930.KS", "SPY", "^KS11"] and not unknown


def test_detect_branch(tmp_path):
    assert wf.detect_branch(tmp_path) is None
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/claude/some-branch\n")
    assert wf.detect_branch(tmp_path) == "claude/some-branch"
    (tmp_path / ".git" / "HEAD").write_text("3f2a1b0c\n")  # detached
    assert wf.detect_branch(tmp_path) is None


def test_local_path_env(monkeypatch, tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("SPY\n", encoding="utf-8")
    monkeypatch.setenv("STOCKSCAN_WATCHLIST", str(p))
    assert wf.local_path() == p and wf.read_local() == "SPY\n"
    monkeypatch.setenv("STOCKSCAN_WATCHLIST", str(tmp_path / "none.txt"))
    assert wf.read_local() is None


# ───────── GitHub Contents API ─────────

class Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body


class FakeContents:
    def __init__(self, text=None, put_status=None, conflicts=0):
        self.text, self.sha = text, ("sha1" if text is not None else None)
        self.put_status, self.conflicts = put_status, conflicts
        self.puts = []

    def request(self, method, url, headers=None, timeout=None, params=None, json=None):
        assert url.endswith("/repos/me/repo/contents/watchlist.txt")
        assert headers["Authorization"] == "Bearer tok"
        if method == "GET":
            assert params == {"ref": "main"}
            if self.text is None:
                return Resp(404)
            return Resp(200, {"sha": self.sha,
                              "content": base64.b64encode(self.text.encode()).decode()})
        self.puts.append(json)
        if self.put_status:
            return Resp(self.put_status)
        if self.conflicts:
            self.conflicts -= 1
            return Resp(409)
        assert json["branch"] == "main" and json.get("sha") == self.sha
        self.text = base64.b64decode(json["content"]).decode()
        self.sha = f"sha{len(self.puts) + 1}"
        return Resp(200 if len(self.puts) > 1 else 201)


def repo(fake):
    return wf.RepoFile("tok", repo="me/repo", branch="main", session=fake)


def test_repo_read_write_roundtrip():
    fake = FakeContents()
    assert repo(fake).read() == (None, None)
    repo(fake).write("SPY 에스피와이\n")  # 파일이 없으면 새로 만듦 (sha 없음)
    assert "sha" not in fake.puts[0] and fake.text == "SPY 에스피와이\n"
    repo(fake).write("AAPL\n")  # 있으면 sha 를 붙여 갱신
    assert fake.puts[1]["sha"] == "sha2" and repo(fake).read()[0] == "AAPL\n"


def test_repo_write_retries_on_conflict():
    fake = FakeContents("SPY\n", conflicts=1)
    repo(fake).write("QQQ\n")
    assert len(fake.puts) == 2 and fake.text == "QQQ\n"


@pytest.mark.parametrize("status, text", [(403, "쓰기 권한"), (404, "쓰기 권한"), (401, "토큰"),
                                          (500, "HTTP 500")])
def test_repo_write_errors(status, text):
    with pytest.raises(wf.StoreError, match=text):
        repo(FakeContents("SPY\n", put_status=status)).write("QQQ\n")


def test_repo_connection_error():
    class Down:
        def request(self, *a, **k):
            raise ConnectionError("offline")

    with pytest.raises(wf.StoreError, match="연결 실패"):
        repo(Down()).read()


def test_detect_commit(tmp_path):
    assert wf.detect_commit(tmp_path) is None
    g = tmp_path / ".git"
    (g / "refs" / "heads" / "claude").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/claude/b\n")
    (g / "refs" / "heads" / "claude" / "b").write_text("abcdef1234567890\n")
    assert wf.detect_commit(tmp_path) == "abcdef1"
    (g / "refs" / "heads" / "claude" / "b").unlink()
    (g / "packed-refs").write_text("# pack-refs\n1234567aaaa refs/heads/claude/b\n")
    assert wf.detect_commit(tmp_path) == "1234567"
    (g / "HEAD").write_text("fedcba9876\n")  # detached
    assert wf.detect_commit(tmp_path) == "fedcba9"


def test_detect_commit_in_this_repo():
    sha = wf.detect_commit()
    assert sha is None or len(sha) == 7


class FakeCheck:
    """브랜치 확인(GET branches) + 쓰기 권한 확인(POST git/blobs) + 토큰 주인(GET user)."""

    def __init__(self, branch=200, blob=201, scopes=None, login="me"):
        self.branch, self.blob, self.scopes, self.login, self.calls = branch, blob, scopes, login, []

    def request(self, method, url, headers=None, timeout=None, params=None, json=None):
        self.calls.append((method, url.split("api.github.com")[1]))
        if url.endswith("/user"):
            return Resp(200, {"login": self.login})
        if method == "GET":
            assert url.endswith("/repos/me/repo/branches/main")
            return Resp(self.branch, headers={} if self.scopes is None else {"X-OAuth-Scopes": self.scopes})
        assert method == "POST" and url.endswith("/repos/me/repo/git/blobs")
        assert json == {"content": "stockscan write check\n", "encoding": "utf-8"}
        return Resp(self.blob)


def repo_tok(fake, token):
    return wf.RepoFile(token, repo="me/repo", branch="main", session=fake)


def test_repo_check_ok_makes_no_commit():
    fake = FakeCheck()
    assert repo(fake).check() is None
    assert fake.calls == [("GET", "/repos/me/repo/branches/main"), ("POST", "/repos/me/repo/git/blobs")]


@pytest.mark.parametrize("branch, blob, text", [
    (401, 201, "토큰이 올바르지 않거나"), (404, 201, "브랜치 'main' 가 없습니다"),
    (200, 403, "쓰기 권한이 없습니다"), (200, 404, "쓰기 권한이 없습니다"), (200, 500, "HTTP 500")])
def test_repo_check_problems(branch, blob, text):
    assert text in repo(FakeCheck(branch, blob)).check()


def test_check_explains_classic_token_without_public_repo():
    msg = repo_tok(FakeCheck(blob=404, scopes="gist"), "ghp_abc").check()
    assert "public_repo 권한이 체크되어 있지 않습니다 (지금 권한: gist)" in msg
    assert "클래식(ghp_)" in msg and "HTTP 404" in msg and "ghp_abc" not in msg
    assert "다른 GitHub 계정" not in msg


def test_check_explains_fine_grained_token():
    msg = repo_tok(FakeCheck(blob=403), "github_pat_xyz").check()
    assert "Contents 를 'Read and write'" in msg and "me/repo" in msg and "Fine-grained" in msg


def test_check_explains_token_of_another_account():
    msg = repo_tok(FakeCheck(blob=404, scopes="public_repo", login="someone"), "ghp_abc").check()
    assert "다른 GitHub 계정(someone)" in msg and "public_repo 권한이 체크" not in msg


def test_check_unknown_token_prefix():
    msg = repo_tok(FakeCheck(blob=404), "abc").check()
    assert "쓰기 권한이 없습니다" in msg and "복사가 잘못됐을 수 있음" in msg


def test_token_kind():
    assert [wf.token_kind(t) for t in ("ghp_x", "github_pat_x", "gho_x", "x")] == \
        ["classic", "fine-grained", "other", "unknown"]
