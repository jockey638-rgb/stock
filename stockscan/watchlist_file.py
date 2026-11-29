"""내 종목을 저장소의 텍스트 파일(watchlist.txt)로 관리.

파일 형식 (한 줄에 한 종목, 순서대로 분석)
    # 으로 시작하는 줄은 설명(무시)
    005930.KS 삼성전자
    009150    삼성전기        ← 6자리 코드만 써도 됨 (코스피/코스닥 자동 판별)
    SPY       SPDR S&P 500 ETF
    리노공업                  ← 이름만 써도 됨 (검색 목록에서 찾음)

읽기: GitHub 토큰이 있으면 GitHub 에서 최신 파일을, 없으면 앱과 함께 배포된 파일을 읽는다.
쓰기: 앱에서 바꿀 때마다 GitHub Contents API 로 같은 브랜치에 바로 커밋한다
      (토큰에 저장소 쓰기 권한 필요). 브라우저에는 아무것도 저장하지 않는다.
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

API = "https://api.github.com"
FILENAME = "watchlist.txt"
DEFAULT_REPO = "jockey638-rgb/stock"
DEFAULT_BRANCH = "claude/practical-hawking-tdn970"
ROOT = Path(__file__).resolve().parents[1]

HEADER = """\
# 내 종목 목록 - 한 줄에 한 종목: 코드(또는 티커) 이름
# 순서대로 분석합니다. '#' 으로 시작하는 줄은 무시합니다. 개수 제한은 없습니다.
# 6자리 코드만 써도 되고(코스피/코스닥 자동 판별), 이름만 써도 됩니다.
"""

_TICKER = re.compile(r"^\^?[A-Za-z0-9]{1,6}([.\-][A-Za-z0-9]{1,4})?$")
# 국내 ETF 브랜드: 'KODEX 반도체' 의 KODEX 를 티커로 오해하지 않도록
ETF_BRANDS = {"KODEX", "TIGER", "KBSTAR", "RISE", "ACE", "SOL", "HANARO", "KOSEF", "ARIRANG",
              "PLUS", "TIMEFOLIO", "KOACT", "WON", "BNK", "TREX", "FOCUS", "KIWOOM", "ITF",
              "TRUSTON", "VITA", "UNICORN", "1Q", "HK", "DAISHIN343", "마이다스"}


TOKEN_KIND_LABEL = {"classic": "클래식(ghp_)", "fine-grained": "Fine-grained(github_pat_)",
                    "other": "기타", "unknown": "알 수 없음 - ghp_ 나 github_pat_ 로 시작하지 않음, 복사가 잘못됐을 수 있음"}


def token_kind(token: str) -> str:
    """토큰 앞부분으로 종류를 판별 (값 자체는 쓰지 않음)."""
    if token.startswith("ghp_"):
        return "classic"
    if token.startswith("github_pat_"):
        return "fine-grained"
    if token[:4] in ("gho_", "ghu_", "ghs_"):
        return "other"
    return "unknown"


class StoreError(Exception):
    """파일 읽기/쓰기 실패."""


def local_path() -> Path:
    """앱과 함께 배포된 watchlist.txt 경로 (환경변수 STOCKSCAN_WATCHLIST 로 바꿀 수 있음)."""
    return Path(os.environ.get("STOCKSCAN_WATCHLIST") or ROOT / FILENAME)


def detect_branch(repo_dir: Path = ROOT) -> str | None:
    """배포된 체크아웃의 현재 브랜치 (.git/HEAD). 알 수 없으면 None."""
    try:
        head = (repo_dir / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    prefix = "ref: refs/heads/"
    return head[len(prefix):] if head.startswith(prefix) else None


def detect_commit(repo_dir: Path = ROOT) -> str | None:
    """배포된 체크아웃의 커밋 앞 7자리 (.git/HEAD → refs 또는 packed-refs). 알 수 없으면 None."""
    git = repo_dir / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref: "):
        return head[:7] or None
    ref = head[5:]
    try:
        return (git / ref).read_text(encoding="utf-8").strip()[:7]
    except OSError:
        pass
    try:
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:7]
    except OSError:
        pass
    return None


def parse_text(text: str, resolve=None, limit: int | None = None,
               fallback=None) -> tuple[list[dict], list[str]]:
    """텍스트 → ([{"t": 티커, "n": 이름}], 해석하지 못한 줄).

    resolve:  이름·코드를 종목으로 바꾸는 함수 (str -> {"t","n"} 또는 None). 빠른 목록용.
    fallback: resolve 로 못 찾은 이름에만 쓰는 느린 함수 (예: 국내 전체 종목 목록).
    """
    items: list[dict] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        first, _, rest = line.partition(" ")
        rest = rest.strip()
        # 1) 줄 전체가 이름과 정확히 일치하면 그 종목 ('KODEX 200' 같은 이름 보호)
        hit = resolve(line) if resolve else None
        if hit and hit.get("n"):
            item = {"t": hit["t"].upper(), "n": hit["n"]}
        # 2) '티커 이름' 형식
        elif first.isascii() and _TICKER.match(first) and first.upper() not in ETF_BRANDS:
            item = {"t": first.upper(), "n": rest}
            if item["t"].isdigit() and resolve:  # 6자리 코드 → 알려진 종목이면 .KS/.KQ 붙임
                known = resolve(item["t"])
                if known and known.get("n"):
                    item = {"t": known["t"].upper(), "n": rest or known["n"]}
        else:
            # 3) 이름만 적힌 줄 → 느린 전체 목록에서 찾기
            more = fallback(line) if fallback else None
            if more:
                item = {"t": more["t"].upper(), "n": more.get("n", "")}
            elif hit:
                item = {"t": hit["t"].upper(), "n": hit.get("n", "")}
            else:
                unknown.append(line)
                continue
        if item["t"] not in seen:
            seen.add(item["t"])
            items.append(item)
    return (items if limit is None else items[:limit]), unknown


def format_text(items) -> str:
    lines = [HEADER]
    width = max((len(i["t"]) for i in items), default=0)
    for i in items:
        lines.append(f"{i['t']:<{width}} {i.get('n', '')}".rstrip())
    return "\n".join(lines).rstrip() + "\n"


def read_local() -> str | None:
    try:
        return local_path().read_text(encoding="utf-8")
    except OSError:
        return None


class RepoFile:
    """GitHub 저장소의 watchlist.txt 를 읽고 쓴다."""

    def __init__(self, token: str, repo: str = DEFAULT_REPO, branch: str = DEFAULT_BRANCH,
                 path: str = FILENAME, session=None, timeout: float = 8.0):
        if not token:
            raise ValueError("token is required")
        self._token = token
        self.repo, self.branch, self.path = repo, branch, path
        self._session = session
        self._timeout = timeout

    def _req(self, method: str, url: str | None = None, **kw):
        import requests

        http = self._session or requests
        url = url or f"{API}/repos/{self.repo}/contents/{self.path}"
        headers = {"Authorization": f"Bearer {self._token}",
                   "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        try:
            return http.request(method, url, headers=headers, timeout=self._timeout, **kw)
        except Exception as e:
            raise StoreError(f"GitHub 연결 실패 ({type(e).__name__})") from e

    def check(self) -> str | None:
        """저장할 수 있는지 미리 점검. 문제가 없으면 None, 있으면 이유.

        브랜치가 있는지 보고, 같은 내용의 작은 blob 을 만들어 쓰기 권한을 확인한다.
        blob 은 내용이 같으면 같은 객체라 몇 번을 해도 저장소에 쌓이지 않고, 커밋도 생기지 않는다.
        """
        r = self._req("GET", url=f"{API}/repos/{self.repo}/branches/{self.branch}")
        if r.status_code == 401:
            return "GitHub 토큰이 올바르지 않거나 만료되었습니다"
        if r.status_code == 404:
            return f"저장소 {self.repo} 에 브랜치 '{self.branch}' 가 없습니다 (Secrets 의 GITHUB_BRANCH 확인)"
        if r.status_code >= 400:
            return f"저장소를 확인하지 못했습니다 (HTTP {r.status_code})"
        scopes = (getattr(r, "headers", None) or {}).get("X-OAuth-Scopes")
        r = self._req("POST", url=f"{API}/repos/{self.repo}/git/blobs",
                      json={"content": "stockscan write check\n", "encoding": "utf-8"})
        if r.status_code == 201:
            return None
        if r.status_code in (403, 404):
            return self._why_no_write(scopes, r.status_code)
        return f"쓰기 권한을 확인하지 못했습니다 (HTTP {r.status_code})"

    def _login(self) -> str | None:
        """토큰 주인 계정 (모르면 None)."""
        try:
            r = self._req("GET", url=f"{API}/user")
            return r.json().get("login") if r.status_code == 200 else None
        except Exception:
            return None

    def _why_no_write(self, scopes: str | None, status: int) -> str:
        """쓰기가 거부된 이유를 토큰 종류·권한·계정으로 짐작해 고칠 방법과 함께 알려 준다 (토큰 값은 노출하지 않음)."""
        kind = token_kind(self._token)
        owner = self.repo.split("/")[0]
        who = self._login()
        reasons = []
        if who and who.lower() != owner.lower():
            reasons.append(f"토큰이 다른 GitHub 계정({who})의 것입니다. 저장소 주인({owner}) 계정으로 로그인해 새로 만드세요")
        if kind == "classic":
            have = [x.strip() for x in (scopes or "").split(",") if x.strip()]
            if not {"repo", "public_repo"} & set(have):
                reasons.append("클래식 토큰에 public_repo 권한이 체크되어 있지 않습니다 "
                               f"(지금 권한: {', '.join(have) or '없음'})")
        elif kind == "fine-grained":
            reasons.append(f"Fine-grained 토큰은 Repository access 에서 'Only select repositories' 로 {self.repo} 를 "
                           "고르고, Permissions → Contents 를 'Read and write' 로 해야 합니다 "
                           "(기본값 'Public repositories (read-only)' 는 읽기만 됩니다)")
        if not reasons:
            reasons.append("토큰에 저장소 쓰기 권한이 없습니다 (public_repo 또는 Contents: Read and write 필요)")
        return " / ".join(reasons) + f" [토큰 종류: {TOKEN_KIND_LABEL[kind]} · HTTP {status}]"

    def read(self) -> tuple[str | None, str | None]:
        """(파일 내용, sha). 파일이 없으면 (None, None)."""
        r = self._req("GET", params={"ref": self.branch})
        if r.status_code == 404:
            return None, None
        if r.status_code == 401:
            raise StoreError("GitHub 토큰이 올바르지 않거나 만료되었습니다")
        if r.status_code >= 400:
            raise StoreError(f"watchlist.txt 를 읽지 못했습니다 (HTTP {r.status_code})")
        data = r.json()
        content = base64.b64decode(data.get("content", "")).decode("utf-8")
        return content, data.get("sha")

    def write(self, text: str, message: str = "내 종목 업데이트 (앱에서 수정)") -> None:
        for attempt in range(2):  # 그 사이 파일이 바뀌어 sha 가 안 맞으면 한 번 더
            _, sha = self.read()
            body = {"message": message, "branch": self.branch,
                    "content": base64.b64encode(text.encode("utf-8")).decode("ascii")}
            if sha:
                body["sha"] = sha
            r = self._req("PUT", json=body)
            if r.status_code in (200, 201):
                return
            if r.status_code == 409 and attempt == 0:
                continue
            if r.status_code == 401:
                raise StoreError("GitHub 토큰이 올바르지 않거나 만료되었습니다")
            if r.status_code in (403, 404):
                raise StoreError("토큰에 저장소 쓰기 권한이 없습니다 (public_repo 권한 필요)")
            raise StoreError(f"watchlist.txt 를 저장하지 못했습니다 (HTTP {r.status_code})")
