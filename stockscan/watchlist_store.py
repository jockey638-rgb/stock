"""내 종목 영구 저장 (GitHub Gist).

Streamlit Community Cloud 는 앱이 재시작되면 서버 파일이 지워지므로 외부에 저장한다.
GitHub 토큰(gist 권한)만 있으면 비공개(secret) Gist 하나를 자동으로 찾거나 만들어
목록을 JSON 으로 저장한다. 기기·브라우저와 상관없이 같은 목록이 유지된다.

토큰은 코드나 저장소가 아니라 Streamlit 의 Secrets 에 넣는다 (README 참고).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

API = "https://api.github.com"
FILENAME = "stockscan-watchlist.json"
DESCRIPTION = "stockscan 내 종목 (앱이 자동으로 관리)"


class StoreError(Exception):
    """저장소 읽기/쓰기 실패."""


def clean_items(items, limit: int = 50) -> list[dict]:
    """저장 형식 정리: [{"t": 티커, "n": 이름}] (중복 제거, 대문자 티커)."""
    out: list[dict] = []
    seen: set[str] = set()
    for it in items or []:
        if isinstance(it, dict):
            t, n = it.get("t") or it.get("ticker"), it.get("n") or it.get("name") or ""
        else:
            t, n = it, ""
        if not t:
            continue
        t = str(t).strip().upper()
        if t and t not in seen:
            seen.add(t)
            out.append({"t": t, "n": str(n).strip()})
    return out[:limit]


class GistStore:
    name = "GitHub Gist"

    def __init__(self, token: str, gist_id: str | None = None, session=None, timeout: float = 8.0):
        if not token:
            raise ValueError("token is required")
        self._token = token
        self.gist_id = (gist_id or "").strip() or None
        self._session = session
        self._timeout = timeout

    # ── HTTP ──
    def _req(self, method: str, path: str, **kw):
        import requests

        http = self._session or requests
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            r = http.request(method, API + path, headers=headers, timeout=self._timeout, **kw)
        except Exception as e:
            raise StoreError(f"GitHub 연결 실패 ({type(e).__name__})") from e
        if r.status_code == 401:
            raise StoreError("GitHub 토큰이 올바르지 않거나 만료되었습니다")
        if r.status_code == 403:
            raise StoreError("GitHub 토큰에 gist 권한이 없거나 요청 한도를 넘었습니다")
        if r.status_code == 404:
            raise StoreError("저장용 Gist 를 찾지 못했습니다 (WATCHLIST_GIST_ID 확인)")
        if r.status_code >= 400:
            raise StoreError(f"GitHub 오류 (HTTP {r.status_code})")
        return r.json() if r.content else {}

    def _find(self) -> str | None:
        """내 Gist 중 저장 파일이 있는 것을 찾는다."""
        for page in range(1, 11):
            gists = self._req("GET", "/gists", params={"per_page": 100, "page": page})
            for g in gists or []:
                if FILENAME in (g.get("files") or {}):
                    return g.get("id")
            if not gists or len(gists) < 100:
                break
        return None

    # ── 공개 메서드 ──
    def load(self) -> list[dict] | None:
        """저장된 목록. 아직 한 번도 저장하지 않았으면 None."""
        if not self.gist_id:
            self.gist_id = self._find()
            if not self.gist_id:
                return None
        g = self._req("GET", f"/gists/{self.gist_id}")
        f = (g.get("files") or {}).get(FILENAME)
        if not f:
            return None
        try:
            data = json.loads(f.get("content") or "null")
        except json.JSONDecodeError as e:
            raise StoreError("저장된 목록 형식이 올바르지 않습니다") from e
        items = data.get("items") if isinstance(data, dict) else data
        return clean_items(items)

    def save(self, items) -> None:
        body = json.dumps({
            "version": 1,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "items": clean_items(items),
        }, ensure_ascii=False, indent=1)
        files = {FILENAME: {"content": body}}
        if not self.gist_id:
            self.gist_id = self._find()
        if self.gist_id:
            self._req("PATCH", f"/gists/{self.gist_id}", json={"files": files})
        else:
            g = self._req("POST", "/gists",
                          json={"description": DESCRIPTION, "public": False, "files": files})
            self.gist_id = g.get("id")
