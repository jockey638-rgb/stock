"""보유 정보(수량·매입가) 비공개 저장 (GitHub secret Gist).

내 종목 목록(watchlist.txt)은 공개 저장소에 있으므로, 보유 수량·매입가는 그곳에 넣지 않고
앱 Secrets 의 GITHUB_TOKEN 으로 비공개(secret) Gist 하나를 찾거나 만들어 JSON 으로 저장한다.
secret Gist 는 목록·검색에 나오지 않지만 주소를 아는 사람은 볼 수 있다. 앱 화면에는 비밀번호 없이
보이고, 고칠 때만 APP_PASSWORD 를 묻는다.

저장 형식: {"version": 1, "holdings": {"005930.KS": {"q": 10, "p": 70000}, ...},
           "meta": {"total_asset": 계좌 총자산(원), "cash": 주문가능 현금(원),
                    "total_asset_at": "YYYY-MM-DD", "cash_at": "YYYY-MM-DD"}}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

API = "https://api.github.com"
FILENAME = "stockscan-holdings.json"
DESCRIPTION = "stockscan 보유 정보 (비공개 · 앱이 관리)"


class HoldingsError(Exception):
    """보유 정보 읽기/쓰기 실패."""


def clean(holdings) -> dict:
    """{티커: {"q": 수량, "p": 매입가}} 에서 0·빈 값을 뺀다."""
    out = {}
    for t, h in (holdings or {}).items():
        if not isinstance(h, dict):
            continue
        v = {}
        for k in ("q", "p"):
            try:
                x = float(h.get(k)) if h.get(k) not in (None, "") else None
            except (TypeError, ValueError):
                x = None
            if x is not None and x > 0:
                v[k] = x
        if v:
            out[str(t).upper()] = v
    return out


META_AMOUNTS = ("total_asset", "cash")  # 계좌 총자산, 주문가능 현금(예수금)
RISK_LIMIT = 0.70  # 퇴직연금(DC·IRP) 위험자산 한도 (계좌 종류에 따라 다를 수 있음)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def clean_meta(meta) -> dict:
    """계좌 정보: 총자산·주문가능 현금(0보다 큰 숫자)과 각각 입력한 날짜(YYYY-MM-DD)."""
    meta = meta if isinstance(meta, dict) else {}
    out = {}
    for k in META_AMOUNTS:
        try:
            v = float(meta.get(k) or 0)
        except (TypeError, ValueError):
            v = 0.0
        if v > 0:
            out[k] = v
            at = meta.get(f"{k}_at")
            if isinstance(at, str) and _DATE.match(at):
                out[f"{k}_at"] = at
    return out


@dataclass
class Account:
    """계좌 요약. risky = 보유 종목 평가금액(모두 위험자산으로 봄)."""

    total: float | None
    risky: float
    cash: float | None
    limit: float = RISK_LIMIT

    @property
    def ratio(self) -> float | None:
        """위험자산 비중."""
        return self.risky / self.total if self.total else None

    @property
    def headroom(self) -> float | None:
        """위험자산 추가 한도 = 총자산 × 한도 − 위험자산 (음수면 한도 초과)."""
        return self.total * self.limit - self.risky if self.total else None

    @property
    def buyable(self) -> float | None:
        """지금 위험자산으로 바로 살 수 있는 금액 = min(추가 한도, 주문가능 현금)."""
        vals = [v for v in (self.headroom, self.cash) if v is not None]
        return max(0.0, min(vals)) if vals else None


def apply_edits(holdings: dict, order: list[str], edited_rows: dict) -> tuple[dict, list[str]]:
    """보유 정보 표(st.data_editor)의 edited_rows 를 반영한 새 보유 정보와 바뀐 티커 목록.

    edited_rows: {줄 번호: {"수량": 값, "매입가": 값}}. 비우거나 0 이하이면 그 값을 지운다.
    """
    hold = {t: dict(h) for t, h in holdings.items()}
    changed: list[str] = []
    for row, cols in (edited_rows or {}).items():
        r = int(row)
        if not 0 <= r < len(order):
            continue
        t = order[r]
        h = hold.get(t, {})
        for col, field in (("수량", "q"), ("매입가", "p")):
            if col in cols:
                h[field] = cols[col]
        hold[t] = h
        changed.append(t)
    return clean(hold), list(dict.fromkeys(changed))


_LINE = re.compile(r"^(?P<who>.+?)\s+(?P<q>[0-9][0-9,]*(?:\.\d+)?)(?:주)?\s+(?P<p>[0-9][0-9,]*(?:\.\d+)?)(?:원)?$")


def parse_bulk(text: str, watch: list[str], names: dict[str, str]) -> tuple[dict, list[str]]:
    """'종목 수량 매입가' 여러 줄 → ({티커: {"q","p"}}, 알아보지 못한 줄).

    종목은 내 종목 중에서 티커(466920.KS), 6자리 코드(466920) 또는 정확한 이름으로 찾는다.
    """
    by_key: dict[str, str] = {}
    for t in watch:
        by_key[t.upper()] = t
        by_key[t.upper().split(".")[0]] = t
        if names.get(t):
            by_key[re.sub(r"\s+", "", names[t]).upper()] = t
    out, unknown = {}, []
    for raw in (text or "").splitlines():
        line = raw.strip().replace("\t", " ")
        if not line:
            continue
        m = _LINE.match(line)
        t = by_key.get(re.sub(r"\s+", "", m.group("who")).upper()) if m else None
        if not m or not t:
            unknown.append(line)
            continue
        out[t] = {"q": float(m.group("q").replace(",", "")), "p": float(m.group("p").replace(",", ""))}
    return clean(out), unknown


class GistHoldings:
    """비공개 Gist 하나에 보유 정보를 저장한다 (없으면 처음 저장할 때 만든다)."""

    def __init__(self, token: str, session=None, timeout: float = 8.0):
        if not token:
            raise ValueError("token is required")
        self._token = token
        self._session = session
        self._timeout = timeout
        self.gist_id: str | None = None
        self.meta: dict = {}  # 계좌 총자산 등 (read() 때 채움)

    def _req(self, method: str, path: str, **kw):
        import requests

        http = self._session or requests
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        try:
            r = http.request(method, API + path, headers=headers, timeout=self._timeout, **kw)
        except Exception as e:
            raise HoldingsError(f"GitHub 연결 실패 ({type(e).__name__})") from e
        if r.status_code == 401:
            raise HoldingsError("GitHub 토큰이 올바르지 않거나 만료되었습니다")
        if r.status_code in (403, 404):
            raise HoldingsError("토큰에 gist 권한이 없습니다 (클래식 토큰의 'gist' 를 체크하세요)")
        if r.status_code >= 400:
            raise HoldingsError(f"보유 정보 저장소 오류 (HTTP {r.status_code})")
        return r.json() if r.content else None

    def _find(self) -> str | None:
        """내 Gist 중 보유 정보 파일이 있는 것."""
        for page in (1, 2, 3):
            gists = self._req("GET", "/gists", params={"per_page": 100, "page": page}) or []
            for g in gists:
                if FILENAME in (g.get("files") or {}):
                    return g.get("id")
            if len(gists) < 100:
                break
        return None

    def read(self) -> dict:
        """저장된 보유 정보 (없으면 빈 dict)."""
        if not self.gist_id:
            self.gist_id = self._find()
            if not self.gist_id:
                self.meta = {}
                return {}
        g = self._req("GET", f"/gists/{self.gist_id}") or {}
        f = (g.get("files") or {}).get(FILENAME) or {}
        content = f.get("content") or ""
        if f.get("truncated") and f.get("raw_url"):
            import requests

            content = (self._session or requests).request("GET", f["raw_url"], timeout=self._timeout).text
        try:
            data = json.loads(content or "{}")
        except ValueError as e:
            raise HoldingsError("저장된 보유 정보 형식이 올바르지 않습니다") from e
        self.meta = clean_meta(data.get("meta"))
        return clean(data.get("holdings", {}))

    def write(self, holdings: dict, meta: dict | None = None) -> None:
        if meta is not None:
            self.meta = clean_meta(meta)
        body = json.dumps({"version": 1, "holdings": clean(holdings), "meta": self.meta},
                          ensure_ascii=False, indent=1, sort_keys=True)
        files = {FILENAME: {"content": body}}
        if not self.gist_id:
            self.gist_id = self._find()
        if self.gist_id:
            self._req("PATCH", f"/gists/{self.gist_id}", json={"files": files})
        else:
            g = self._req("POST", "/gists", json={"description": DESCRIPTION, "public": False, "files": files})
            self.gist_id = (g or {}).get("id")
