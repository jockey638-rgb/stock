"""브라우저 localStorage 에 관심 종목을 저장/불러오는 Streamlit 컴포넌트.

서버가 아니라 각자의 브라우저에 저장되므로 공개 앱에서도 사용자끼리 목록이 섞이지 않는다.
같은 기기·같은 브라우저에서만 유지되고, 브라우저 데이터를 지우면 사라진다.

사용법 (app.py)
    browser_store(save=목록 또는 None, nonce=정수, on_loaded=콜백)
    - 처음 화면이 열리면 저장된 목록을 읽어 st.session_state[STATE_KEY]["stored"] 에 넣고
      on_loaded 콜백을 부른다. {"items": [...] 또는 None(저장한 적 없음), "ok": bool}
    - save 에 목록을 넘기면 (nonce 가 바뀐 경우에만) 브라우저에 저장한다.
"""

from __future__ import annotations

from typing import Callable

import streamlit as st

STORAGE_KEY = "stockscan.watchlist.v1"
STATE_KEY = "_browser_store"

_JS = """
let reported = false;
let lastNonce = null;
export default function (component) {
  const { data, setStateValue } = component;
  const KEY = "%s";
  if (data && Array.isArray(data.save) && data.nonce !== lastNonce) {
    lastNonce = data.nonce;
    try { window.localStorage.setItem(KEY, JSON.stringify(data.save)); } catch (e) {}
    return;
  }
  if (!reported) {
    reported = true;
    let items = null, ok = true;
    try {
      const raw = window.localStorage.getItem(KEY);
      items = raw === null ? null : JSON.parse(raw);
    } catch (e) { ok = false; }
    setStateValue("stored", { items: Array.isArray(items) ? items : null, ok: ok });
  }
}
""" % STORAGE_KEY

_component = st.components.v2.component("stockscan_browser_store", js=_JS)


def browser_store(save: list | None, nonce: int, on_loaded: Callable[[], None]) -> None:
    _component(key=STATE_KEY, data={"save": save, "nonce": nonce},
               default={"stored": None}, on_stored_change=on_loaded)


def loaded_value() -> dict | None:
    """브라우저에서 읽어 온 값. 아직 안 읽었으면 None."""
    state = st.session_state.get(STATE_KEY)
    try:
        return state["stored"] if state is not None else None
    except (KeyError, TypeError):
        return None
