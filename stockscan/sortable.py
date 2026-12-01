"""내 종목 목록: 마우스(또는 손가락)로 끌어서 순서 바꾸기 + 삭제.

Streamlit 내장 커스텀 컴포넌트(st.components.v2)에 넣는 HTML·CSS·JS. 외부 패키지 없이 동작한다.
- 마우스: 줄 아무 곳이나 잡고 끌기 / 터치: 왼쪽 ⠿ 손잡이를 잡고 끌기 (나머지 부분은 스크롤)
- 놓으면 'order' 상태 값({order: 새 순서의 티커 목록, at: 시각}), 삭제 버튼은 'remove' 상태 값({t: 티커, at})을
  보낸다. 1회성 트리거는 앱이 분석 중일 때 놓으면 사라질 수 있어 상태 값을 쓴다.
- 목록 위·아래 가장자리로 끌면 팝업이 자동으로 스크롤된다.
"""

from __future__ import annotations

NAME = "stockscan_watch_sort"

CSS = """
.wl { display: flex; flex-direction: column; gap: 4px; font-family: var(--st-font, inherit);
      color: var(--st-text-color, inherit); }
.row { display: flex; align-items: center; gap: 10px; padding: 5px 6px 5px 4px; cursor: grab;
       border: 1px solid var(--st-border-color, rgba(128, 128, 128, .3));
       border-radius: var(--st-base-radius, 8px); background: var(--st-background-color, transparent);
       user-select: none; -webkit-user-select: none; transition: box-shadow .12s; }
.row:hover { border-color: rgba(128, 128, 128, .55); }
.wl.active, .wl.active .row { cursor: grabbing; }
.row.dragging { background: var(--st-secondary-background-color, rgba(128, 128, 128, .15));
                border-color: var(--st-primary-color, #ff4b4b); box-shadow: 0 4px 14px rgba(0, 0, 0, .22);
                position: relative; z-index: 1; }
.grip { opacity: .45; font-size: 1.15em; line-height: 1; padding: 6px 6px; touch-action: none; }
.row:hover .grip, .row.dragging .grip { opacity: .85; }
.name { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.code { opacity: .6; font-size: .9em; white-space: nowrap; flex: 1 1 auto; }
.del { margin-left: auto; flex: none; font: inherit; font-size: .9em; color: inherit; cursor: pointer;
       background: transparent; border: 1px solid var(--st-border-color, rgba(128, 128, 128, .35));
       border-radius: var(--st-base-radius, 8px); padding: 4px 12px; }
.del:hover { border-color: var(--st-primary-color, #ff4b4b); color: var(--st-primary-color, #ff4b4b); }
"""

JS = r"""
export default function (component) {
  const { data, setStateValue, parentElement } = component;
  const items = (data && data.items) || [];
  let root = parentElement.querySelector(".wl");
  if (!root) {
    root = document.createElement("div");
    root.className = "wl";
    parentElement.appendChild(root);
  }
  // 앱이 다시 그릴 때마다 이 함수가 다시 불린다. 끌기 상태는 root 에 두고 이어서 쓴다.
  const S = root._s || (root._s = { drag: null, raf: 0, sig: null });
  // 1회성 트리거가 아니라 상태 값으로 보내야, 앱이 다른 일을 하는 중에 놓아도 다음 실행 때 반영된다
  const send = (name, value) => setStateValue(name, { ...value, at: Date.now() });
  const sig = JSON.stringify(items);

  const stop = () => {
    cancelAnimationFrame(S.raf);
    if (S.drag) S.drag.row.classList.remove("dragging");
    root.classList.remove("active");
    S.drag = null;
  };

  if (sig !== S.sig) {  // 목록이 바뀌었을 때만 다시 만든다
    stop();
    S.sig = sig;
    root.replaceChildren();
    for (const it of items) {
      const row = document.createElement("div");
      row.className = "row";
      row.dataset.t = it.t;
      const grip = document.createElement("span");
      grip.className = "grip";
      grip.textContent = "⠿";
      grip.title = "끌어서 순서 바꾸기";
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = it.name;
      const code = document.createElement("span");
      code.className = "code";
      code.textContent = it.code;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "del";
      del.textContent = "삭제";
      del.dataset.t = it.t;
      row.append(grip, name, code, del);
      root.appendChild(row);
    }
  }

  const order = () => [...root.querySelectorAll(".row")].map((r) => r.dataset.t);

  // 팝업처럼 스크롤되는 가장 가까운 조상 (그림자 DOM 바깥까지)
  const scroller = () => {
    let el = parentElement.host || parentElement;
    while (el && el !== document.body && el !== document.documentElement) {
      const s = getComputedStyle(el);
      if (/(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 1) return el;
      el = el.parentElement || (el.getRootNode && el.getRootNode().host) || null;
    }
    return document.scrollingElement || document.documentElement;
  };

  const place = (y) => {
    const d = S.drag;
    if (!d || !d.row.isConnected) return;
    let before = null;
    for (const r of root.querySelectorAll(".row:not(.dragging)")) {
      const b = r.getBoundingClientRect();
      if (y < b.top + b.height / 2) { before = r; break; }
    }
    if (before) {
      if (d.row.nextElementSibling !== before) root.insertBefore(d.row, before);
    } else if (root.lastElementChild !== d.row) {
      root.appendChild(d.row);
    }
  };

  const autoscroll = () => {
    const d = S.drag;
    if (!d) return;
    const sc = d.sc;
    const doc = sc === document.scrollingElement || sc === document.documentElement;
    const box = doc ? { top: 0, bottom: window.innerHeight } : sc.getBoundingClientRect();
    const edge = 48;
    let dy = 0;  // 가장자리에 가까울수록 빠르게, 한 번에 최대 12px
    if (d.y < box.top + edge) dy = -Math.min(12, Math.ceil((box.top + edge - d.y) / 4));
    else if (d.y > box.bottom - edge) dy = Math.min(12, Math.ceil((d.y - (box.bottom - edge)) / 4));
    if (dy) {
      sc.scrollTop += dy;
      place(d.y);
    }
    S.raf = requestAnimationFrame(autoscroll);
  };

  root.onclick = (e) => {
    const del = e.target.closest(".del");
    if (del) send("remove", { t: del.dataset.t });
  };
  root.onpointerdown = (e) => {
    const row = e.target.closest(".row");
    if (!row || e.target.closest(".del")) return;
    if (e.pointerType === "mouse" ? e.button !== 0 : !e.target.closest(".grip")) return;
    e.preventDefault();
    stop();
    S.drag = { row, y: e.clientY, before: order().join("\n"), sc: scroller() };
    row.classList.add("dragging");
    root.classList.add("active");
    try { root.setPointerCapture(e.pointerId); } catch (err) { /* 무시 */ }
    S.raf = requestAnimationFrame(autoscroll);
  };
  root.onpointermove = (e) => {
    if (!S.drag) return;
    S.drag.y = e.clientY;
    place(e.clientY);
  };
  const end = () => {
    const d = S.drag;
    if (!d) return;
    stop();
    const now = order();
    if (now.join("\n") !== d.before) {
      S.sig = null;  // 다음에 앱이 다시 그리면 앱이 가진 순서대로 다시 만든다 (반영 안 됐을 때 어긋나지 않게)
      send("order", { order: now });
    }
  };
  root.onpointerup = end;
  root.onpointercancel = end;
  root.onlostpointercapture = end;
  return () => stop();
}
"""


def apply_order(current: list[str], new) -> list[str] | None:
    """끌어서 바꾼 새 순서. 지금 목록과 종목 구성이 다르면(다른 기기에서 바뀐 경우 등) None."""
    if not isinstance(new, list) or not all(isinstance(t, str) for t in new):
        return None
    if len(new) != len(current) or set(new) != set(current):
        return None
    return list(new)
