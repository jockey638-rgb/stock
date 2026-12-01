"""내 종목 끌어서 순서 바꾸기 (컴포넌트 JS 는 브라우저에서만 돌므로 여기서는 순서 검증과 이벤트 이름만)."""

from stockscan import sortable


def test_apply_order_accepts_only_same_items():
    cur = ["005930.KS", "069500.KS", "SPY"]
    assert sortable.apply_order(cur, ["SPY", "005930.KS", "069500.KS"]) == ["SPY", "005930.KS", "069500.KS"]
    assert sortable.apply_order(cur, ["SPY", "005930.KS"]) is None  # 다른 기기에서 지워진 경우 등
    assert sortable.apply_order(cur, ["SPY", "005930.KS", "QQQ"]) is None
    assert sortable.apply_order(cur, ["SPY", "SPY", "005930.KS"]) is None
    assert sortable.apply_order(cur, None) is None and sortable.apply_order(cur, "SPY") is None


def test_component_sends_order_and_remove_events():
    assert 'send("order"' in sortable.JS and 'send("remove"' in sortable.JS
    assert "setStateValue(" in sortable.JS and "setTriggerValue" not in sortable.JS  # 바쁠 때도 안 사라지게
    assert "export default function" in sortable.JS
    assert "textContent = it.name" in sortable.JS  # 이름은 HTML 이 아니라 글자로 넣음
    assert "touch-action: none" in sortable.CSS  # 터치는 손잡이로만 끌기 (나머지는 스크롤)
