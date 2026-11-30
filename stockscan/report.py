"""분석 결과를 터미널 텍스트 / JSON 으로 출력."""

from __future__ import annotations

import json
import math

from .signals import GROUPS, Analysis, _price

MARK = {True: "✅", False: "❌", None: "➖"}

DISCLAIMER = ("※ 기술적 지표 기반 자동 판단이며 투자 조언이 아닙니다. "
              "밸류에이션·실적·매크로는 별도로 확인하세요.")


def score_text(a: Analysis, group: str) -> str:
    s = a.scores[group]
    return f"{s.passed}/{s.total}" if s.total else "-"


def bottom_text(a: Analysis) -> str:
    """요약 표 '저점' 칸: 켜진 개수 · 점수, 60% 이상이면 강함 표시."""
    s = a.scores["bottom"]
    if not s.total:
        return "-"
    pct = s.score * 100 if s.score == s.score else 0.0
    return f"{s.passed}/{s.total} · {pct:.0f}%" + (" 🔥강함" if pct >= 60 else "")


def to_text(a: Analysis) -> str:
    lines: list[str] = []
    bar = "═" * 64
    lines += [bar,
              f" {a.title}   기준일 {a.last_date:%Y-%m-%d} · 종가 {_price(a.last_close)}",
              bar,
              f"▶ 종합 판단: {a.verdict}"]
    for n in a.notes:
        lines.append(f"  · {n}")
    lines.append("  " + " · ".join(f"{GROUPS[g].split(' · ')[0]} {score_text(a, g)}" for g in GROUPS))
    lines.append(f"  와인스타인 단계: {a.weinstein[1]}")
    for g, title in GROUPS.items():
        lines += ["", f"[{title}]  {score_text(a, g)}"]
        for c in a.group_checks(g):
            lines.append(f"  {MARK[c.passed]} {c.label}")
            lines.append(f"      {c.detail}")
    lines += ["", "[시장 환경 · 참고]"]
    for k, v in a.context.items():
        lines.append(f"  {k}: {v}")
    if a.invalidation:
        v, d = a.invalidation
        lines += ["", "[무효화 기준]",
                  f"  최근 스윙 저점 {_price(v)} ({d:%Y-%m-%d}) 이탈 시 상승 전환 판단 무효"]
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def summary_row(a: Analysis) -> dict:
    return {
        "종목": a.ticker,
        "이름": a.name or a.ticker,
        "기준일": a.last_date.strftime("%Y-%m-%d"),
        "종가": a.last_close,
        "판단": a.verdict,
        "저점": bottom_text(a),
        "겹침": a.overlap.label if getattr(a, "overlap", None) is not None else "-",
        "이평선": " · ".join(s.short for s in getattr(a, "ma", {}).values()) or "-",
        "1단계": score_text(a, "stage1"),
        "2단계": score_text(a, "stage2"),
        "3단계": score_text(a, "stage3"),
        "와인스타인": a.weinstein[1],
    }


def to_dict(a: Analysis) -> dict:
    def num(x):
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    return {
        "ticker": a.ticker,
        "name": a.name,
        "date": a.last_date.strftime("%Y-%m-%d"),
        "close": num(a.last_close),
        "verdict_code": a.verdict_code,
        "verdict": a.verdict,
        "notes": a.notes,
        "weinstein_stage": a.weinstein[0],
        "weinstein": a.weinstein[1],
        "scores": {g: {"passed": s.passed, "total": s.total, "score": num(s.score)}
                   for g, s in a.scores.items()},
        "checks": [{"key": c.key, "group": c.group, "label": c.label,
                    "passed": None if c.passed is None else bool(c.passed),
                    "detail": c.detail, "weight": c.weight} for c in a.checks],
        "context": a.context,
        "invalidation": ({"price": num(a.invalidation[0]),
                          "date": a.invalidation[1].strftime("%Y-%m-%d")}
                         if a.invalidation else None),
    }


def to_json(results: list[Analysis]) -> str:
    return json.dumps([to_dict(a) for a in results], ensure_ascii=False, indent=2)
