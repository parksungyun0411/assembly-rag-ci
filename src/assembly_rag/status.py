"""의안 처리상태와 날짜별 상태 재구성.

원천은 의안별로 단계마다 날짜와 결과를 준다(소관위 회부·상정·처리, 법사위 회부·상정·처리, 본회의 의결).
그래서 오늘 받은 스냅샷 하나로 과거 어느 날의 상태를 되짚을 수 있다. 되짚은 상태는 그 날짜까지
일어난 단계 가운데 가장 늦은 것이다. 같은 날 여러 단계가 있으면 뒤 단계가 이긴다.

색인 정책
- 철회된 의안은 색인에서 지운다(삭제 경로). 원천에는 처리결과 '철회'로 남아 있다.
- 그 밖의 상태 변화(회부, 상정, 대안반영폐기, 가결 등)는 문서를 바꾼다(변경 경로).
- 계류(pending): 본회의 처리 전이고, 소관위에서 대안반영폐기·폐기·부결되지 않은 의안.

되짚기의 한계: 원천이 날짜 필드를 나중에 고친 경우나, 단계 날짜가 비어 있는 경우는 알 수 없다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

WITHDRAWN = "철회"
CMT_FINAL = frozenset({"대안반영폐기", "폐기", "부결", WITHDRAWN})

# (날짜 필드, 결과 필드 또는 None, 단계 이름). 순서가 단계 순서다.
STAGES: tuple[tuple[str, str | None, str], ...] = (
    ("propose_dt", None, "접수"),
    ("committee_dt", None, "소관위 회부"),
    ("cmt_present_dt", None, "소관위 상정"),
    ("cmt_proc_dt", "cmt_proc_result", "소관위 처리"),
    ("law_submit_dt", None, "법사위 회부"),
    ("law_present_dt", None, "법사위 상정"),
    ("law_proc_dt", "law_proc_result", "법사위 처리"),
    ("proc_dt", "proc_result", "본회의 처리"),
)


def _d(v: Any) -> date | None:
    if not v:
        return None
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def is_withdrawn(bill: dict[str, Any], day: date | None = None) -> bool:
    if bill.get("proc_result") != WITHDRAWN:
        return False
    if day is None:
        return True
    d = _d(bill.get("proc_dt"))
    # 철회일이 비어 있으면 언제 철회됐는지 알 수 없으므로 현재 상태로만 판단한다
    return d is None or d <= day


def status_at(bill: dict[str, Any], day: date | None = None) -> dict[str, Any] | None:
    """``day`` 기준 상태. 아직 발의 전이거나 철회됐으면 None(색인에 없어야 함).

    ``day`` 가 None이면 스냅샷의 현재 상태.
    """
    proposed = _d(bill.get("propose_dt"))
    if day is not None and (proposed is None or proposed > day):
        return None
    if is_withdrawn(bill, day):
        return None
    best: tuple[date, int, str, str | None] | None = None
    committee_known = False
    pending = True
    for i, (dt_field, res_field, stage) in enumerate(STAGES):
        d = _d(bill.get(dt_field))
        if d is None or (day is not None and d > day):
            continue
        result = bill.get(res_field) if res_field else None
        if dt_field == "committee_dt":
            committee_known = True
        if dt_field == "proc_dt":
            pending = False
        if dt_field == "cmt_proc_dt" and result in CMT_FINAL:
            pending = False
        key = (d, i, stage, result)
        if best is None or key[:2] >= best[:2]:
            best = key
    if best is None:
        # 발의일만 비어 있는 등 날짜가 하나도 없으면 접수 상태로 본다
        best = (proposed or date.min, 0, "접수", None)
    d, _, stage, result = best
    label = f"{stage}({result})" if result else stage
    committee = bill.get("committee") if (committee_known or day is None) else None
    return {
        "label": label,
        "date": d.isoformat() if d != date.min else None,
        "committee": committee,
        "pending": pending,
    }


def event_dates(bill: dict[str, Any]) -> list[date]:
    """색인 문서를 바꾸는 날짜 목록(발의·각 단계·철회)."""
    out = []
    for dt_field, _, _ in STAGES:
        d = _d(bill.get(dt_field))
        if d is not None:
            out.append(d)
    return sorted(set(out))
