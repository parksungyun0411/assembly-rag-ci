"""의안 목록·처리상태와 제안이유 수집 → 날짜별 스냅샷.

스냅샷 하나는 그날 원천에서 본 의안 상태 전체다(``data/snapshots/<날짜>/bills.jsonl``).
처리상태는 실행할 때마다 새로 받고, 제안이유(요약문)는 의안번호별로 한 번 받아
``data/raw/summaries.jsonl`` 에 쌓아 둔다. ``refetch_summaries`` 를 켜면 이미 받은 요약문도 다시 받는다
(요약문이 발의 뒤에 바뀌는지 확인하는 주간 재구축용).

두 가지 방식
- 표본(``collect_sample``): 의안번호 범위를 일정 간격으로 하나씩 조회한다. 키 없는 샘플 모드로도
  된다(의안 하나당 처리상태 1회 + 요약문 1회 호출).
- 전체(``collect_all``): 22대 발의법률안 목록을 1,000건씩 넘겨 받는다. 인증키가 있어야 한다.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from assembly_rag.api import ApiError, AssemblyClient, BudgetExhausted

# 원천 필드 → 스냅샷 필드. 공동발의자 목록·의원 코드는 검색에 쓰지 않아 뺀다.
FIELD_MAP = {
    "BILL_ID": "bill_id",
    "BILL_NO": "bill_no",
    "BILL_NAME": "bill_name",
    "COMMITTEE": "committee",
    "COMMITTEE_ID": "committee_id",
    "PROPOSE_DT": "propose_dt",
    "PROPOSER": "proposer",
    "RST_PROPOSER": "rst_proposer",
    "COMMITTEE_DT": "committee_dt",
    "CMT_PRESENT_DT": "cmt_present_dt",
    "CMT_PROC_DT": "cmt_proc_dt",
    "CMT_PROC_RESULT_CD": "cmt_proc_result",
    "LAW_SUBMIT_DT": "law_submit_dt",
    "LAW_PRESENT_DT": "law_present_dt",
    "LAW_PROC_DT": "law_proc_dt",
    "LAW_PROC_RESULT_CD": "law_proc_result",
    "PROC_DT": "proc_dt",
    "PROC_RESULT": "proc_result",
    "DETAIL_LINK": "detail_link",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_bill(row: dict[str, Any], summary: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src, dst in FIELD_MAP.items():
        v = row.get(src)
        if isinstance(v, str):
            v = v.strip() or None
        out[dst] = v
    out["bill_no"] = str(out["bill_no"])
    out["summary"] = summary
    return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


class SummaryStore:
    """의안번호 → 요약문. 덧붙이기만 하고 같은 번호는 마지막 줄이 이긴다."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, dict[str, Any]] = {}
        for r in read_jsonl(path):
            self.rows[str(r["bill_no"])] = r

    def get(self, bill_no: str) -> str | None:
        r = self.rows.get(str(bill_no))
        return r["summary"] if r else None

    def __contains__(self, bill_no: str) -> bool:
        return str(bill_no) in self.rows

    def put(self, bill_no: str, bill_id: str | None, summary: str | None) -> None:
        r = {
            "bill_no": str(bill_no),
            "bill_id": bill_id,
            "summary": summary,
            "fetched_at": now_iso(),
        }
        prev = self.rows.get(str(bill_no))
        self.rows[str(bill_no)] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if prev is not None and prev.get("summary") != summary:
            with open(self.path.with_name("summary_changes.jsonl"), "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "bill_no": str(bill_no),
                            "at": r["fetched_at"],
                            "prev_len": len(prev.get("summary") or ""),
                            "new_len": len(summary or ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def _fetch_summary(
    client: AssemblyClient, store: SummaryStore, bill: dict[str, Any], refetch: bool
) -> None:
    no = str(bill["BILL_NO"])
    if no in store and not refetch:
        return
    row = client.summary(no)
    store.put(no, bill.get("BILL_ID"), row.get("SUMMARY") if row else None)


def write_snapshot(
    out_dir: Path,
    rows: list[dict[str, Any]],
    store: SummaryStore,
    meta: dict[str, Any],
    merge: bool = False,
) -> Path:
    """``merge`` 면 같은 날짜 스냅샷에 있던 의안과 합친다(여러 표본 구간을 따로 받을 때)."""
    bills = {
        b["bill_no"]: b
        for b in (load_snapshot(out_dir) if merge and (out_dir / "bills.jsonl").exists() else [])
    }
    runs = []
    if merge and (out_dir / "meta.json").exists():
        old = json.loads((out_dir / "meta.json").read_text())
        runs = old.get("runs", [old])
    for r in rows:
        b = normalize_bill(r, store.get(str(r["BILL_NO"])))
        bills[b["bill_no"]] = b
    ordered = [bills[k] for k in sorted(bills)]
    write_jsonl(out_dir / "bills.jsonl", ordered)
    out = {
        "date": meta["date"],
        "n_bills": len(ordered),
        "n_without_summary": sum(1 for b in ordered if not b["summary"]),
        "runs": runs + [meta],
    }
    (out_dir / "meta.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    return out_dir


def collect_sample(
    client: AssemblyClient,
    bill_nos: list[str],
    raw_dir: Path,
    snapshot_root: Path,
    day: date | None = None,
    refetch_summaries: bool = False,
    merge: bool = True,
    log: Callable[[str], None] = print,
) -> Path:
    """의안번호 목록을 하나씩 조회한다. 발의법률안이 아닌 번호(정부안·위원회안)는 결과가 없어 건너뛴다."""
    day = day or date.today()
    store = SummaryStore(raw_dir / "summaries.jsonl")
    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    missing = 0
    failed: list[str] = []
    for i, no in enumerate(bill_nos, start=1):
        try:
            row = client.member_bill(no)
            if row is None:
                missing += 1
                continue
            _fetch_summary(client, store, row, refetch_summaries)
            rows.append(row)
        except BudgetExhausted:
            log(f"[collect] 호출 상한 도달: {i - 1}/{len(bill_nos)}번째까지 처리")
            break
        except ApiError as e:
            failed.append(no)
            log(f"[collect] {no} 실패: {e}")
        if i % 50 == 0:
            log(f"[collect] {i}/{len(bill_nos)} (발의법률안 {len(rows)}건, 호출 {client.calls}회)")
    meta = {
        "date": day.isoformat(),
        "mode": "sample",
        "keyless": client.keyless,
        "bill_nos": {
            "first": bill_nos[0],
            "last": bill_nos[-1],
            "step": int(bill_nos[1]) - int(bill_nos[0]) if len(bill_nos) > 1 else 0,
            "n": len(bill_nos),
        },
        "not_member_bill": missing,
        "failed": failed,
        "api_calls": client.calls,
        "seconds": round(time.monotonic() - t0, 1),
        "collected_at": now_iso(),
    }
    out = write_snapshot(snapshot_root / day.isoformat(), rows, store, meta, merge=merge)
    log(f"[collect] 스냅샷 {out} — 이번 표본 의안 {len(rows)}건, 호출 {client.calls}회")
    return out


def collect_all(
    client: AssemblyClient,
    raw_dir: Path,
    snapshot_root: Path,
    day: date | None = None,
    age: int = 22,
    since: str | None = None,
    refetch_summaries: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """22대 발의법률안 전체(``since`` 가 있으면 그 날짜 이후 발의분)를 받는다. 인증키 필요."""
    day = day or date.today()
    store = SummaryStore(raw_dir / "summaries.jsonl")
    t0 = time.monotonic()
    rows = [r for r in client.iter_member_bills(age=age, log=log)]
    list_calls = client.calls
    if since:
        rows = [r for r in rows if (r.get("PROPOSE_DT") or "") >= since]
    todo = [r for r in rows if refetch_summaries or str(r["BILL_NO"]) not in store]
    log(f"[collect] 목록 {len(rows)}건(호출 {list_calls}회), 요약문 받을 의안 {len(todo)}건")
    failed: list[str] = []
    for i, r in enumerate(todo, start=1):
        try:
            _fetch_summary(client, store, r, refetch_summaries)
        except BudgetExhausted:
            log(
                f"[collect] 호출 상한 도달: 요약문 {i - 1}/{len(todo)}건. 같은 명령으로 이어 받습니다"
            )
            break
        except ApiError as e:
            failed.append(str(r["BILL_NO"]))
            log(f"[collect] {r['BILL_NO']} 요약문 실패: {e}")
        if i % 500 == 0:
            log(f"[collect] 요약문 {i}/{len(todo)}")
    meta = {
        "date": day.isoformat(),
        "mode": "all",
        "keyless": False,
        "age": age,
        "since": since,
        "list_calls": list_calls,
        "summary_calls": client.calls - list_calls,
        "api_calls": client.calls,
        "failed": failed,
        "refetch_summaries": refetch_summaries,
        "seconds": round(time.monotonic() - t0, 1),
        "collected_at": now_iso(),
    }
    out = write_snapshot(snapshot_root / day.isoformat(), rows, store, meta)
    log(f"[collect] 스냅샷 {out} — 의안 {len(rows)}건, 호출 {client.calls}회")
    return out


def sample_bill_nos(start: int, stop: int, step: int) -> list[str]:
    return [str(n) for n in range(start, stop + 1, step)]


def load_snapshot(path: Path) -> list[dict[str, Any]]:
    p = path / "bills.jsonl" if path.is_dir() else path
    return read_jsonl(p)


def collect_filtered(
    client: AssemblyClient,
    filters: dict[str, str],
    raw_dir: Path,
    snapshot_root: Path,
    day: date | None = None,
    age: int = 22,
    log: Callable[[str], None] = print,
) -> Path:
    """조건으로 좁힌 발의법률안 조회 결과를 같은 날짜 스냅샷에 더한다.

    키 없는 샘플 모드에서는 조건에 맞는 최근 5건만 온다. 표본에 철회 의안이 모자랄 때
    ``{"PROC_RESULT": "철회"}`` 로 삭제 경로를 시험할 의안을 보탠다.
    """
    from assembly_rag.api import MEMBER_BILLS

    day = day or date.today()
    store = SummaryStore(raw_dir / "summaries.jsonl")
    t0 = time.monotonic()
    total, rows = client.get(MEMBER_BILLS, {"AGE": age, "pIndex": 1, "pSize": 5, **filters})
    for r in rows:
        _fetch_summary(client, store, r, refetch=False)
    meta = {
        "date": day.isoformat(),
        "mode": "filtered",
        "keyless": client.keyless,
        "filters": filters,
        "matched_total": total,
        "added_bill_nos": [str(r["BILL_NO"]) for r in rows],
        "api_calls": client.calls,
        "seconds": round(time.monotonic() - t0, 1),
        "collected_at": now_iso(),
    }
    out = write_snapshot(snapshot_root / day.isoformat(), rows, store, meta, merge=True)
    log(f"[collect] 조건 {filters}: 전체 {total}건 중 {len(rows)}건 추가, 호출 {client.calls}회")
    return out
