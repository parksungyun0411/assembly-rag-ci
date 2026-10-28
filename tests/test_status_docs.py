from __future__ import annotations

from datetime import date

from assembly_rag.config import ChunkingConfig, DocumentConfig
from assembly_rag.docs import chunk_doc, clean_summary, render_doc, split_body
from assembly_rag.status import status_at

from .conftest import bill


def test_status_reconstructs_stage_by_date():
    b = bill(
        "1",
        committee_dt="2026-08-03",
        cmt_present_dt="2026-09-01",
        cmt_proc_dt="2026-09-15",
        cmt_proc_result="대안반영폐기",
        proc_dt="2026-09-17",
        proc_result="대안반영폐기",
    )
    assert status_at(b, date(2026, 7, 31)) is None  # 발의 전
    assert status_at(b, date(2026, 8, 1))["label"] == "접수"
    s = status_at(b, date(2026, 8, 2))
    assert s["committee"] is None and s["pending"]
    s = status_at(b, date(2026, 8, 3))
    assert s["label"] == "소관위 회부" and s["committee"] == "보건복지위원회"
    s = status_at(b, date(2026, 9, 15))
    assert s["label"] == "소관위 처리(대안반영폐기)" and not s["pending"]
    assert status_at(b, date(2026, 9, 17))["label"] == "본회의 처리(대안반영폐기)"
    assert status_at(b)["label"] == "본회의 처리(대안반영폐기)"


def test_withdrawn_bill_disappears_on_withdrawal_date():
    b = bill("2", proc_dt="2026-08-10", proc_result="철회")
    assert status_at(b, date(2026, 8, 9))["label"] == "접수"
    assert status_at(b, date(2026, 8, 10)) is None
    assert status_at(b) is None


def test_clean_summary_strips_header_and_spaces():
    assert clean_summary("제안이유 및 주요내용\n\n  가 나   다.\n\n라.") == "가 나 다.\n라."


def test_split_body_respects_size_and_overlap():
    body = " ".join(f"문장{i}입니다." for i in range(30))
    pieces = split_body(body, ChunkingConfig(chunk_chars=50, overlap_chars=10))
    assert all(len(p) <= 50 for p in pieces)
    assert len(pieces) > 5
    # 겹침: 다음 청크가 앞 청크의 마지막 문장으로 시작한다
    assert pieces[1].split(" ")[0] == pieces[0].split(" ")[-1]


def test_status_change_only_changes_first_chunk():
    b = bill("3", summary="제안이유 및 주요내용\n" + " ".join(f"내용{i}임." for i in range(80)))
    before = render_doc(b, date(2026, 8, 1))
    after = render_doc({**b, "committee_dt": "2026-08-05"}, date(2026, 8, 6))
    assert before.text_hash != after.text_hash
    c1 = chunk_doc(before, ChunkingConfig(), DocumentConfig())
    c2 = chunk_doc(after, ChunkingConfig(), DocumentConfig())
    assert len(c1) == len(c2) > 1
    assert c1[0].hash != c2[0].hash
    assert [c.hash for c in c1[1:]] == [c.hash for c in c2[1:]]
