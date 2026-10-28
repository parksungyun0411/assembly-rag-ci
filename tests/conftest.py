from __future__ import annotations

import pytest

from assembly_rag.config import EmbeddingConfig, PipelineConfig


def bill(no: str, **kw) -> dict:
    base = {
        "bill_id": f"PRC_{no}",
        "bill_no": no,
        "bill_name": f"테스트법 일부개정법률안 {no}",
        "committee": "보건복지위원회",
        "committee_id": "1",
        "propose_dt": "2026-08-01",
        "proposer": "홍길동의원 등 10인",
        "rst_proposer": "홍길동",
        "committee_dt": None,
        "cmt_present_dt": None,
        "cmt_proc_dt": None,
        "cmt_proc_result": None,
        "law_submit_dt": None,
        "law_present_dt": None,
        "law_proc_dt": None,
        "law_proc_result": None,
        "proc_dt": None,
        "proc_result": None,
        "detail_link": None,
        "summary": "제안이유 및 주요내용\n\n  현행법은 간병을 요양급여로 정하지 않음. 이에 간병을 추가하려는 것임.",
    }
    base.update(kw)
    return base


@pytest.fixture
def cfg() -> PipelineConfig:
    return PipelineConfig(embedding=EmbeddingConfig(model="hash", revision="0"))
