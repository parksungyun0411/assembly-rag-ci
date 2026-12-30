"""``arc update``·``arc weekly`` 가 일부 의안만 받은 스냅샷을 전체로 여겨 색인을 지우지 않는지 본다."""

from __future__ import annotations

from datetime import date

import pytest

from assembly_rag import cli
from assembly_rag.collect import collect_all
from assembly_rag.embed import Encoder, HashEmbedder
from assembly_rag.index import VectorIndex


class FakeClient:
    calls = 0

    def iter_member_bills(self, age, log):
        for no, day in (("1", "2026-08-01"), ("2", "2026-08-02"), ("3", "2026-08-10")):
            yield {"BILL_NO": no, "BILL_ID": f"PRC_{no}", "BILL_NAME": "법", "PROPOSE_DT": day}

    def summary(self, no):
        return {"BILL_NO": no, "SUMMARY": f"의안 {no}의 내용."}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "make_encoder", lambda s, cfg, **kw: Encoder(HashEmbedder(), cfg.embedding)
    )

    def _run(cmd: str, day: str, since: str | None = None) -> None:
        snap = collect_all(
            FakeClient(),
            tmp_path / "raw",
            tmp_path / "snapshots",
            day=date.fromisoformat(day),
            since=since,
            log=lambda _: None,
        )
        args = ["--snapshot", str(snap), "--index", str(tmp_path / "index")]
        cli.main([cmd, *args, "--log", str(tmp_path / "log.jsonl")])

    return _run


@pytest.mark.parametrize("cmd", ["update", "weekly"])
def test_since_snapshot_is_refused_and_index_kept(run, tmp_path, cmd):
    run("update", "2026-08-11")
    with pytest.raises(SystemExit, match="--since"):
        run(cmd, "2026-08-12", since="2026-08-05")
    idx = VectorIndex.load(tmp_path / "index")
    assert len(idx) == 3 and idx.state["as_of"] == "2026-08-11"
    run("update", "2026-08-12")  # 같은 날 전체를 다시 받으면 갱신된다
    assert VectorIndex.load(tmp_path / "index").state["as_of"] == "2026-08-12"
