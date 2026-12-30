from __future__ import annotations

from datetime import date

import pytest

from assembly_rag import embed
from assembly_rag.diff import content_diff, retrieval_diff, vector_diff
from assembly_rag.docs import render_corpus
from assembly_rag.embed import EmbeddingCache, Encoder, HashEmbedder
from assembly_rag.incremental import Paths, apply_update, build_full, plan_update
from assembly_rag.index import VectorIndex
from assembly_rag.replay import reconstruct_diff, snapshot_pair

from .conftest import bill

BILLS = [
    bill("1", summary="간병비를 요양급여에 넣으려는 것임."),
    bill("2", summary="전세사기 피해자 지원을 늘리려는 것임.", committee_dt="2026-08-05"),
    bill(
        "3",
        summary="산업안전보건관리비 세액공제를 신설함.",
        proc_dt="2026-08-07",
        proc_result="철회",
    ),
    bill("4", summary="학교 급식 위생 기준을 강화함.", propose_dt="2026-08-06"),
]


def test_three_paths_match_full_rebuild(cfg, tmp_path):
    enc = Encoder(HashEmbedder(), cfg.embedding, EmbeddingCache(tmp_path / "emb.sqlite"))
    idx = VectorIndex()
    apply_update(idx, render_corpus(BILLS, date(2026, 8, 1)), enc, cfg, day=date(2026, 8, 1))
    assert set(idx.docs) == {"PRC_1", "PRC_2", "PRC_3"}
    truth = render_corpus(BILLS, date(2026, 8, 8))
    plan = plan_update(idx, truth)
    assert plan.new == ["PRC_4"]
    assert plan.changed_text == ["PRC_2"]  # 소관위 회부
    assert plan.deleted == ["PRC_3"]  # 철회
    stats = apply_update(idx, truth, enc, cfg, day=date(2026, 8, 8))
    assert stats["plan"]["new"] == 1
    cd = content_diff(idx, truth)
    assert cd["stale_rate"] == 0 and cd["missing"] == 0 and cd["zombie"] == 0
    full = build_full(truth, enc, cfg)
    q = enc.queries(["간병비 지원", "급식 위생"])
    rd = retrieval_diff(idx, full, q, k=3)
    assert rd["order_mismatch"] == 0
    assert vector_diff(idx, full)["max_abs"] == 0.0


@pytest.mark.parametrize(
    ("paths", "expect"),
    [
        (Paths(deleted=False), {"zombie": 1, "stale_text": 0, "missing": 0}),
        (Paths(changed=False), {"zombie": 0, "stale_text": 1, "missing": 0}),
        (Paths(changed=False, deleted=False), {"zombie": 1, "stale_text": 1, "missing": 0}),
    ],
)
def test_disabled_path_leaves_stale_docs(cfg, paths, expect):
    enc = Encoder(HashEmbedder(), cfg.embedding)
    idx = VectorIndex()
    apply_update(idx, render_corpus(BILLS, date(2026, 8, 1)), enc, cfg, paths)
    truth = render_corpus(BILLS, date(2026, 8, 8))
    apply_update(idx, truth, enc, cfg, paths)
    cd = content_diff(idx, truth)
    assert {k: cd[k] for k in expect} == expect


def test_window_strategy_misses_old_bill_changes(cfg):
    enc = Encoder(HashEmbedder(), cfg.embedding)
    idx = VectorIndex()
    pdt = {b["bill_id"]: b["propose_dt"] for b in BILLS}
    apply_update(idx, render_corpus(BILLS, date(2026, 8, 1)), enc, cfg)
    truth = render_corpus(BILLS, date(2026, 8, 30))
    apply_update(idx, truth, enc, cfg, Paths(changed_window_days=7), date(2026, 8, 30), pdt)
    cd = content_diff(idx, truth)
    # 8/1 발의 의안의 회부(8/5)와 철회(8/7)는 30일 기준 7일 창 밖이라 반영되지 않는다
    assert cd["stale_text"] == 1 and cd["zombie"] == 1


def test_fingerprint_mismatch_refuses_incremental(cfg):
    enc = Encoder(HashEmbedder(), cfg.embedding)
    idx = VectorIndex({"fingerprint": "other"})
    with pytest.raises(ValueError):
        apply_update(idx, render_corpus(BILLS), enc, cfg)


def test_index_save_load_roundtrip(cfg, tmp_path):
    enc = Encoder(HashEmbedder(), cfg.embedding)
    idx = build_full(render_corpus(BILLS), enc, cfg)
    idx.save(tmp_path / "idx")
    back = VectorIndex.load(tmp_path / "idx")
    q = enc.queries(["전세사기"])
    assert back.search(q[0], 2) == idx.search(q[0], 2)
    assert back.state == idx.state


def test_pending_filter(cfg):
    enc = Encoder(HashEmbedder(), cfg.embedding)
    bills = [
        bill("5", summary="간병비 지원", cmt_proc_dt="2026-08-02", cmt_proc_result="대안반영폐기")
    ]
    idx = build_full(render_corpus(bills + BILLS[:1]), enc, cfg)
    q = enc.queries(["간병비"])[0]
    assert {d for d, _ in idx.search(q, 5)} == {"PRC_1", "PRC_5"}
    assert [d for d, _ in idx.search(q, 5, pending_only=True)] == ["PRC_1"]


def test_cache_hits_on_unchanged_chunks(cfg, tmp_path):
    enc = Encoder(HashEmbedder(), cfg.embedding, EmbeddingCache(tmp_path / "emb.sqlite"))
    build_full(render_corpus(BILLS), enc, cfg)
    misses = enc.misses
    build_full(render_corpus(BILLS), enc, cfg)
    assert enc.misses == misses and enc.hits >= misses


def test_cache_misses_when_library_version_changes(cfg, tmp_path, monkeypatch):
    cache = EmbeddingCache(tmp_path / "emb.sqlite")
    build_full(render_corpus(BILLS), Encoder(HashEmbedder(), cfg.embedding, cache), cfg)
    monkeypatch.setattr(embed, "version", lambda name: "0")
    enc = Encoder(HashEmbedder(), cfg.embedding, cache)
    build_full(render_corpus(BILLS), enc, cfg)
    assert enc.hits == 0 and enc.misses > 0


def test_reconstruct_diff_finds_late_registered_dates():
    day = date(2026, 8, 5)
    old = [bill("1"), bill("2"), bill("3"), bill("4")]
    new = [
        bill("1", committee_dt="2026-08-04"),  # 그날 이전 날짜가 나중에 채워짐
        bill("2", committee_dt="2026-08-20"),  # 그날 뒤의 일이라 되짚으면 같다
        bill("3", summary="정정된 요약문."),
    ]
    out = reconstruct_diff(old, new, day)
    assert out["n_compared"] == 3 and out["n_disappeared"] == 1
    assert {r["bill_no"]: r["fields"] for r in out["mismatches"]} == {
        "1": ["committee_dt"],
        "3": ["summary"],
    }


def test_snapshot_pair_leaves_nothing_only_with_all_paths(cfg):
    old = [bill("1"), bill("2"), bill("3")]
    new = [
        bill("1", committee_dt="2026-08-20"),
        bill("2", proc_dt="2026-08-21", proc_result="철회"),
        bill("3"),
        bill("4", propose_dt="2026-08-22"),
    ]
    enc = Encoder(HashEmbedder(), cfg.embedding)
    out = snapshot_pair(old, new, date(2026, 8, 30), cfg, enc, ["간병"])
    assert out["events"] == {"new": 1, "changed_text": 1, "changed_meta": 0, "deleted": 1}
    st = out["strategies"]
    assert st["full"]["stale_rate"] == 0 and st["full"]["missing"] == 0
    assert st["no_delete"]["zombie"] == 1 and st["no_change"]["stale_text"] == 1
