from __future__ import annotations

import json
from pathlib import Path

from assembly_rag.embed import Encoder, HashEmbedder
from assembly_rag.experiments import patch_header, summarize_gate_dir
from assembly_rag.gate import GateConfig, consistency_check, decide, golden_sha

from .conftest import bill


def _gc(**kw) -> GateConfig:
    base = dict(
        golden_dir=Path("."),
        corpus_path=Path("."),
        corpus_sha256="",
        baseline_dir=Path("."),
        max_drop={"hit@10": 0.05, "mrr": 0.05},
    )
    base.update(kw)
    return GateConfig(**base)


def _rows(hits: list[int], mrr: float = 0.5) -> list[dict]:
    return [
        {"qid": f"q{i}", "docids": [str(h)], "hit@10": float(h), "mrr": mrr * h}
        for i, h in enumerate(hits)
    ]


def test_identical_run_passes():
    base = _rows([1] * 30 + [0] * 10)
    out = decide(base, base, _gc())
    assert out["pass"] and out["queries_with_changed_ranking"] == 0


def test_one_query_drop_is_within_tolerance():
    base = _rows([1] * 30 + [0] * 10)
    cand = _rows([0] + [1] * 29 + [0] * 10)
    out = decide(cand, base, _gc())
    assert out["pass"], out["reasons"]  # 1/40 = 0.025 < 0.05


def test_two_query_drop_fails_threshold():
    base = _rows([1] * 30 + [0] * 10)
    cand = _rows([0, 0] + [1] * 28 + [0] * 10)
    out = decide(cand, base, _gc())
    assert not out["pass"]
    assert any(r.startswith("hit@10") for r in out["reasons"])


def test_mcnemar_flags_when_thresholds_loose():
    base = _rows([1] * 40)
    cand = _rows([0] * 8 + [1] * 32)
    out = decide(cand, base, _gc(max_drop={"hit@10": 0.5}))
    assert not out["pass"]
    assert any("McNemar" in r for r in out["reasons"])


def test_query_set_mismatch_fails():
    out = decide(_rows([1, 1]), _rows([1, 1, 1]), _gc())
    assert not out["pass"]


def test_consistency_check_passes_for_correct_paths(cfg):
    bills = [
        bill("1", summary="간병비 지원.", committee_dt="2026-08-03"),
        bill("2", summary="전세사기 지원.", proc_dt="2026-08-10", proc_result="철회"),
        bill("3", summary="급식 위생.", propose_dt="2026-08-12"),
    ]
    enc = Encoder(HashEmbedder(), cfg.embedding)
    out = consistency_check(cfg, bills, enc, ["2026-08-01", "2026-08-05", "2026-08-20"], ["간병"])
    assert out["ok"], out
    assert out["coverage"]["new"] == 1 and out["coverage"]["deleted"] == 1


def test_consistency_check_fails_when_a_path_is_untested(cfg):
    bills = [bill("1", summary="간병비 지원.", committee_dt="2026-08-03")]
    enc = Encoder(HashEmbedder(), cfg.embedding)
    out = consistency_check(cfg, bills, enc, ["2026-08-01", "2026-08-05"], ["간병"])
    assert not out["ok"] and set(out["untested_paths"]) == {"new", "deleted"}


def test_golden_sha_changes_with_content(tmp_path):
    (tmp_path / "queries.jsonl").write_text('{"qid": "q1", "text": "a"}\n')
    (tmp_path / "qrels.jsonl").write_text('{"qid": "q1", "docid": "d", "grade": 1}\n')
    a = golden_sha(tmp_path)
    (tmp_path / "qrels.jsonl").write_text('{"qid": "q1", "docid": "e", "grade": 1}\n')
    assert golden_sha(tmp_path) != a


def test_patch_header_and_summary(tmp_path):
    p = tmp_path / "P01-x.patch"
    p.write_text("제목: 청크 축소\n분류: 청크\n\ndiff --git a/x b/x\n제목: 무시\n")
    assert patch_header(p) == {"제목": "청크 축소", "분류": "청크"}
    for name, ok in (("a", True), ("b", False)):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "gate.json").write_text(json.dumps({"pass": ok, "reasons": [], "metrics": {}}))
    s = summarize_gate_dir(tmp_path / "runs", "detected")
    assert s["n"] == 2 and s["detected"] == 1
