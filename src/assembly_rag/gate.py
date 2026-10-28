"""PR 평가 게이트.

두 가지를 본다.
1. 검색 품질: 고정 코퍼스(``data/gate/v1``) × 고정 골든셋(``data/golden/v1``)으로 질의별 hit@k·MRR·nDCG를
   계산하고, 커밋해 둔 기준선(``results/baseline``)과 질의 단위로 비교한다.
2. 증분 정합성: 같은 코퍼스를 몇 개 날짜로 되짚어 증분 경로로 차례로 갱신한 색인과, 마지막 날짜로
   새로 만든 전체 재구축 색인을 비교한다. 낡은 문서·좀비·누락이 하나라도 있거나 검색 결과 순서가
   하나라도 다르면 실패다.

판정 규칙은 ``configs/gate.yaml`` 에 있고, 심어 둔 회귀를 돌리기 전에 정해 두었다(reports/BUILD_LOG.md).
골든셋·코퍼스 파일의 SHA-256이 기록과 다르면 비교 자체를 하지 않고 실패한다.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from rag_eval.metrics import evaluate_query
from rag_eval.stats import mcnemar_test
from rag_eval.types import GoldenSet, read_jsonl, write_jsonl

from assembly_rag.collect import load_snapshot
from assembly_rag.config import PipelineConfig
from assembly_rag.diff import content_diff, retrieval_diff
from assembly_rag.docs import render_corpus
from assembly_rag.embed import Encoder
from assembly_rag.incremental import apply_update, build_full
from assembly_rag.index import VectorIndex

KS = (1, 5, 10)
EPS = 1e-9


def file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class GateConfig:
    golden_dir: Path
    corpus_path: Path
    corpus_sha256: str
    baseline_dir: Path
    max_drop: dict[str, float]
    mcnemar_metric: str = "hit@10"
    mcnemar_alpha: float = 0.05
    checkpoints: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> GateConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls(
            golden_dir=Path(raw["golden_dir"]),
            corpus_path=Path(raw["corpus"]["path"]),
            corpus_sha256=raw["corpus"]["sha256"],
            baseline_dir=Path(raw["baseline_dir"]),
            max_drop={k: float(v) for k, v in raw["max_drop"].items()},
            mcnemar_metric=raw.get("mcnemar", {}).get("metric", "hit@10"),
            mcnemar_alpha=float(raw.get("mcnemar", {}).get("alpha", 0.05)),
            checkpoints=[str(d) for d in raw.get("consistency", {}).get("checkpoints", [])],
        )


def golden_sha(golden_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ("queries.jsonl", "qrels.jsonl"):
        h.update(name.encode())
        h.update((golden_dir / name).read_bytes())
    return h.hexdigest()


def check_integrity(gc: GateConfig) -> list[str]:
    """골든셋·코퍼스가 고정한 그대로인지. 문제 목록(비면 통과)."""
    problems = []
    manifest = json.loads((gc.golden_dir / "MANIFEST.json").read_text())
    gs = golden_sha(gc.golden_dir)
    if manifest.get("sha256") != gs:
        problems.append(f"골든셋 해시 {gs[:12]} ≠ MANIFEST {str(manifest.get('sha256'))[:12]}")
    cs = file_sha(gc.corpus_path)
    if cs != gc.corpus_sha256:
        problems.append(f"코퍼스 해시 {cs[:12]} ≠ gate.yaml {gc.corpus_sha256[:12]}")
    return problems


def evaluate_golden(
    cfg: PipelineConfig, bills: list[dict[str, Any]], golden: GoldenSet, encoder: Encoder
) -> tuple[list[dict[str, Any]], VectorIndex]:
    index = build_full(render_corpus(bills), encoder, cfg)
    qids = golden.judged_qids()
    qv = encoder.queries([golden.queries[q] for q in qids])
    results = index.search_many(qv, cfg.retrieval.depth)
    rows = []
    for qid, res in zip(qids, results, strict=True):
        docids = [d for d, _ in res]
        rows.append({"qid": qid, "docids": docids, **evaluate_query(docids, golden.qrels[qid], KS)})
    return rows, index


def consistency_check(
    cfg: PipelineConfig,
    bills: list[dict[str, Any]],
    encoder: Encoder,
    checkpoints: list[str],
    queries: list[str],
) -> dict[str, Any]:
    """되짚은 날짜마다 증분 갱신을 적용한 색인 대 마지막 날짜 전체 재구축.

    날짜 사이에 신규·본문 변경·삭제가 각각 한 번 이상 일어나야 세 경로를 모두 시험한 것이다.
    하나라도 없으면 코퍼스가 그 경로를 시험하지 못하므로 실패로 본다. 이벤트 수는 갱신 코드가 아니라
    정답 코퍼스끼리 비교해 센다(갱신 코드가 잘못 세는 경우와 섞이지 않게).
    """
    from assembly_rag.replay import day_events

    days = [date.fromisoformat(d) for d in checkpoints]
    idx = VectorIndex()
    steps = []
    coverage = {"new": 0, "changed_text": 0, "changed_meta": 0, "deleted": 0}
    prev = None
    for d in days:
        truth_d = render_corpus(bills, d)
        st = apply_update(idx, truth_d, encoder, cfg, day=d)
        steps.append({"day": d.isoformat(), **st["plan"]})
        if prev is not None:
            for k, v in day_events(prev, truth_d).items():
                coverage[k] += v
        prev = truth_d
    truth = prev
    full = build_full(truth, encoder, cfg, days[-1])
    qv = encoder.queries(queries)
    cd = content_diff(idx, truth)
    rd = retrieval_diff(idx, full, qv, cfg.retrieval.depth)
    rdp = retrieval_diff(idx, full, qv, cfg.retrieval.depth, pending_only=True)
    untested = [k for k in ("new", "changed_text", "deleted") if coverage[k] == 0]
    ok = (
        not untested
        and cd["stale_text"] + cd["stale_meta"] + cd["zombie"] + cd["missing"] == 0
        and rd["order_mismatch"] == 0
        and rdp["order_mismatch"] == 0
    )
    return {
        "ok": ok,
        "steps": steps,
        "coverage": coverage,
        "untested_paths": untested,
        "content": cd,
        "retrieval": rd,
        "retrieval_pending": rdp,
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(r[key]) for r in rows) / len(rows) if rows else 0.0


def decide(
    cand: list[dict[str, Any]], base: list[dict[str, Any]], gc: GateConfig
) -> dict[str, Any]:
    by_base = {r["qid"]: r for r in base}
    if sorted(by_base) != sorted(r["qid"] for r in cand):
        return {"pass": False, "reasons": ["후보와 기준선의 질의 목록이 다릅니다"], "metrics": {}}
    base_al = [by_base[r["qid"]] for r in cand]
    reasons = []
    metrics = {}
    for m, drop in gc.max_drop.items():
        b, c = _mean(base_al, m), _mean(cand, m)
        metrics[m] = {"baseline": b, "candidate": c, "delta": c - b, "max_drop": drop}
        if c - b <= -drop + EPS:
            reasons.append(f"{m} {b:.3f} → {c:.3f} (하락 {b - c:.3f} ≥ {drop})")
    mm = gc.mcnemar_metric
    res = mcnemar_test([float(r[mm]) for r in cand], [float(r[mm]) for r in base_al])
    # b: 후보만 성공, c: 기준선만 성공
    worse = res.c > res.b
    mcn = {
        "metric": mm,
        "cand_only": res.b,
        "base_only": res.c,
        "p": res.p_value,
        "method": res.method,
    }
    if worse and res.p_value < gc.mcnemar_alpha:
        reasons.append(
            f"McNemar {mm}: 기준선만 맞힌 질의 {res.c} 대 후보만 {res.b}, p={res.p_value:.4f}"
        )
    changed = sum(1 for r, b in zip(cand, base_al, strict=True) if r["docids"] != b["docids"])
    return {
        "pass": not reasons,
        "reasons": reasons,
        "metrics": metrics,
        "mcnemar": mcn,
        "queries_with_changed_ranking": changed,
    }


def run_gate(
    cfg_path: str | Path,
    gate_path: str | Path,
    encoder_factory,
    out_dir: str | Path | None = None,
    write_baseline: bool = False,
    skip_consistency: bool = False,
    log=print,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    cfg = PipelineConfig.load(cfg_path)
    gc = GateConfig.load(gate_path)
    problems = check_integrity(gc)
    if problems:
        out = {"pass": False, "reasons": problems, "integrity": False}
        _write(out_dir, out, [])
        return out
    timings: dict[str, float] = {}
    t = time.perf_counter()
    encoder: Encoder = encoder_factory(cfg)
    timings["load_model"] = time.perf_counter() - t
    bills = load_snapshot(gc.corpus_path)
    golden = GoldenSet.load(gc.golden_dir)
    t = time.perf_counter()
    rows, _ = evaluate_golden(cfg, bills, golden, encoder)
    timings["evaluate"] = time.perf_counter() - t
    embed_stats = {
        "hits": encoder.hits,
        "misses": encoder.misses,
        "embed_seconds": encoder.embed_seconds,
    }
    meta = {
        "fingerprint": cfg.fingerprint(),
        "golden_sha256": golden_sha(gc.golden_dir),
        "corpus_sha256": gc.corpus_sha256,
        "n_queries": len(rows),
        "n_docs": len(bills),
    }
    if write_baseline:
        gc.baseline_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(gc.baseline_dir / "per_query.jsonl", rows)
        summary = {**meta, **{m: _mean(rows, m) for m in rows[0] if m not in ("qid", "docids")}}
        (gc.baseline_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        log(f"[gate] 기준선 저장: {gc.baseline_dir}")
    base_summary = json.loads((gc.baseline_dir / "summary.json").read_text())
    reasons_pre = []
    for k in ("golden_sha256", "corpus_sha256"):
        if base_summary.get(k) != meta[k]:
            reasons_pre.append(f"기준선의 {k}가 현재와 다릅니다. 기준선을 다시 고정해야 합니다")
    decision = decide(rows, list(read_jsonl(gc.baseline_dir / "per_query.jsonl")), gc)
    decision["reasons"] = reasons_pre + decision["reasons"]
    if not skip_consistency and gc.checkpoints:
        t = time.perf_counter()
        cons = consistency_check(
            cfg, bills, encoder, gc.checkpoints, [golden.queries[q] for q in golden.judged_qids()]
        )
        timings["consistency"] = time.perf_counter() - t
        decision["consistency"] = cons
        if cons["untested_paths"]:
            decision["reasons"].append(
                "증분 정합성: 되짚은 날짜 사이에 이벤트가 없어 시험하지 못한 경로 "
                + ", ".join(cons["untested_paths"])
            )
        elif not cons["ok"]:
            c = cons["content"]
            decision["reasons"].append(
                "증분 정합성: 낡은 문서 {} · 메타 {} · 좀비 {} · 누락 {}, 검색 순서 불일치 {}/{}".format(
                    c["stale_text"],
                    c["stale_meta"],
                    c["zombie"],
                    c["missing"],
                    cons["retrieval"]["order_mismatch"]
                    + cons["retrieval_pending"]["order_mismatch"],
                    cons["retrieval"]["n_queries"] * 2,
                )
            )
    decision["pass"] = not decision["reasons"]
    timings["total"] = time.perf_counter() - t_all
    out = {
        **decision,
        "integrity": True,
        "meta": meta,
        "embedding": {
            **embed_stats,
            "cache_hits_total": encoder.hits,
            "cache_misses_total": encoder.misses,
        },
        "timings": {k: round(v, 3) for k, v in timings.items()},
    }
    _write(out_dir, out, rows)
    return out


def _write(out_dir: str | Path | None, out: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    if out_dir is None:
        return
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "gate.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    if rows:
        write_jsonl(d / "per_query.jsonl", rows)


def render_summary(out: dict[str, Any]) -> str:
    """PR 코멘트·작업 요약에 붙일 마크다운."""
    lines = [f"게이트 판정: {'통과' if out['pass'] else '실패'}", ""]
    if out.get("reasons"):
        lines += ["실패 이유", ""] + [f"- {r}" for r in out["reasons"]] + [""]
    if out.get("metrics"):
        lines += ["| 지표 | 기준선 | 후보 | 차이 | 허용 하락 |", "|---|---:|---:|---:|---:|"]
        for m, v in out["metrics"].items():
            lines.append(
                f"| {m} | {v['baseline']:.3f} | {v['candidate']:.3f} | {v['delta']:+.3f} | {v['max_drop']} |"
            )
        lines.append("")
    if "mcnemar" in out:
        mc = out["mcnemar"]
        lines.append(
            f"McNemar({mc['metric']}): 후보만 맞힘 {mc['cand_only']}, 기준선만 맞힘 {mc['base_only']}, p={mc['p']:.4f}"
        )
    if "consistency" in out:
        c = out["consistency"]
        lines.append(
            f"증분 정합성: {'일치' if c['ok'] else '불일치'} (되짚은 날짜 {len(c['steps'])}개)"
        )
    if "timings" in out:
        lines.append("소요(초): " + ", ".join(f"{k} {v}" for k, v in out["timings"].items()))
    return "\n".join(lines) + "\n"
