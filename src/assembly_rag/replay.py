"""되짚은 날짜별 스냅샷으로 증분 전략을 하루씩 돌려 전체 재구축과 비교하는 실험.

스냅샷 하나(수집일 기준)에 든 단계별 날짜로 과거 날짜의 코퍼스를 되짚는다(``status.status_at``).
시작일에 모든 전략이 같은 색인으로 출발하고, 그 뒤 하루씩 전략별 증분 갱신을 적용한 다음
그날의 정답 코퍼스·전체 재구축 색인과 비교한다.

전략
- ``full``: 신규·변경·삭제 세 경로를 모두 켬(운영 경로)
- ``no_delete``: 삭제 경로를 끔(철회 의안이 남음)
- ``no_change``: 변경 경로를 끔(처리상태가 처음 넣은 그대로)
- ``new_only``: 신규만 반영
- ``window7``: 최근 7일 안에 발의된 의안만 다시 받아 반영(최근 목록만 훑는 흔한 방식)

임베딩은 청크 해시 캐시를 함께 쓰므로 같은 글자의 청크는 증분 색인과 재구축 색인에서 같은 벡터다.
이 실험의 검색 불일치는 내용(낡은 문서·좀비·누락)에서만 나온다. 임베딩 수치 차이는 따로 잰다
(``numeric_check``: 캐시 없이 다시 임베딩한 재구축과 비교).
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

from assembly_rag.config import PipelineConfig
from assembly_rag.diff import content_diff, retrieval_diff, vector_diff
from assembly_rag.docs import Doc, render_corpus, render_doc
from assembly_rag.embed import Encoder
from assembly_rag.incremental import Paths, apply_update, build_full
from assembly_rag.index import VectorIndex

STRATEGIES: dict[str, Paths] = {
    "full": Paths(),
    "no_delete": Paths(deleted=False),
    "no_change": Paths(changed=False),
    "new_only": Paths(changed=False, deleted=False),
    "window7": Paths(changed_window_days=7),
}


def day_events(prev: dict[str, Doc], cur: dict[str, Doc]) -> dict[str, int]:
    new = sum(1 for d in cur if d not in prev)
    deleted = sum(1 for d in prev if d not in cur)
    changed_text = changed_meta = 0
    for d, doc in cur.items():
        p = prev.get(d)
        if p is None:
            continue
        if p.text_hash != doc.text_hash:
            changed_text += 1
        elif p.meta_hash != doc.meta_hash:
            changed_meta += 1
    return {
        "new": new,
        "changed_text": changed_text,
        "changed_meta": changed_meta,
        "deleted": deleted,
    }


def replay(
    bills: list[dict[str, Any]],
    start: date,
    end: date,
    cfg: PipelineConfig,
    encoder: Encoder,
    queries: list[str],
    strategies: dict[str, Paths] | None = None,
    log=print,
) -> list[dict[str, Any]]:
    strategies = strategies or STRATEGIES
    qv = encoder.queries(queries)
    k = cfg.retrieval.depth
    pdt = {b["bill_id"]: b.get("propose_dt") or "" for b in bills}
    first = render_corpus(bills, start)
    base = build_full(first, encoder, cfg, start)
    indexes: dict[str, VectorIndex] = {}
    for name in strategies:
        idx = VectorIndex()
        apply_update(idx, first, encoder, cfg, day=start)
        indexes[name] = idx
    rows: list[dict[str, Any]] = []
    prev = first
    day = start
    t0 = time.perf_counter()
    cum = {"new": 0, "changed_text": 0, "changed_meta": 0, "deleted": 0}
    while day < end:
        day += timedelta(days=1)
        truth = render_corpus(bills, day)
        ev = day_events(prev, truth)
        for key in cum:
            cum[key] += ev[key]
        full = build_full(truth, encoder, cfg, day)
        for name, paths in strategies.items():
            idx = indexes[name]
            apply_update(idx, truth, encoder, cfg, paths, day, pdt)
            cd = content_diff(idx, truth)
            cd.pop("examples")
            rd = retrieval_diff(idx, full, qv, k)
            rdp = retrieval_diff(idx, full, qv, k, pending_only=True)
            rows.append(
                {
                    "day": day.isoformat(),
                    "strategy": name,
                    "events": ev,
                    "events_cum": dict(cum),
                    **cd,
                    "set_mismatch_rate": rd["set_mismatch_rate"],
                    "order_mismatch_rate": rd["order_mismatch_rate"],
                    "top1_mismatch_rate": rd["top1_mismatch_rate"],
                    "pending_set_mismatch_rate": rdp["set_mismatch_rate"],
                    "pending_order_mismatch_rate": rdp["order_mismatch_rate"],
                    "pending_top1_mismatch_rate": rdp["top1_mismatch_rate"],
                    "n_queries": rd["n_queries"],
                }
            )
        prev = truth
        if day.day == 1 or day == end:
            log(
                f"[replay] {day} 문서 {len(truth)}건, 누적 이벤트 {cum} ({time.perf_counter() - t0:.0f}s)"
            )
    del base
    return rows


def numeric_check(
    bills: list[dict[str, Any]],
    start: date,
    end: date,
    cfg: PipelineConfig,
    cached: Encoder,
    uncached: Encoder,
    queries: list[str],
) -> dict[str, Any]:
    """운영 경로(full)로 하루씩 갱신한 색인 대, 마지막 날 캐시 없이 처음부터 임베딩한 재구축 색인.

    증분 색인의 벡터는 날마다 다른 묶음(batch)으로 임베딩된 것이고 재구축은 한 번에 임베딩한 것이라,
    같은 글자라도 부동소수 결과가 조금 다를 수 있다. 그 차이가 검색 순위를 바꾸는지 본다.
    """
    idx = VectorIndex()
    day = start
    apply_update(idx, render_corpus(bills, day), cached, cfg, day=day)
    while day < end:
        day += timedelta(days=1)
        apply_update(idx, render_corpus(bills, day), cached, cfg, day=day)
    truth = render_corpus(bills, end)
    t0 = time.perf_counter()
    full = build_full(truth, uncached, cfg, end)
    rebuild_s = time.perf_counter() - t0
    qv = uncached.queries(queries)
    return {
        "content": {k: v for k, v in content_diff(idx, truth).items() if k != "examples"},
        "vectors": vector_diff(idx, full),
        "retrieval": retrieval_diff(idx, full, qv, cfg.retrieval.depth),
        "retrieval_pending": retrieval_diff(idx, full, qv, cfg.retrieval.depth, pending_only=True),
        "rebuild_seconds": round(rebuild_s, 1),
        "n_chunks": full.n_chunks,
    }


def reconstruct_diff(
    old: list[dict[str, Any]], new: list[dict[str, Any]], day: date
) -> dict[str, Any]:
    """되짚기 검증: 나중 스냅샷에서 ``day`` 로 되짚은 문서가 그날 실제로 받은 스냅샷의 문서와 같은가.

    두 스냅샷에 모두 있는 의안만 본다. 다르면 문서의 어느 부분이 다른지와, 어느 원천 필드가 원인인지를
    남긴다(그날 이전 날짜로 나중에 채워진 단계 날짜, 바뀐 의안명·요약문 등).
    """
    by_new = {b["bill_id"]: b for b in new}
    both = [(b, by_new[b["bill_id"]]) for b in old if b["bill_id"] in by_new]
    causes: dict[str, int] = {}
    rows = []
    for a, b in both:
        da, db = render_doc(a, day), render_doc(b, day)
        ha = (da.text_hash, da.meta_hash) if da else None
        hb = (db.text_hash, db.meta_hash) if db else None
        if ha == hb:
            continue
        fields = [
            k
            for k in sorted(set(a) | set(b))
            if a.get(k) != b.get(k)
            # 그날 뒤에 일어난 단계는 되짚을 때 빠지므로 원인이 아니다
            and not (k.endswith("_dt") and str(b.get(k) or "") > day.isoformat())
            and not k.endswith("_result")
        ]
        for k in fields:
            causes[k] = causes.get(k, 0) + 1
        rows.append(
            {
                "bill_no": a["bill_no"],
                "fields": fields,
                "header_then": da.header if da else None,
                "header_reconstructed": db.header if db else None,
            }
        )
    return {
        "day": day.isoformat(),
        "n_old": len(old),
        "n_compared": len(both),
        "n_disappeared": len(old) - len(both),
        "n_mismatch": len(rows),
        "mismatch_by_field": dict(sorted(causes.items(), key=lambda kv: -kv[1])),
        "mismatches": rows,
    }


def snapshot_pair(
    old: list[dict[str, Any]],
    new: list[dict[str, Any]],
    day_new: date,
    cfg: PipelineConfig,
    encoder: Encoder,
    queries: list[str],
) -> dict[str, Any]:
    """실제로 받은 두 스냅샷 사이를 한 번에 갱신했을 때, 끈 경로마다 무엇이 남는지 본다.

    ``replay`` 와 같은 비교지만 되짚은 상태를 쓰지 않는다. 하루 단위가 아니라 window7 은 뺀다.
    """
    before, truth = render_corpus(old), render_corpus(new)
    full = build_full(truth, encoder, cfg, day_new)
    qv = encoder.queries(queries)
    k = cfg.retrieval.depth
    strategies = {}
    for name in ("full", "no_delete", "no_change", "new_only"):
        idx = VectorIndex()
        apply_update(idx, before, encoder, cfg)
        apply_update(idx, truth, encoder, cfg, STRATEGIES[name], day_new)
        cd = content_diff(idx, truth)
        cd.pop("examples")
        strategies[name] = {
            **cd,
            "retrieval": retrieval_diff(idx, full, qv, k),
            "retrieval_pending": retrieval_diff(idx, full, qv, k, pending_only=True),
        }
    old_sum = {b["bill_id"]: b.get("summary") for b in old}
    return {
        "events": day_events(before, truth),
        "summary_changed": sum(
            1 for b in new if b["bill_id"] in old_sum and old_sum[b["bill_id"]] != b.get("summary")
        ),
        "n_docs_old": len(before),
        "n_docs_new": len(truth),
        "n_queries": len(queries),
        "strategies": strategies,
    }
