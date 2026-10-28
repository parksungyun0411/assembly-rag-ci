"""증분 갱신(신규·변경·삭제 세 경로)과 전체 재구축.

갱신 계획은 색인에 든 문서 해시와 새 스냅샷의 문서 해시를 비교해 만든다.
- 신규: 스냅샷에 있고 색인에 없는 문서 → 청크 임베딩 후 추가
- 변경: 둘 다 있는데 ``text_hash`` 가 다르면 다시 청크·임베딩(바뀌지 않은 청크는 캐시 적중),
  ``meta_hash`` 만 다르면 필터용 메타데이터만 고침
- 삭제: 색인에 있고 스냅샷에 없는 문서(철회 등) → 청크 제거

``Paths`` 로 경로를 하나씩 끌 수 있다. 증분 경로가 빠졌을 때 낡은 문서가 얼마나 쌓이는지
재는 실험(``replay``)에서 쓴다. 운영 경로는 셋 다 켠 기본값이다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from assembly_rag.config import PipelineConfig
from assembly_rag.docs import Doc, chunk_doc
from assembly_rag.embed import Encoder
from assembly_rag.index import DocEntry, VectorIndex


@dataclass(frozen=True)
class Paths:
    new: bool = True
    changed: bool = True
    deleted: bool = True
    # 정해 두면 발의일이 기준일로부터 이 일수 안인 의안만 변경·삭제를 반영한다
    # (최근 발의 목록만 다시 받는 방식)
    changed_window_days: int | None = None


ALL_PATHS = Paths()


@dataclass
class Plan:
    new: list[str] = field(default_factory=list)
    changed_text: list[str] = field(default_factory=list)
    changed_meta: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0

    def counts(self) -> dict[str, int]:
        return {
            "new": len(self.new),
            "changed_text": len(self.changed_text),
            "changed_meta": len(self.changed_meta),
            "deleted": len(self.deleted),
            "unchanged": self.unchanged,
        }


def plan_update(index: VectorIndex, corpus: dict[str, Doc]) -> Plan:
    plan = Plan()
    for docid in sorted(corpus):
        doc = corpus[docid]
        entry = index.docs.get(docid)
        if entry is None:
            plan.new.append(docid)
        elif entry.text_hash != doc.text_hash:
            plan.changed_text.append(docid)
        elif entry.meta_hash != doc.meta_hash:
            plan.changed_meta.append(docid)
        else:
            plan.unchanged += 1
    plan.deleted = sorted(d for d in index.docs if d not in corpus)
    return plan


def _embed_docs(index: VectorIndex, docs: list[Doc], encoder: Encoder, cfg: PipelineConfig) -> int:
    chunked = [(d, chunk_doc(d, cfg.chunking, cfg.document)) for d in docs]
    texts = [c.text for _, cs in chunked for c in cs]
    vecs = encoder.passages(texts) if texts else np.zeros((0, 0), dtype=np.float32)
    pos = 0
    for d, cs in chunked:
        n = len(cs)
        index.add_doc(
            DocEntry(d.docid, d.text_hash, d.meta_hash, dict(d.meta), [c.chunk_id for c in cs]),
            [c.hash for c in cs],
            vecs[pos : pos + n],
        )
        pos += n
    return len(texts)


def _in_window(
    docid: str, day: date | None, window: int | None, propose_dt: dict[str, str]
) -> bool:
    if window is None or day is None:
        return True
    p = propose_dt.get(docid)
    if not p:
        return False
    return (day - date.fromisoformat(p[:10])).days <= window


def apply_update(
    index: VectorIndex,
    corpus: dict[str, Doc],
    encoder: Encoder,
    cfg: PipelineConfig,
    paths: Paths = ALL_PATHS,
    day: date | None = None,
    propose_dt: dict[str, str] | None = None,
) -> dict[str, object]:
    """계획을 세워 적용하고 통계를 돌려준다. 색인의 설정 지문이 다르면 증분 갱신을 거부한다."""
    fp = cfg.fingerprint()
    if index.state.get("fingerprint") not in (None, fp):
        raise ValueError(
            f"색인 설정 지문 {index.state.get('fingerprint')} ≠ 현재 설정 {fp}: 전체 재구축이 필요합니다"
        )
    t0 = time.perf_counter()
    hits0, misses0 = encoder.hits, encoder.misses
    plan = plan_update(index, corpus)
    window = paths.changed_window_days
    pdt = propose_dt or {}
    to_embed: list[Doc] = []
    if paths.new:
        to_embed += [corpus[d] for d in plan.new]
    if paths.changed:
        to_embed += [corpus[d] for d in plan.changed_text if _in_window(d, day, window, pdt)]
    n_chunks = _embed_docs(index, to_embed, encoder, cfg)
    if paths.changed:
        for d in plan.changed_meta:
            if _in_window(d, day, window, pdt):
                index.update_meta(d, corpus[d].meta, corpus[d].meta_hash)
    if paths.deleted:
        for d in plan.deleted:
            if _in_window(d, day, window, pdt):
                index.remove_doc(d)
    index.state.update(
        {"fingerprint": fp, "as_of": day.isoformat() if day else index.state.get("as_of")}
    )
    return {
        "plan": plan.counts(),
        "embedded_chunks": n_chunks,
        "cache_hits": encoder.hits - hits0,
        "cache_misses": encoder.misses - misses0,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def build_full(
    corpus: dict[str, Doc], encoder: Encoder, cfg: PipelineConfig, day: date | None = None
) -> VectorIndex:
    index = VectorIndex(
        {"fingerprint": cfg.fingerprint(), "as_of": day.isoformat() if day else None}
    )
    _embed_docs(index, [corpus[d] for d in sorted(corpus)], encoder, cfg)
    return index
