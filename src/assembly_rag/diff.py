"""증분 색인과 기준(스냅샷·전체 재구축) 사이의 차이.

내용 차이 (색인 대 스냅샷)
- 낡은 문서(stale): 둘 다 있는데 해시가 다름. 본문 해시가 다르면 ``stale_text``, 메타데이터만 다르면 ``stale_meta``
- 좀비(zombie): 색인에만 있음(철회됐는데 남은 문서)
- 누락(missing): 스냅샷에만 있음
- 낡은 문서 비율 = (stale_text + stale_meta + zombie) / 색인 문서 수

검색 차이 (증분 색인 대 전체 재구축, 같은 질의)
- 집합 불일치: 상위 k 문서 집합이 다름
- 순서 불일치: 상위 k 목록(순서 포함)이 다름
- 1위 불일치: 1위 문서가 다름
- 계류 의안만 거르는 필터를 켠 경우와 끈 경우를 따로 잰다
"""

from __future__ import annotations

from typing import Any

import numpy as np

from assembly_rag.docs import Doc
from assembly_rag.index import VectorIndex


def content_diff(index: VectorIndex, corpus: dict[str, Doc]) -> dict[str, Any]:
    stale_text, stale_meta, zombie = [], [], []
    for d, e in index.docs.items():
        doc = corpus.get(d)
        if doc is None:
            zombie.append(d)
        elif e.text_hash != doc.text_hash:
            stale_text.append(d)
        elif e.meta_hash != doc.meta_hash:
            stale_meta.append(d)
    missing = [d for d in corpus if d not in index.docs]
    n = len(index.docs)
    bad = len(stale_text) + len(stale_meta) + len(zombie)
    return {
        "n_index": n,
        "n_truth": len(corpus),
        "stale_text": len(stale_text),
        "stale_meta": len(stale_meta),
        "zombie": len(zombie),
        "missing": len(missing),
        "stale_rate": bad / n if n else 0.0,
        "missing_rate": len(missing) / len(corpus) if corpus else 0.0,
        "examples": {
            "stale_text": sorted(stale_text)[:5],
            "stale_meta": sorted(stale_meta)[:5],
            "zombie": sorted(zombie)[:5],
            "missing": sorted(missing)[:5],
        },
    }


def retrieval_diff(
    a: VectorIndex, b: VectorIndex, qvecs: np.ndarray, k: int, pending_only: bool = False
) -> dict[str, Any]:
    ra = a.search_many(qvecs, k, pending_only)
    rb = b.search_many(qvecs, k, pending_only)
    n = len(ra)
    set_mis = order_mis = top1_mis = 0
    jac = []
    for x, y in zip(ra, rb, strict=True):
        dx, dy = [d for d, _ in x], [d for d, _ in y]
        sx, sy = set(dx), set(dy)
        set_mis += sx != sy
        order_mis += dx != dy
        top1_mis += dx[:1] != dy[:1]
        jac.append(len(sx & sy) / len(sx | sy) if (sx | sy) else 1.0)
    return {
        "n_queries": n,
        "k": k,
        "pending_only": pending_only,
        "set_mismatch": set_mis,
        "order_mismatch": order_mis,
        "top1_mismatch": top1_mis,
        "set_mismatch_rate": set_mis / n if n else 0.0,
        "order_mismatch_rate": order_mis / n if n else 0.0,
        "top1_mismatch_rate": top1_mis / n if n else 0.0,
        "mean_jaccard": float(np.mean(jac)) if jac else 1.0,
    }


def vector_diff(a: VectorIndex, b: VectorIndex) -> dict[str, Any]:
    """두 색인에 같은 id·같은 해시로 있는 청크끼리 벡터 차이(임베딩 수치 재현성)."""
    common = [c for c in a._vec if c in b._vec and a.chunk_hash(c) == b.chunk_hash(c)]
    if not common:
        return {"n_common": 0, "max_abs": None, "n_nonzero": 0}
    diffs = np.array([float(np.max(np.abs(a.chunk_vector(c) - b.chunk_vector(c)))) for c in common])
    return {
        "n_common": len(common),
        "max_abs": float(diffs.max()),
        "mean_abs_max": float(diffs.mean()),
        "n_nonzero": int((diffs > 0).sum()),
    }
