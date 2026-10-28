"""청크 벡터 색인: 정규화 내적 전수 탐색, 문서 점수는 청크 점수의 최댓값.

근사 색인(ANN)을 쓰지 않는다. 증분 색인과 전체 재구축의 차이를 잴 때 차이의 원인이
문서 내용(낡은 문서·좀비·누락)과 임베딩 수치에만 있도록 하려는 것이다.
저장 형식: ``chunks.jsonl``(청크 id·문서 id·청크 해시) + ``vectors.npy``(같은 순서) +
``docs.jsonl``(문서 해시·메타데이터·청크 id) + ``state.json``(기준일·설정 지문).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class DocEntry:
    docid: str
    text_hash: str
    meta_hash: str
    meta: dict[str, Any]
    chunk_ids: list[str] = field(default_factory=list)


class VectorIndex:
    def __init__(self, state: dict[str, Any] | None = None):
        self.docs: dict[str, DocEntry] = {}
        self._vec: dict[str, np.ndarray] = {}
        self._chunk_doc: dict[str, str] = {}
        self._chunk_hash: dict[str, str] = {}
        self.state: dict[str, Any] = dict(state or {})
        self._mat: tuple[list[str], np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.docs)

    @property
    def n_chunks(self) -> int:
        return len(self._vec)

    def add_doc(
        self,
        entry: DocEntry,
        chunk_hashes: list[str],
        vectors: np.ndarray,
    ) -> None:
        if entry.docid in self.docs:
            self.remove_doc(entry.docid)
        if len(entry.chunk_ids) != len(vectors) or len(chunk_hashes) != len(vectors):
            raise ValueError("청크 수와 벡터 수가 다릅니다")
        for cid, h, v in zip(entry.chunk_ids, chunk_hashes, vectors, strict=True):
            self._vec[cid] = np.asarray(v, dtype=np.float32)
            self._chunk_doc[cid] = entry.docid
            self._chunk_hash[cid] = h
        self.docs[entry.docid] = entry
        self._mat = None

    def remove_doc(self, docid: str) -> None:
        entry = self.docs.pop(docid, None)
        if entry is None:
            return
        for cid in entry.chunk_ids:
            self._vec.pop(cid, None)
            self._chunk_doc.pop(cid, None)
            self._chunk_hash.pop(cid, None)
        self._mat = None

    def update_meta(self, docid: str, meta: dict[str, Any], meta_hash: str) -> None:
        e = self.docs[docid]
        e.meta = dict(meta)
        e.meta_hash = meta_hash
        self._mat = None

    def chunk_vector(self, chunk_id: str) -> np.ndarray:
        return self._vec[chunk_id]

    def chunk_hash(self, chunk_id: str) -> str:
        return self._chunk_hash[chunk_id]

    def _matrix(self):
        """(청크 id 목록, 벡터 행렬, 청크별 문서 번호, 문서 id 목록, 문서별 계류 여부)."""
        if self._mat is None:
            ids = sorted(self._vec)
            mat = (
                np.stack([self._vec[c] for c in ids]).astype(np.float32)
                if ids
                else np.zeros((0, 1), dtype=np.float32)
            )
            doc_list = sorted(self.docs)
            pos = {d: i for i, d in enumerate(doc_list)}
            doc_idx = np.array([pos[self._chunk_doc[c]] for c in ids], dtype=np.int64)
            pending = np.array([bool(self.docs[d].meta.get("pending")) for d in doc_list])
            self._mat = (ids, mat, doc_idx, doc_list, pending)
        return self._mat

    def search_many(
        self, qvecs: np.ndarray, k: int, pending_only: bool = False
    ) -> list[list[tuple[str, float]]]:
        ids, mat, doc_idx, doc_list, pending = self._matrix()
        q = np.atleast_2d(np.asarray(qvecs, dtype=np.float32))
        if not ids:
            return [[] for _ in range(len(q))]
        scores = mat @ q.T  # (청크, 질의)
        out = []
        for j in range(q.shape[0]):
            best = np.full(len(doc_list), -np.inf, dtype=np.float64)
            np.maximum.at(best, doc_idx, scores[:, j].astype(np.float64))
            if pending_only:
                best[~pending] = -np.inf
            # 점수 내림차순, 같으면 문서 id 순(doc_list가 정렬돼 있어 번호 순 = id 순)
            order = np.lexsort((np.arange(len(doc_list)), -best))
            order = [i for i in order[:k] if np.isfinite(best[i])]
            out.append([(doc_list[i], float(best[i])) for i in order])
        return out

    def search(
        self, qvec: np.ndarray, k: int, pending_only: bool = False
    ) -> list[tuple[str, float]]:
        return self.search_many(np.asarray(qvec).reshape(1, -1), k, pending_only)[0]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        ids, mat = self._matrix()[:2]
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for cid in ids:
                f.write(
                    json.dumps(
                        {
                            "chunk_id": cid,
                            "docid": self._chunk_doc[cid],
                            "hash": self._chunk_hash[cid],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        np.save(d / "vectors.npy", mat)
        with open(d / "docs.jsonl", "w", encoding="utf-8") as f:
            for docid in sorted(self.docs):
                f.write(json.dumps(asdict(self.docs[docid]), ensure_ascii=False) + "\n")
        (d / "state.json").write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> VectorIndex:
        d = Path(directory)
        idx = cls(json.loads((d / "state.json").read_text()))
        mat = np.load(d / "vectors.npy")
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r, v in zip(rows, mat, strict=True):
            idx._vec[r["chunk_id"]] = v.astype(np.float32)
            idx._chunk_doc[r["chunk_id"]] = r["docid"]
            idx._chunk_hash[r["chunk_id"]] = r["hash"]
        with open(d / "docs.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = DocEntry(**json.loads(line))
                    idx.docs[e.docid] = e
        return idx

    @staticmethod
    def exists(directory: str | Path) -> bool:
        return (Path(directory) / "state.json").exists()
