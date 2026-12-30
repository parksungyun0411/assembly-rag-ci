"""임베딩: sentence-transformers 모델(리비전 고정) + 청크 해시 기반 캐시.

rag-eval-harness의 ``SentenceTransformerEmbedder`` 는 모델 리비전을 받지 않아서 여기서 따로 감싼다.
``encode`` 는 같은 규약(L2 정규화된 float32 배열)을 따른다.

캐시 키는 (임베딩 코드 지문, 모델, 리비전, 최대 길이, 접두어를 붙인 글자)의 해시다. 코드 지문은 이 파일의
내용과 임베딩 라이브러리 버전에서 낸다. 설정만 키에 넣으면 이 파일이나 라이브러리를 바꾼 PR이 예전 벡터로
채점되어 게이트를 통과한다. 주석만 고쳐도 캐시가 빗나가지만, 다시 임베딩할 뿐 결과는 같다.
벡터를 바꾸는 코드는 이 파일 안에 둔다. 다른 파일에 두면 지문이 알아채지 못한다.
장치는 기본 CPU로 고정한다. GitHub 호스티드 러너와 같은 조건에서 재고, mps의 비결정성을 피하려는 것이다.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np

from assembly_rag.config import EmbeddingConfig

LIBRARIES = ("sentence-transformers", "transformers", "tokenizers", "torch", "numpy")


def code_fingerprint() -> str:
    """이 파일과 임베딩 라이브러리 버전의 해시."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    for name in LIBRARIES:
        h.update(f"\x1f{name}={version(name)}".encode())
    return h.hexdigest()


class Embedder(Protocol):
    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, cfg: EmbeddingConfig, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(cfg.model, revision=cfg.revision, device=device)
        self.model.max_seq_length = cfg.max_seq_length

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)


class HashEmbedder:
    """테스트용: 글자 2-gram을 해시해 만든 결정적 벡터. 모델을 받지 않는다."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for j in range(len(t) - 1):
                h = int.from_bytes(hashlib.md5(t[j : j + 2].encode()).digest()[:4], "little")
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB NOT NULL)")

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        uniq = list(dict.fromkeys(keys))
        for i in range(0, len(uniq), 500):
            part = uniq[i : i + 500]
            q = f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(part))})"
            for k, v in self.db.execute(q, part):
                out[k] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO emb (k, v) VALUES (?, ?)",
            ((k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()),
        )
        self.db.commit()

    def __len__(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM emb").fetchone()[0])


class Encoder:
    """접두어·캐시를 적용한 문서/질의 임베딩. 통계(캐시 적중·임베딩 시간)를 모은다."""

    def __init__(
        self,
        embedder: Embedder,
        cfg: EmbeddingConfig,
        cache: EmbeddingCache | None = None,
    ):
        self.embedder = embedder
        self.cfg = cfg
        self.cache = cache
        self.code = code_fingerprint()
        self.hits = 0
        self.misses = 0
        self.embed_seconds = 0.0

    def _key(self, text: str) -> str:
        cfg = self.cfg
        blob = "\x1f".join((self.code, cfg.model, cfg.revision, str(cfg.max_seq_length), text))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        t0 = time.perf_counter()
        v = self.embedder.encode(texts, batch_size=self.cfg.batch_size)
        self.embed_seconds += time.perf_counter() - t0
        return v

    def passages(self, texts: Sequence[str]) -> np.ndarray:
        prefixed = [self.cfg.passage_prefix + t for t in texts]
        if self.cache is None:
            self.misses += len(prefixed)
            return self._embed(prefixed)
        keys = [self._key(t) for t in prefixed]
        found = self.cache.get_many(keys)
        todo = list(dict.fromkeys(k for k in keys if k not in found))
        self.hits += len(keys) - sum(1 for k in keys if k not in found)
        self.misses += sum(1 for k in keys if k not in found)
        if todo:
            text_of = dict(zip(keys, prefixed, strict=True))
            vecs = self._embed([text_of[k] for k in todo])
            new = dict(zip(todo, vecs, strict=True))
            self.cache.put_many(new)
            found.update(new)
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([self.cfg.query_prefix + t for t in texts])


def open_cache(cache_dir: Path) -> EmbeddingCache:
    return EmbeddingCache(cache_dir / "emb.sqlite")
