"""환경 변수와 설정 파일. 키는 코드·저장소에 두지 않고 ``.env`` (커밋 제외)에서 읽는다."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default_factory=lambda: _env("ASSEMBLY_API_KEY"), repr=False)
    calls_per_second: float = field(
        default_factory=lambda: float(_env("ASSEMBLY_CALLS_PER_SECOND", "1"))
    )
    daily_call_budget: int = field(
        default_factory=lambda: int(_env("ASSEMBLY_DAILY_CALL_BUDGET", "20000"))
    )
    data_dir: Path = field(default_factory=lambda: Path(_env("ARC_DATA_DIR", "data")))
    emb_cache_dir: Path = field(default_factory=lambda: Path(_env("EMB_CACHE_DIR") or ".cache/emb"))

    @property
    def keyless(self) -> bool:
        return not self.api_key

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def snapshot_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    revision: str
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    max_seq_length: int = 512
    batch_size: int = 32


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_chars: int = 400
    overlap_chars: int = 80


@dataclass(frozen=True)
class DocumentConfig:
    # 모든 청크 앞에 의안명을 붙인다. 처리상태 줄은 첫 청크에만 들어간다.
    title_in_chunks: bool = True
    status_line: bool = True


@dataclass(frozen=True)
class RetrievalConfig:
    depth: int = 10


@dataclass(frozen=True)
class PipelineConfig:
    embedding: EmbeddingConfig
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    document: DocumentConfig = field(default_factory=DocumentConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PipelineConfig:
        return cls(
            embedding=EmbeddingConfig(**raw["embedding"]),
            chunking=ChunkingConfig(**raw.get("chunking", {})),
            document=DocumentConfig(**raw.get("document", {})),
            retrieval=RetrievalConfig(**raw.get("retrieval", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """색인 내용에 영향을 주는 설정의 해시. 검색 깊이·배치 크기는 뺀다."""
        d = self.to_dict()
        d.pop("retrieval")
        d["embedding"].pop("batch_size")
        blob = json.dumps(d, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
