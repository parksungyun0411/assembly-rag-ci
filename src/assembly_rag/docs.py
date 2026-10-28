"""스냅샷의 의안 → 색인 문서 → 청크.

문서 하나 = 의안 하나(문서 id는 BILL_ID). 문서 본문은 제안이유 및 주요내용이고, 첫 줄에
의안번호·제안일·제안자·소관위·처리상태를 담은 머리줄을 둔다. 청크마다 의안명을 앞에 붙이고,
머리줄은 첫 청크에만 넣는다. 그래서 처리상태가 바뀌면 첫 청크만 다시 임베딩하면 된다.

해시 두 가지
- ``text_hash``: 임베딩에 들어가는 글자(의안명·머리줄·본문). 바뀌면 다시 임베딩한다.
- ``meta_hash``: 검색 필터에 쓰는 메타데이터(계류 여부·상태). 바뀌면 필터 값을 고친다.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from assembly_rag.config import ChunkingConfig, DocumentConfig
from assembly_rag.status import status_at

SUMMARY_HEADER = re.compile(r"^\s*제안이유\s*및\s*주요\s*내용\s*")
SENTENCE_END = re.compile(r"(?<=[.。])\s+")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_summary(summary: str | None) -> str:
    if not summary:
        return ""
    s = SUMMARY_HEADER.sub("", summary.replace("\r\n", "\n"))
    lines = [re.sub(r"[ \t　]+", " ", ln).strip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln)


@dataclass(frozen=True)
class Doc:
    docid: str
    title: str
    header: str
    body: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def text_hash(self) -> str:
        return sha("\x1f".join((self.title, self.header, self.body)))

    @property
    def meta_hash(self) -> str:
        return sha(json.dumps(self.meta, sort_keys=True, ensure_ascii=False))


def render_doc(bill: dict[str, Any], day: date | None = None) -> Doc | None:
    """``day`` 기준 문서. 색인에 없어야 하는 의안(발의 전·철회)은 None."""
    st = status_at(bill, day)
    if st is None:
        return None
    date_part = f" {st['date']}" if st["date"] else ""
    header = (
        f"의안번호 {bill['bill_no']} | 제안일 {bill.get('propose_dt') or '미상'} | "
        f"{bill.get('proposer') or '제안자 미상'} | 소관위 {st['committee'] or '미정'} | "
        f"처리상태 {st['label']}{date_part}"
    )
    meta = {
        "bill_no": bill["bill_no"],
        "pending": st["pending"],
        "status": st["label"],
        "committee": st["committee"],
    }
    return Doc(
        docid=bill["bill_id"],
        title=bill.get("bill_name") or "",
        header=header,
        body=clean_summary(bill.get("summary")) or "(제안이유 및 주요내용 없음)",
        meta=meta,
    )


def render_corpus(bills: list[dict[str, Any]], day: date | None = None) -> dict[str, Doc]:
    out: dict[str, Doc] = {}
    for b in bills:
        d = render_doc(b, day)
        if d is not None:
            out[d.docid] = d
    return out


def _sentences(body: str) -> list[str]:
    out: list[str] = []
    for para in body.split("\n"):
        out.extend(s for s in SENTENCE_END.split(para) if s.strip())
    return out


def split_body(body: str, cfg: ChunkingConfig) -> list[str]:
    """문장 단위로 ``chunk_chars`` 까지 채운다. 문장 하나가 그보다 길면 글자 수로 자른다.
    다음 청크는 앞 청크 끝 문장들(합계 ``overlap_chars`` 이하)로 시작한다."""
    size = max(1, cfg.chunk_chars)
    # 겹침이 청크 크기에 가까우면 같은 문장이 청크마다 반복되므로 절반으로 묶는다
    overlap = min(cfg.overlap_chars, size // 2)
    units: list[str] = []
    for s in _sentences(body):
        if len(s) <= size:
            units.append(s)
        else:
            units.extend(s[i : i + size] for i in range(0, len(s), size))
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for u in units:
        add = len(u) + (1 if cur else 0)
        if cur and cur_len + add > size:
            chunks.append(" ".join(cur))
            keep: list[str] = []
            kept = 0
            for prev in reversed(cur):
                if kept + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                kept += len(prev) + 1
            cur, cur_len = keep, max(0, kept - 1)
            add = len(u) + (1 if cur else 0)
        cur.append(u)
        cur_len += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [""]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    docid: str
    text: str

    @property
    def hash(self) -> str:
        return sha(self.text)


def chunk_doc(doc: Doc, chunking: ChunkingConfig, document: DocumentConfig) -> list[Chunk]:
    out = []
    for i, piece in enumerate(split_body(doc.body, chunking)):
        parts = []
        if document.title_in_chunks or i == 0:
            parts.append(doc.title)
        if document.status_line and i == 0:
            parts.append(doc.header)
        parts.append(piece)
        out.append(Chunk(f"{doc.docid}#{i}", doc.docid, "\n".join(p for p in parts if p)))
    return out
