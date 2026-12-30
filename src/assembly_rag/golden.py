"""골든셋 작성 보조.

질문을 쓴 뒤 정답 의안을 정할 때, 작성 근거 의안 말고도 같은 내용을 다루는 의안이 코퍼스에 있는지
확인해야 한다. 여기서는 BM25(Kiwi 형태소)와 dense 검색의 상위 후보를 합쳐 보여 준다.
후보를 읽고 관련 여부를 정하는 일은 이 코드가 하지 않는다(이 저장소에서는 작성 에이전트가 했다).
후보를 검색기로만 모으므로, 두 검색기가 모두 놓친 관련 의안은 정답에서 빠질 수 있다(풀링 편향).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from assembly_rag.collect import load_snapshot
from assembly_rag.config import PipelineConfig, Settings
from assembly_rag.docs import clean_summary, render_corpus


class Pool:
    def __init__(self, s: Settings, cfg: PipelineConfig, corpus: Path):
        from rag_eval.retrieval.lexical import BM25Index, KiwiTokenizer

        from assembly_rag.cli import make_encoder
        from assembly_rag.incremental import build_full

        self.bills = {b["bill_id"]: b for b in load_snapshot(corpus)}
        docs = render_corpus(list(self.bills.values()))
        self.tok = KiwiTokenizer()
        ids = sorted(docs)
        self.bm25 = BM25Index().fit(
            ids, [self.tok(docs[d].title + "\n" + docs[d].body) for d in ids]
        )
        self.enc = make_encoder(s, cfg)
        self.dense = build_full(docs, self.enc, cfg)

    def candidates(self, q: str, k: int = 15) -> list[dict[str, Any]]:
        lex = self.bm25.top_k(self.tok(q), k)
        den = self.dense.search(self.enc.queries([q])[0], k)
        rank_l = {d: i + 1 for i, (d, _) in enumerate(lex)}
        rank_d = {d: i + 1 for i, (d, _) in enumerate(den)}
        out = []
        for d in dict.fromkeys([x for x, _ in den] + [x for x, _ in lex]):
            b = self.bills[d]
            out.append(
                {
                    "bill_id": d,
                    "bill_no": b["bill_no"],
                    "bill_name": b["bill_name"],
                    "dense_rank": rank_d.get(d),
                    "bm25_rank": rank_l.get(d),
                    "summary": clean_summary(b.get("summary")),
                }
            )
        return out


def candidate_pool(s: Settings, cfg: PipelineConfig, corpus: Path, q: str, k: int) -> None:
    pool = Pool(s, cfg, corpus)
    for c in pool.candidates(q, k):
        print(
            f"- {c['bill_no']} {c['bill_id']} dense={c['dense_rank']} bm25={c['bm25_rank']} "
            f"{c['bill_name']}\n    {c['summary'][:300]}"
        )
