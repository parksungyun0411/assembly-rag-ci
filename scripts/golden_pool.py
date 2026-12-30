"""골든셋 초안(TSV: 작성 근거 의안번호 <TAB> 질문)마다 검색 후보 풀을 마크다운으로 뽑는다.

사용: uv run --extra golden python scripts/golden_pool.py drafts.tsv pool.md [--k 10]
이 스크립트는 후보만 뽑고 판정은 하지 않는다. v1은 Claude 에이전트가 이 후보를 읽고 정답을 정했고,
사람은 아직 검토하지 않았다(data/golden/README.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from assembly_rag.config import PipelineConfig, Settings
from assembly_rag.golden import Pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts")
    ap.add_argument("out")
    ap.add_argument("--corpus", default="data/gate/v1")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    pool = Pool(Settings(), PipelineConfig.load(args.config), Path(args.corpus))
    by_no = {b["bill_no"]: b for b in pool.bills.values()}
    lines = []
    for i, line in enumerate(Path(args.drafts).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        src, q = line.split("\t", 1)
        lines.append(f"## {i}. {q}\n\n근거: {src} {by_no[src]['bill_name']}\n")
        for c in pool.candidates(q, args.k):
            mark = "*" if c["bill_no"] == src else " "
            lines.append(
                f"- {mark} {c['bill_no']} d={c['dense_rank']} b={c['bm25_rank']} {c['bill_name']}\n"
                f"  {c['summary'][:260]}"
            )
        lines.append("")
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
