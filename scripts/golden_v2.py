"""골든셋 v2 만들기: 후보 풀 → 판정 묶음 → 판정 합치기.

질문(``data/golden/v2/drafts.jsonl``)은 코퍼스를 보지 않고 먼저 써 두고, 정답은 나중에 후보를 읽고 정한다.

    uv run --extra golden python scripts/golden_v2.py pool work/       # BM25·dense 상위 10 → work/pool.jsonl
    python scripts/golden_v2.py batches work/ --n 6                    # 판정 묶음 work/batch_1.md …
    python scripts/golden_v2.py merge work/ a b                        # work/a_*.jsonl, b_*.jsonl → judgments.jsonl
    python scripts/golden_v2.py freeze                                 # judgments.jsonl → queries·qrels·MANIFEST

판정자에게는 후보를 의안번호 순으로 섞어 주고, 어느 검색기가 몇 위로 뽑았는지는 보여 주지 않는다.
두 판정이 다른 쌍은 ``final`` 을 비워 두고, 요약문 전문을 읽어 채운 뒤에 freeze 한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

V2 = Path("data/golden/v2")
CORPUS = Path("data/gate/v1/bills.jsonl")


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def cmd_pool(args: argparse.Namespace) -> None:
    from assembly_rag.config import PipelineConfig, Settings
    from assembly_rag.golden import Pool

    pool = Pool(Settings(), PipelineConfig.load("configs/pipeline.yaml"), Path("data/gate/v1"))
    rows = []
    for d in _read(V2 / "drafts.jsonl"):
        for c in pool.candidates(d["text"], args.k):
            rows.append(
                {
                    "qid": d["qid"],
                    "bill_no": c["bill_no"],
                    "docid": c["bill_id"],
                    "dense_rank": c["dense_rank"],
                    "bm25_rank": c["bm25_rank"],
                }
            )
    _write(args.work / "pool.jsonl", rows)
    print(f"후보 {len(rows)}쌍")


def cmd_batches(args: argparse.Namespace) -> None:
    from assembly_rag.docs import clean_summary

    bills = {b["bill_no"]: b for b in _read(CORPUS)}
    drafts = _read(V2 / "drafts.jsonl")
    cands: dict[str, list[str]] = {}
    for r in _read(args.work / "pool.jsonl"):
        cands.setdefault(r["qid"], []).append(r["bill_no"])
    for i in range(args.n):
        part = drafts[i :: args.n]
        nos = sorted({no for d in part for no in cands[d["qid"]]})
        out = ["# 질문과 판정할 의안번호", ""]
        out += [f"- {d['qid']} {d['text']}: {' '.join(sorted(cands[d['qid']]))}" for d in part]
        out += ["", "# 의안", ""]
        for no in nos:
            s = clean_summary(bills[no].get("summary")).replace("\n", " ")
            if len(s) > 380:
                s = s[:100] + " … " + s[-280:]
            out.append(f"- {no} {bills[no]['bill_name']}: {s or '(요약문 없음)'}")
        (args.work / f"batch_{i + 1}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
        print(f"batch_{i + 1}.md 질문 {len(part)}개, 의안 {len(nos)}건")


def cohen_kappa(pairs: list[tuple[int, int]]) -> float:
    n = len(pairs)
    cats = {x for p in pairs for x in p}
    po = sum(a == b for a, b in pairs) / n
    pe = sum(
        (sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats
    )
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_merge(args: argparse.Namespace) -> None:
    pool = {(r["qid"], r["bill_no"]): r for r in _read(args.work / "pool.jsonl")}
    labels = []
    for j in (args.a, args.b):
        got = {}
        for p in sorted(args.work.glob(f"{j}_*.jsonl")):
            for r in _read(p):
                got[(r["qid"], str(r["bill_no"]))] = int(r["grade"])
        missing, extra = set(pool) - set(got), set(got) - set(pool)
        if missing or extra or not set(got.values()) <= {0, 1, 2}:
            raise SystemExit(f"{j}: 빠진 쌍 {sorted(missing)[:10]}, 없는 쌍 {sorted(extra)[:10]}")
        labels.append(got)
    a, b = labels
    rows = []
    for key in sorted(pool):
        r = pool[key]
        x, y = a[key], b[key]
        rows.append(
            {**r, "judge_a": x, "judge_b": y, "final": x if x == y else None, "adjudicated": x != y}
        )
    _write(V2 / "judgments.jsonl", rows)
    pairs = [(r["judge_a"], r["judge_b"]) for r in rows]
    binary = [(int(x > 0), int(y > 0)) for x, y in pairs]
    print(
        json.dumps(
            {
                "pairs": len(pairs),
                "agree_grade": sum(x == y for x, y in pairs),
                "kappa_grade": round(cohen_kappa(pairs), 3),
                "agree_relevant": sum(x == y for x, y in binary),
                "kappa_relevant": round(cohen_kappa(binary), 3),
                "to_adjudicate": sum(x != y for x, y in pairs),
            },
            ensure_ascii=False,
        )
    )


def cmd_freeze(args: argparse.Namespace) -> None:
    from assembly_rag.gate import file_sha, golden_sha

    rows = _read(V2 / "judgments.jsonl")
    if any(r["final"] is None for r in rows):
        raise SystemExit("final 이 빈 쌍이 있습니다. 먼저 판정을 정하세요")
    rel: dict[str, list[dict]] = {}
    for r in rows:
        if r["final"] > 0:
            rel.setdefault(r["qid"], []).append(r)
    drafts = _read(V2 / "drafts.jsonl")
    _write(V2 / "queries.jsonl", [d for d in drafts if d["qid"] in rel])
    _write(
        V2 / "qrels.jsonl",
        [
            {"qid": q, "docid": r["docid"], "grade": r["final"], "bill_no": r["bill_no"]}
            for q in sorted(rel)
            for r in sorted(rel[q], key=lambda r: (-r["final"], r["bill_no"]))
        ],
    )
    pairs = [(r["judge_a"], r["judge_b"]) for r in rows]
    manifest = {
        "version": "v2",
        "created": args.date,
        "frozen": True,
        "n_drafts": len(drafts),
        "n_queries": len(rel),
        "n_qrels": sum(len(v) for v in rel.values()),
        "n_judged_pairs": len(rows),
        "judge_agreement": {
            "same_grade": sum(x == y for x, y in pairs),
            "kappa_grade": round(cohen_kappa(pairs), 3),
            "kappa_relevant": round(cohen_kappa([(int(x > 0), int(y > 0)) for x, y in pairs]), 3),
        },
        "corpus": str(CORPUS),
        "corpus_sha256": file_sha(CORPUS),
        "sha256": golden_sha(V2),
        "sha256_of": "queries.jsonl + qrels.jsonl (assembly_rag.gate.golden_sha)",
        "drafts_sha256": hashlib.sha256((V2 / "drafts.jsonl").read_bytes()).hexdigest(),
    }
    (V2 / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("work", type=Path)
    p.add_argument("--k", type=int, default=10)
    p.set_defaults(func=cmd_pool)
    p = sub.add_parser("batches")
    p.add_argument("work", type=Path)
    p.add_argument("--n", type=int, default=6)
    p.set_defaults(func=cmd_batches)
    p = sub.add_parser("merge")
    p.add_argument("work", type=Path)
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_merge)
    p = sub.add_parser("freeze")
    p.add_argument("--date", default="2026-12-29")
    p.set_defaults(func=cmd_freeze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
