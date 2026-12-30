"""``arc`` 명령행. Makefile 타깃과 워크플로가 이 하위 명령을 부른다."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

from assembly_rag.config import PipelineConfig, Settings

CONFIG = Path("configs/pipeline.yaml")
GATE = Path("configs/gate.yaml")
RESULTS = Path("results")
REPORTS = Path("reports")


def make_encoder(
    s: Settings, cfg: PipelineConfig, use_cache: bool = True, cache_dir: Path | None = None
):
    from assembly_rag.embed import Encoder, SentenceTransformerEmbedder, open_cache

    cache = open_cache(cache_dir or s.emb_cache_dir) if use_cache else None
    return Encoder(SentenceTransformerEmbedder(cfg.embedding), cfg.embedding, cache)


def _day(v: str) -> date | None:
    return date.fromisoformat(v) if v else None


def _latest_snapshot(s: Settings) -> Path:
    snaps = sorted(p for p in s.snapshot_dir.glob("*") if (p / "bills.jsonl").exists())
    if not snaps:
        sys.exit(f"스냅샷이 없습니다: {s.snapshot_dir} (make collect 먼저)")
    return snaps[-1]


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _queries(path: Path) -> list[str]:
    from rag_eval.types import read_jsonl

    return [r["text"] for r in read_jsonl(path)]


# ------------------------------------------------------------------ 수집


def cmd_collect_sample(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.api import AssemblyClient
    from assembly_rag.collect import collect_sample, sample_bill_nos

    client = AssemblyClient(s)
    nos = sample_bill_nos(args.start, args.stop, args.step)
    print(f"[collect] 표본 의안번호 {len(nos)}개, 키 {'없음(샘플 모드)' if s.keyless else '있음'}")
    collect_sample(
        client,
        nos,
        s.raw_dir,
        s.snapshot_dir,
        day=_day(args.date),
        refetch_summaries=args.refetch_summaries,
    )


def cmd_collect_filtered(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.api import AssemblyClient
    from assembly_rag.collect import collect_filtered

    filters = dict(kv.split("=", 1) for kv in args.filter)
    collect_filtered(AssemblyClient(s), filters, s.raw_dir, s.snapshot_dir, day=_day(args.date))


def cmd_collect(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.api import AssemblyClient
    from assembly_rag.collect import collect_all

    collect_all(
        AssemblyClient(s),
        s.raw_dir,
        s.snapshot_dir,
        day=_day(args.date),
        since=args.since or None,
        refetch_summaries=args.refetch_summaries,
    )


def cmd_freeze_gate_corpus(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.gate import file_sha

    src = Path(args.snapshot) / "bills.jsonl"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out / "bills.jsonl")
    meta = json.loads((Path(args.snapshot) / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"[freeze] {out / 'bills.jsonl'} sha256={file_sha(out / 'bills.jsonl')}")


# ------------------------------------------------------------------ 색인


def _update(
    s: Settings, cfg: PipelineConfig, snap: Path, index_dir: Path
) -> tuple[dict, object, dict]:
    """증분 갱신 한 번. 갱신 전 차이(하루 사이 쌓인 낡은 문서)와 갱신 통계를 돌려준다."""
    from assembly_rag.collect import load_snapshot
    from assembly_rag.diff import content_diff
    from assembly_rag.docs import render_corpus
    from assembly_rag.incremental import apply_update
    from assembly_rag.index import VectorIndex

    meta = snap / "meta.json"
    runs = json.loads(meta.read_text()).get("runs", []) if meta.exists() else []
    since = [r["since"] for r in runs if r.get("since")]
    if since:
        sys.exit(
            f"{snap} 은 {since[0]} 이후 발의분만 받은 스냅샷입니다(--since). 색인의 나머지 의안이 모두 "
            "삭제로 처리되므로 갱신하지 않습니다. --since 없이 다시 받으세요"
        )
    idx = VectorIndex.load(index_dir) if VectorIndex.exists(index_dir) else VectorIndex()
    fresh = len(idx) == 0
    prev_as_of = idx.state.get("as_of")
    corpus = render_corpus(load_snapshot(snap))
    before = content_diff(idx, corpus)
    st = apply_update(idx, corpus, make_encoder(s, cfg), cfg, day=date.fromisoformat(snap.name))
    idx.save(index_dir)
    after = content_diff(idx, corpus)
    row = {
        "snapshot": snap.name,
        "previous_as_of": prev_as_of,
        "fresh_index": fresh,
        **st,
        "n_docs": len(idx),
        "n_chunks": idx.n_chunks,
        "before": {k: v for k, v in before.items() if k != "examples"},
        "after": {k: v for k, v in after.items() if k != "examples"},
    }
    return row, idx, corpus


def cmd_update(s: Settings, args: argparse.Namespace) -> None:
    """운영 증분 갱신: 최신 스냅샷을 증분 색인에 반영하고, 갱신 전후 차이를 남긴다."""
    cfg = PipelineConfig.load(args.config)
    snap = Path(args.snapshot) if args.snapshot else _latest_snapshot(s)
    row, _, _ = _update(s, cfg, snap, Path(args.index))
    _append_jsonl(Path(args.log), row)
    print(json.dumps(row, ensure_ascii=False))


def cmd_weekly(s: Settings, args: argparse.Namespace) -> None:
    """주간 점검: 같은 스냅샷으로 증분 갱신한 색인과, 캐시 없이 처음부터 만든 전체 재구축을 비교한다.

    갱신 전 차이(before)에는 지난 일일 갱신 뒤 바뀐 것과, 일일 갱신이 다시 받지 않는 요약문의 변경이
    함께 들어간다. 갱신 뒤 재구축과의 차이는 증분 경로 자체의 오류다(0이어야 한다).
    """
    from assembly_rag.diff import content_diff, retrieval_diff, vector_diff
    from assembly_rag.incremental import build_full

    cfg = PipelineConfig.load(args.config)
    snap = Path(args.snapshot) if args.snapshot else _latest_snapshot(s)
    upd, inc, corpus = _update(s, cfg, snap, Path(args.index))
    enc = make_encoder(s, cfg, use_cache=False)
    full = build_full(corpus, enc, cfg, date.fromisoformat(snap.name))
    qv = enc.queries(_queries(Path(args.queries)))
    summary_changes = s.raw_dir / "summary_changes.jsonl"
    row = {
        "snapshot": snap.name,
        "update": upd,
        "rebuild_content": {k: v for k, v in content_diff(inc, corpus).items() if k != "examples"},
        "vectors": vector_diff(inc, full),
        "retrieval": retrieval_diff(inc, full, qv, cfg.retrieval.depth),
        "retrieval_pending": retrieval_diff(inc, full, qv, cfg.retrieval.depth, pending_only=True),
        "rebuild_embed_seconds": round(enc.embed_seconds, 1),
        "summary_changes_total": sum(1 for _ in open(summary_changes))
        if summary_changes.exists()
        else 0,
    }
    _append_jsonl(Path(args.log), row)
    print(json.dumps(row, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------ 실험


def cmd_replay(s: Settings, args: argparse.Namespace) -> None:
    from rag_eval.types import write_jsonl

    from assembly_rag.collect import load_snapshot
    from assembly_rag.replay import numeric_check, replay

    cfg = PipelineConfig.load(args.config)
    bills = load_snapshot(Path(args.snapshot))
    queries = _queries(Path(args.queries))
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    out = Path(args.out)
    enc = make_encoder(s, cfg)
    rows = replay(bills, start, end, cfg, enc, queries)
    write_jsonl(out / "rows.jsonl", rows)
    meta = {
        "snapshot": str(args.snapshot),
        "start": args.start,
        "end": args.end,
        "n_bills": len(bills),
        "n_queries": len(queries),
        "fingerprint": cfg.fingerprint(),
    }
    if not args.skip_numeric:
        with tempfile.TemporaryDirectory() as tmp:
            # 증분 쪽은 빈 캐시에서 날마다 그날 바뀐 청크만 임베딩한다(운영과 같은 묶음 크기)
            daily = make_encoder(s, cfg, cache_dir=Path(tmp))
            meta["numeric_check"] = numeric_check(
                bills, start, end, cfg, daily, make_encoder(s, cfg, use_cache=False), queries
            )
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"[replay] {out} 행 {len(rows)}개")


def cmd_snapshot_pair(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.collect import load_snapshot
    from assembly_rag.replay import reconstruct_diff, snapshot_pair

    cfg = PipelineConfig.load(args.config)
    old, new = Path(args.old), Path(args.new)
    a, b = load_snapshot(old), load_snapshot(new)
    queries = [t for q in args.queries for t in _queries(Path(q))]
    out = {
        "old": old.name,
        "new": new.name,
        "reconstruct": reconstruct_diff(a, b, date.fromisoformat(old.name)),
        "pair": snapshot_pair(
            a, b, date.fromisoformat(new.name), cfg, make_encoder(s, cfg), queries
        ),
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out["reconstruct"].items() if k != "mismatches"}))
    print(json.dumps(out["pair"]["events"]))


def cmd_gate(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.gate import render_summary, run_gate

    out = run_gate(
        args.config,
        args.gate,
        lambda cfg: make_encoder(s, cfg, use_cache=not args.no_cache),
        out_dir=args.out or None,
        write_baseline=args.write_baseline,
        skip_consistency=args.skip_consistency,
    )
    text = render_summary(out)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text)
    if not out["pass"] and not args.no_fail:
        sys.exit(1)


def cmd_planted(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.experiments import run_planted

    run_planted(Path(args.regressions), Path(args.out), only=args.only, gate=args.gate)


def cmd_reruns(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.experiments import run_reruns

    run_reruns(args.n, Path(args.out), cold_cache=not args.warm, gate=args.gate)


def cmd_leadtime(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.experiments import run_leadtime

    run_leadtime(RESULTS / "leadtime", repeats=args.repeats)


def cmd_summarize_runs(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.experiments import summarize_gate_dir

    out = summarize_gate_dir(Path(args.dir), args.flag)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    lo, hi = out["wilson95"]
    print(f"{args.flag}: {out[args.flag]}/{out['n']}, Wilson 95% [{lo}, {hi}]")
    for r in out["rows"]:
        print(f"- {r['name']}: {r[args.flag]} {r.get('cpu') or ''}")


def cmd_report(s: Settings, args: argparse.Namespace) -> None:
    from assembly_rag.report import render_all

    for p in render_all(RESULTS, REPORTS):
        print(f"[report] {p}")


def cmd_golden_pool(s: Settings, args: argparse.Namespace) -> None:
    """골든셋 작성 보조: 질의 하나에 대해 BM25·dense 상위 후보를 보여 준다."""
    from assembly_rag.golden import candidate_pool

    candidate_pool(s, PipelineConfig.load(args.config), Path(args.corpus), args.q, args.k)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="arc", description="국회 의안 RAG 색인·게이트 측정")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect-sample", help="의안번호 표본 수집(키 없이도 동작)")
    c.add_argument("--start", type=int, default=2220156)
    c.add_argument("--stop", type=int, default=2222156)
    c.add_argument("--step", type=int, default=5)
    c.add_argument("--date", default="")
    c.add_argument("--refetch-summaries", action="store_true")
    c.set_defaults(func=cmd_collect_sample)

    c = sub.add_parser("collect-filtered", help="조건으로 좁힌 발의법률안을 스냅샷에 추가")
    c.add_argument("--filter", action="append", required=True, help="예: PROC_RESULT=철회")
    c.add_argument("--date", default="")
    c.set_defaults(func=cmd_collect_filtered)

    c = sub.add_parser("collect", help="22대 발의법률안 전체 수집(인증키 필요)")
    c.add_argument("--date", default="")
    c.add_argument(
        "--since",
        default="",
        help="이 날짜(YYYY-MM-DD) 이후 발의분만. update·weekly 에는 쓸 수 없다",
    )
    c.add_argument("--refetch-summaries", action="store_true")
    c.set_defaults(func=cmd_collect)

    c = sub.add_parser("freeze-gate-corpus", help="스냅샷을 게이트용 고정 코퍼스로 복사")
    c.add_argument("--snapshot", required=True)
    c.add_argument("--out", default="data/gate/v1")
    c.set_defaults(func=cmd_freeze_gate_corpus)

    c = sub.add_parser("update", help="증분 갱신(운영 경로)")
    c.add_argument("--config", default=str(CONFIG))
    c.add_argument("--snapshot", default="")
    c.add_argument("--index", default="data/index/live")
    c.add_argument("--log", default="reports/live/updates.jsonl")
    c.set_defaults(func=cmd_update)

    c = sub.add_parser("weekly", help="증분 갱신 + 전체 재구축(캐시 없음) 비교")
    c.add_argument("--config", default=str(CONFIG))
    c.add_argument("--snapshot", default="")
    c.add_argument("--index", default="data/index/live")
    c.add_argument("--queries", default="data/golden/v1/queries.jsonl")
    c.add_argument("--log", default="reports/live/weekly.jsonl")
    c.set_defaults(func=cmd_weekly)

    c = sub.add_parser("replay", help="되짚은 날짜별 스냅샷으로 증분 전략 비교")
    c.add_argument("--config", default=str(CONFIG))
    c.add_argument("--snapshot", default="data/gate/v1")
    c.add_argument("--queries", default="data/golden/v1/queries.jsonl")
    c.add_argument("--start", default="2026-08-01")
    c.add_argument("--end", default="2026-10-27")
    c.add_argument("--out", default="results/replay")
    c.add_argument("--skip-numeric", action="store_true")
    c.set_defaults(func=cmd_replay)

    c = sub.add_parser("snapshot-pair", help="실제 스냅샷 두 개로 되짚기와 증분 경로 확인")
    c.add_argument("--config", default=str(CONFIG))
    c.add_argument("--old", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--queries", action="append", required=True)
    c.add_argument("--out", default="results/live_sample/pair.json")
    c.set_defaults(func=cmd_snapshot_pair)

    c = sub.add_parser("gate", help="PR 게이트(검색 품질 + 증분 정합성)")
    c.add_argument("--config", default=str(CONFIG))
    c.add_argument("--gate", default=str(GATE))
    c.add_argument("--out", default="")
    c.add_argument("--summary", default="", help="판정 요약 마크다운을 쓸 파일")
    c.add_argument("--no-cache", action="store_true", help="임베딩 캐시를 쓰지 않음")
    c.add_argument(
        "--write-baseline", action="store_true", help="이 실행 결과로 기준선을 다시 고정"
    )
    c.add_argument("--skip-consistency", action="store_true")
    c.add_argument("--no-fail", action="store_true", help="실패여도 종료 코드 0")
    c.set_defaults(func=cmd_gate)

    c = sub.add_parser("planted", help="심어 둔 회귀 패치마다 게이트 실행")
    c.add_argument("--regressions", default="regressions")
    c.add_argument("--only", default="", help="쉼표로 구분한 패치 이름 접두어")
    c.add_argument("--gate", default=str(GATE))
    c.add_argument("--out", default="results/planted")
    c.set_defaults(func=cmd_planted)

    c = sub.add_parser("reruns", help="같은 커밋 게이트 반복 실행(재실행 실패율)")
    c.add_argument("--n", type=int, default=20)
    c.add_argument("--warm", action="store_true", help="임베딩 캐시를 유지(기본은 매번 빈 캐시)")
    c.add_argument("--gate", default=str(GATE))
    c.add_argument("--out", default="results/reruns")
    c.set_defaults(func=cmd_reruns)

    c = sub.add_parser("leadtime", help="캐시 유무별 게이트 소요 시간")
    c.add_argument("--repeats", type=int, default=3)
    c.set_defaults(func=cmd_leadtime)

    c = sub.add_parser("summarize-runs", help="CI 행렬 산출물(gate.json) 집계")
    c.add_argument("--dir", required=True)
    c.add_argument("--flag", choices=["failed", "detected"], required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_summarize_runs)

    c = sub.add_parser("report", help="results/ → reports/*.md")
    c.set_defaults(func=cmd_report)

    c = sub.add_parser("golden-pool", help="골든셋 작성 보조: 후보 문서 보기")
    c.add_argument("--config", default=str(CONFIG))
    c.add_argument("--corpus", default="data/gate/v1")
    c.add_argument("--q", required=True)
    c.add_argument("--k", type=int, default=15)
    c.set_defaults(func=cmd_golden_pool)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(Settings(), args)


if __name__ == "__main__":
    main()
