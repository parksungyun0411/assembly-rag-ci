"""게이트 신뢰도 실험: 심어 둔 회귀(검출률), 같은 커밋 반복 실행(재실행 실패율), 캐시 유무별 소요 시간.

모든 실험은 ``arc gate`` 를 별도 프로세스로 부른다. 심어 둔 회귀는 ``regressions/*.patch`` 를
HEAD의 임시 git worktree에 적용한 뒤 그 안에서 게이트를 돌린다. 패치는 실제 PR과 같은 코드·설정
diff이고, 같은 패치를 GitHub에서 PR로 열면 같은 게이트가 돈다.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from rag_eval.stats import wilson_interval

ROOT = Path.cwd()
# 실행별 gate.json 은 커밋하지 않는 results/runs/ 아래에 두고, 집계(rows·summary)만 results/<실험>/ 에 쓴다
RUNS = ROOT / "results" / "runs"


def _git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _gate(
    cwd: Path, out: Path, env: dict[str, str], extra: list[str] | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["uv", "run", "--frozen", "arc", "gate", "--out", str(out), "--no-fail", *(extra or [])],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0 or not (out / "gate.json").exists():
        return {"error": (proc.stderr or proc.stdout)[-2000:], "wall_seconds": wall}
    res = json.loads((out / "gate.json").read_text())
    res["wall_seconds"] = round(wall, 2)
    return res


def patch_header(path: Path) -> dict[str, str]:
    """패치 맨 위의 '키: 값' 줄(첫 diff 앞)을 읽는다."""
    head: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("diff --git"):
            break
        if ":" in line:
            k, v = line.split(":", 1)
            head[k.strip()] = v.strip()
    return head


def run_planted(
    regressions: Path, out_dir: Path, only: str = "", gate: str = "configs/gate.yaml"
) -> list[dict[str, Any]]:
    head = _git("rev-parse", "HEAD")
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("작업 트리에 커밋하지 않은 변경이 있습니다. 패치는 HEAD에 적용됩니다")
    patches = sorted(regressions.glob("*.patch"))
    if only:
        prefixes = tuple(x.strip() for x in only.split(","))
        patches = [p for p in patches if p.name.startswith(prefixes)]
    cache = Path(os.environ.get("EMB_CACHE_DIR") or ROOT / ".cache/emb").resolve()
    out_dir = out_dir.resolve()
    rows = []
    for p in patches:
        name = p.stem
        tmp = Path(tempfile.mkdtemp(prefix="arc-planted-"))
        shutil.rmtree(tmp)
        _git("worktree", "add", "--detach", str(tmp), head)
        try:
            _git("apply", str(p.resolve()), cwd=tmp)
            env = {"EMB_CACHE_DIR": str(cache)}
            res = _gate(tmp, RUNS / out_dir.name / name, env, ["--gate", gate])
        finally:
            _git("worktree", "remove", "--force", str(tmp))
        info = patch_header(p)
        row = {
            "name": name,
            "title": info.get("제목", ""),
            "kind": info.get("분류", ""),
            "head": head,
            "detected": (not res.get("pass", True)) if "error" not in res else None,
            "reasons": res.get("reasons"),
            "metrics": {k: v["delta"] for k, v in (res.get("metrics") or {}).items()},
            "changed_rankings": res.get("queries_with_changed_ranking"),
            "consistency_ok": (res.get("consistency") or {}).get("ok"),
            "wall_seconds": res.get("wall_seconds"),
            "error": res.get("error"),
        }
        rows.append(row)
        print(
            f"[planted] {name}: {'검출' if row['detected'] else '통과' if row['detected'] is False else '오류'}"
        )
    _write_rows(out_dir, rows, "detected")
    return rows


def run_reruns(
    n: int, out_dir: Path, cold_cache: bool = True, gate: str = "configs/gate.yaml"
) -> list[dict[str, Any]]:
    head = _git("rev-parse", "HEAD")
    out_dir = out_dir.resolve()
    rows = []
    for i in range(1, n + 1):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"EMB_CACHE_DIR": tmp} if cold_cache else {}
            res = _gate(ROOT, RUNS / out_dir.name / f"run_{i:02d}", env, ["--gate", gate])
        row = {
            "run": i,
            "head": head,
            "cold_cache": cold_cache,
            "failed": (not res.get("pass", True)) if "error" not in res else None,
            "reasons": res.get("reasons"),
            "changed_rankings": res.get("queries_with_changed_ranking"),
            "metrics": {k: v["candidate"] for k, v in (res.get("metrics") or {}).items()},
            "wall_seconds": res.get("wall_seconds"),
            "timings": res.get("timings"),
            "error": res.get("error"),
        }
        rows.append(row)
        print(f"[reruns] {i}/{n}: {'실패' if row['failed'] else '통과'} ({row['wall_seconds']}s)")
    _write_rows(out_dir, rows, "failed")
    return rows


def run_leadtime(out_dir: Path, repeats: int = 3) -> list[dict[str, Any]]:
    """캐시 조건별 게이트 실행 시간(로컬).

    - cold: 빈 HF 캐시(모델 내려받기 포함) + 빈 임베딩 캐시. 내려받기가 커서 1회만 잰다
    - model_cached: 모델은 있고 임베딩 캐시는 빈 상태
    - warm: 모델·임베딩 캐시 모두 있음
    """
    out_dir = out_dir.resolve()
    rows = []
    shared = Path(tempfile.mkdtemp(prefix="arc-emb-warm-"))
    _gate(ROOT, RUNS / "leadtime" / "prime", {"EMB_CACHE_DIR": str(shared)})  # 따뜻한 캐시 채우기
    plans: list[tuple[str, int]] = [("cold", 1), ("model_cached", repeats), ("warm", repeats)]
    for cond, reps in plans:
        for r in range(1, reps + 1):
            with tempfile.TemporaryDirectory() as hf, tempfile.TemporaryDirectory() as emb:
                env = {"EMB_CACHE_DIR": emb}
                if cond == "cold":
                    env["HF_HOME"] = hf
                if cond == "warm":
                    env["EMB_CACHE_DIR"] = str(shared)
                res = _gate(ROOT, RUNS / "leadtime" / f"{cond}_{r}", env)
            rows.append(
                {
                    "condition": cond,
                    "repeat": r,
                    "wall_seconds": res.get("wall_seconds"),
                    "timings": res.get("timings"),
                    "embedding": res.get("embedding"),
                    "pass": res.get("pass"),
                    "error": res.get("error"),
                }
            )
            print(f"[leadtime] {cond} {r}: {res.get('wall_seconds')}s")
    shutil.rmtree(shared, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _write_rows(out_dir: Path, rows: list[dict[str, Any]], flag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    valid = [r for r in rows if r.get(flag) is not None]
    k = sum(1 for r in valid if r[flag])
    lo, hi = wilson_interval(k, len(valid)) if valid else (None, None)
    summary = {
        "n": len(valid),
        flag: k,
        "rate": k / len(valid) if valid else None,
        "wilson95": [lo, hi],
        "errors": len(rows) - len(valid),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"[summary] {flag} {k}/{len(valid)}, Wilson 95% {lo}–{hi}")


def summarize_gate_dir(directory: Path, flag: str) -> dict[str, Any]:
    """CI 행렬 작업이 올린 gate.json 들을 모아 검출(detected) 또는 실패(failed) 비율을 낸다.

    두 경우 모두 '게이트가 실패를 냈는가'를 센다. 이름만 실험에 맞춰 다르게 붙인다.
    """
    rows = []
    for p in sorted(directory.rglob("gate.json")):
        res = json.loads(p.read_text())
        cpu = p.parent / "cpu.txt"
        rows.append(
            {
                "name": p.parent.name,
                flag: not res.get("pass", True),
                "reasons": res.get("reasons"),
                "metrics": {k: v.get("candidate") for k, v in (res.get("metrics") or {}).items()},
                "timings": res.get("timings"),
                "cpu": cpu.read_text().strip() if cpu.exists() else None,
            }
        )
    k = sum(1 for r in rows if r[flag])
    lo, hi = wilson_interval(k, len(rows)) if rows else (None, None)
    return {"n": len(rows), flag: k, "wilson95": [lo, hi], "rows": rows}
