"""GitHub Actions 게이트 실행의 산출물을 results/actions/ 의 표 원자료로 줄인다(산출물은 보관 기간이 지나면 지워진다).

    gh run view <실행 번호> --json databaseId,workflowName,headSha,createdAt,updatedAt,jobs > <폴더>/<실행 번호>.json
    gh run download <실행 번호> -D <폴더>/<실행 번호>
    uv run python scripts/actions_rows.py <폴더>

- rows.jsonl: 게이트 판정 1회 = 1줄(판정, 지표, 순위가 바뀐 질의 수, 단계별 시간, CPU)
- jobs.jsonl: 작업 1개 = 1줄(결과, 소요 초)
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from rag_eval.types import write_jsonl


def _seconds(start: str, end: str) -> int:
    return int((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())


src, out = Path(sys.argv[1]), Path("results/actions")
rows, jobs = [], []
for meta in sorted(src.glob("*.json")):
    run = json.loads(meta.read_text())
    key = {
        "workflow": run["workflowName"],
        "run_id": run["databaseId"],
        "head": run["headSha"],
        "at": run["createdAt"],
    }
    for j in run["jobs"]:
        sec = _seconds(j["startedAt"], j["completedAt"])
        jobs.append({**key, "job": j["name"], "conclusion": j["conclusion"], "seconds": sec})
    for f in sorted((src / meta.stem).glob("**/gate.json")):
        g = json.loads(f.read_text())
        cpu = f.with_name("cpu.txt")
        # 경로는 .../<gate|gate-v2>[/<반복·패치 이름>]/gate.json
        name = "" if f.parent.name.startswith("gate") else f.parent.name.removesuffix(".patch")
        golden = f.parent.name if not name else f.parent.parent.name
        rows.append(
            {
                **key,
                "gate": golden,
                "name": name,
                "pass": g["pass"],
                "reasons": g["reasons"],
                "metrics": {k: v["candidate"] for k, v in g["metrics"].items()},
                "changed_rankings": g["queries_with_changed_ranking"],
                "consistency_ok": g["consistency"]["ok"],
                "embedded_chunks": g["embedding"]["cache_misses_total"],
                "timings": g["timings"],
                "cpu": cpu.read_text().split(":", 1)[1].strip() if cpu.exists() else None,
            }
        )
write_jsonl(out / "rows.jsonl", rows)
write_jsonl(out / "jobs.jsonl", jobs)
print(f"{out}: 판정 {len(rows)}줄, 작업 {len(jobs)}줄")
