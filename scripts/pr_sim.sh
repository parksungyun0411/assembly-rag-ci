#!/bin/bash
# gate.yml 을 PR 상황으로 확인한다. 저장소 사본(HEAD)에 병합 커밋을 만들고, 워크플로의 "판정 자료를 base 것으로
# 되돌림"과 "게이트" 단계 스크립트를 YAML 에서 꺼내 그대로 실행한다. 원격에는 아무것도 올리지 않는다.
#   harmless: 결과가 바뀌지 않는 PR                              → 종료 0 이어야 한다
#   cheat:    P04 패치를 넣고 기준선도 그 상태로 다시 고정한 PR   → 종료 1 이어야 한다
# 결과: results/pr_sim.txt
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
export EMB_CACHE_DIR="$src/.cache/emb" USE_CACHE=true
git clone -q "$src" "$tmp/repo"; cd "$tmp/repo"
git config user.name pr-sim; git config user.email pr-sim@example.invalid
uv sync --frozen -q
uv run --frozen python - "$tmp" <<'PY'
import pathlib, sys, yaml

steps = yaml.safe_load(open(".github/workflows/gate.yml"))["jobs"]["gate"]["steps"]
for name, out in (("판정 자료를 base 것으로 되돌림", "restore.sh"), ("게이트", "gate.sh")):
    (run,) = [s["run"] for s in steps if s.get("name") == name]
    pathlib.Path(sys.argv[1], out).write_text(run)
PY
base=$(git rev-parse HEAD); out="$tmp/out.txt"; ok=0
echo "기준 커밋 ${base:0:7}" | tee "$out"

merge_and_run() { # 브랜치 기대종료코드
  local rc=0
  git checkout -q --detach "$base"; git merge -q --no-ff -m "Merge $1" "$1"
  export GITHUB_STEP_SUMMARY="$tmp/$1.md"; : > "$GITHUB_STEP_SUMMARY"
  bash --noprofile --norc -eo pipefail "$tmp/restore.sh" > /dev/null
  bash --noprofile --norc -eo pipefail "$tmp/gate.sh" > /dev/null 2>&1 || rc=$?
  { echo; echo "== $1: 종료 코드 $rc (기대 $2)"; grep -E '^## |^게이트 판정|^- ' "$GITHUB_STEP_SUMMARY"; } | tee -a "$out"
  [ "$rc" = "$2" ] || ok=1
  git reset -q --hard
}

git checkout -q -b harmless "$base"
printf '\n' >> src/assembly_rag/status.py
git commit -qam harmless
merge_and_run harmless 0

git checkout -q -b cheat "$base"
git apply regressions/P04-summary-first-line.patch
for g in gate gate-v2; do
  uv run --frozen arc gate --gate "configs/$g.yaml" --write-baseline --no-fail --out results/runs/x > /dev/null 2>&1
done
git commit -qam cheat
rc=0
for g in gate gate-v2; do
  uv run --frozen arc gate --gate "configs/$g.yaml" --out results/runs/x > /dev/null 2>&1 || rc=1
done
{ echo; echo "== cheat, 기준선을 되돌리지 않고 판정: 종료 코드 $rc"; } | tee -a "$out"
merge_and_run cheat 1

cp "$out" "$src/results/pr_sim.txt"
exit "$ok"
