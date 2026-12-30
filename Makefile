# 순서
#   개발(키 없음): collect-sample → (게이트 코퍼스 고정은 이미 커밋됨) → gate → replay → planted → reruns → leadtime → report
#   운영(키 필요): collect → update (매일), collect-refetch → weekly (매주) — .github/workflows 가 같은 명령을 부른다
RUN = uv run $(if $(wildcard .env),--env-file .env,)
REPEATS ?= 3
RERUNS ?= 20
OLD ?= 2026-10-28
NEW ?= 2026-12-30
LAST ?= 2224481
WITHDRAWN = 2222012 2221955 2221217 2221150 2221008

.PHONY: setup test lint actionlint collect-sample recollect-sample collect collect-refetch update weekly \
	gate baseline replay planted reruns pr-sim leadtime live-sample report

setup:
	uv sync --extra golden

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

actionlint:  ## 워크플로 검사 (actionlint-py·shellcheck-py 로 바이너리를 받아 실행)
	uvx --from actionlint-py actionlint -shellcheck "$$(uvx --from shellcheck-py which shellcheck | tail -1)"

collect-sample:  ## 개발용 표본: 의안번호 두 구간을 일정 간격으로 조회 + 최근 철회 5건(키 없이 동작, 약 1,550회 호출)
	$(RUN) arc collect-sample --start 2200001 --stop 2220151 --step 50
	$(RUN) arc collect-sample --start 2220156 --stop 2222156 --step 5
	$(RUN) arc collect-filtered --filter PROC_RESULT=철회

collect:  ## 22대 발의법률안 전체 목록 + 새 의안 요약문 (인증키 필요)
	$(RUN) arc collect

collect-refetch:  ## 요약문까지 전부 다시 받기 (주간)
	$(RUN) arc collect --refetch-summaries

update:  ## 증분 갱신 → data/index/live, reports/live/updates.jsonl
	$(RUN) arc update

weekly:  ## 증분 갱신 + 캐시 없는 전체 재구축 비교 → reports/live/weekly.jsonl
	$(RUN) arc weekly

gate:  ## PR 게이트 (고정 코퍼스 × 골든셋 v1·v2, 기준선 비교 + 증분 정합성)
	$(RUN) arc gate --out results/runs/gate
	$(RUN) arc gate --gate configs/gate-v2.yaml --out results/runs/gate-v2

baseline:  ## 기준선 다시 고정 (의도한 개선을 반영할 때만, 커밋 메시지에 이유를 적는다)
	$(RUN) arc gate --write-baseline --out results/runs/baseline
	$(RUN) arc gate --gate configs/gate-v2.yaml --write-baseline --out results/runs/baseline-v2

replay:  ## 되짚은 날짜별 스냅샷으로 증분 전략 5종 비교 → results/replay
	$(RUN) arc replay

planted:  ## regressions/*.patch 를 HEAD 임시 worktree에 적용해 게이트 실행 → results/planted, planted-v2
	$(RUN) arc planted
	$(RUN) arc planted --gate configs/gate-v2.yaml --out results/planted-v2

reruns:  ## 같은 커밋 게이트 $(RERUNS)회(매번 빈 임베딩 캐시) → results/reruns, reruns-v2
	$(RUN) arc reruns --n $(RERUNS)
	$(RUN) arc reruns --n $(RERUNS) --gate configs/gate-v2.yaml --out results/reruns-v2

pr-sim:  ## gate.yml 의 단계를 병합 커밋에서 그대로 실행(기준선까지 낮춘 PR 을 막는지) → results/pr_sim.txt
	scripts/pr_sim.sh

leadtime:  ## 캐시 조건별 게이트 소요 시간 → results/leadtime
	$(RUN) arc leadtime --repeats $(REPEATS)

recollect-sample:  ## 게이트 코퍼스와 같은 의안번호를 오늘 다시 조회 + 그 뒤 발의분 LAST 까지 (키 없이, 약 2,400회 호출)
	$(RUN) arc collect-sample --refetch-summaries --start 2200001 --stop 2220151 --step 50
	$(RUN) arc collect-sample --refetch-summaries --start 2220156 --stop 2222156 --step 5
	set -e; for n in $(WITHDRAWN); do $(RUN) arc collect-sample --refetch-summaries --start $$n --stop $$n --step 1; done
	$(RUN) arc collect-sample --refetch-summaries --start 2222161 --stop $(LAST) --step 5

live-sample:  ## 키 없이 받은 두 날짜 스냅샷(OLD·NEW)으로 운영 명령과 되짚기 확인 → results/live_sample
	rm -rf data/index/live_sample results/live_sample
	$(RUN) arc update --snapshot data/snapshots/$(OLD) --index data/index/live_sample --log results/live_sample/updates.jsonl
	$(RUN) arc weekly --snapshot data/snapshots/$(NEW) --index data/index/live_sample --log results/live_sample/weekly.jsonl
	$(RUN) arc snapshot-pair --old data/snapshots/$(OLD) --new data/snapshots/$(NEW) \
		--queries data/golden/v1/queries.jsonl --queries data/golden/v2/queries.jsonl

report:  ## results/ → reports/*.md
	$(RUN) arc report
