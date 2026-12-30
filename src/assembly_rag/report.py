"""results/ → reports/*.md. 표의 숫자는 모두 results/ 원자료에서 다시 계산한다."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from rag_eval.stats import wilson_interval
from rag_eval.types import read_jsonl

STRATEGY_NAMES = {
    "full": "full (신규·변경·삭제)",
    "no_delete": "no_delete (삭제 끔)",
    "no_change": "no_change (변경 끔)",
    "new_only": "new_only (신규만)",
    "window7": "window7 (최근 7일 발의분만 재수집)",
}


def _table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---" if i == 0 else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _pct(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def _wilson_txt(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} = {k / n:.2f} [95% {lo:.2f}, {hi:.2f}]"


def _load(path: Path) -> list[dict[str, Any]]:
    return list(read_jsonl(path)) if path.exists() else []


# ------------------------------------------------------------------ 증분


def render_incremental(results: Path, reports: Path) -> Path | None:
    rows = _load(results / "replay" / "rows.jsonl")
    if not rows:
        return None
    meta = json.loads((results / "replay" / "meta.json").read_text())
    days = sorted({r["day"] for r in rows})
    by = {(r["day"], r["strategy"]): r for r in rows}
    strategies = [s for s in STRATEGY_NAMES if any(r["strategy"] == s for r in rows)]
    picks = [d for d in (days[6], days[29], days[59], days[-1]) if d in days]
    picks = sorted(set(picks))
    last = by[(days[-1], strategies[0])]["events_cum"]
    out = [
        "# 증분 색인 정합성: 되짚은 날짜별 스냅샷 재생",
        "",
        f"`make replay` 결과(`results/replay/`). 코퍼스는 `{meta['snapshot']}`의 의안 {meta['n_bills']}건이고,",
        f"{meta['start']}부터 {meta['end']}까지 {len(days)}일을 하루씩 재생했다. 날짜별 코퍼스는 수집일 스냅샷의",
        "단계별 날짜(발의·회부·상정·처리·철회)로 되짚은 것이다. 질의는 골든셋 v1의 "
        f"{meta['n_queries']}개, 검색 깊이는 상위 10건이다.",
        "",
        "재생 기간에 일어난 문서 변화(정답 코퍼스 기준, 하루 단위 합계)",
        "",
        _table(
            ["신규", "본문 변경(처리상태 포함)", "메타데이터만 변경", "삭제(철회)"],
            [
                [
                    str(last["new"]),
                    str(last["changed_text"]),
                    str(last["changed_meta"]),
                    str(last["deleted"]),
                ]
            ],
        ),
        "",
        "## 낡은 문서 비율",
        "",
        "낡은 문서 비율 = (해시가 다른 문서 + 좀비) / 색인 문서 수. 누락은 따로 센다.",
        "",
    ]
    hdr = ["전략"] + [f"{d} ({days.index(d) + 1}일째)" for d in picks]
    body = []
    for s in strategies:
        cells = [STRATEGY_NAMES[s]]
        for d in picks:
            r = by[(d, s)]
            cells.append(f"{_pct(r['stale_rate'])} (좀비 {r['zombie']}, 누락 {r['missing']})")
        body.append(cells)
    out += [
        _table(hdr, body),
        "",
        "## 검색 결과 불일치율 (증분 색인 대 전체 재구축, 상위 10건 집합)",
        "",
    ]
    body = []
    for s in strategies:
        cells = [STRATEGY_NAMES[s]]
        for d in picks:
            r = by[(d, s)]
            cells.append(
                f"{_pct(r['set_mismatch_rate'])} / 계류 필터 {_pct(r['pending_set_mismatch_rate'])}"
            )
        body.append(cells)
    out += [_table(hdr, body), ""]
    peak = {}
    for s in strategies:
        rs = [by[(d, s)] for d in days]
        peak[s] = (
            max(r["stale_rate"] for r in rs),
            max(r["set_mismatch_rate"] for r in rs),
            max(r["pending_set_mismatch_rate"] for r in rs),
        )
    out += [
        "## 기간 중 최댓값",
        "",
        _table(
            ["전략", "낡은 문서 비율", "검색 불일치(필터 없음)", "검색 불일치(계류 필터)"],
            [[STRATEGY_NAMES[s], _pct(a), _pct(b), _pct(c)] for s, (a, b, c) in peak.items()],
        ),
        "",
    ]
    nc = meta.get("numeric_check")
    if nc:
        v = nc["vectors"]
        out += [
            "## 임베딩 수치 재현성 (full 전략 대 캐시 없는 재구축)",
            "",
            "full 전략 색인은 날마다 그날 바뀐 청크만 묶어 임베딩했고, 비교 대상은 마지막 날 전체를 한 번에 "
            "새로 임베딩한 색인이다(캐시 없음).",
            "",
            _table(
                [
                    "비교한 청크",
                    "벡터 차이 최댓값",
                    "차이가 0이 아닌 청크",
                    "상위 10건 순서 불일치",
                    "계류 필터 순서 불일치",
                ],
                [
                    [
                        str(v["n_common"]),
                        f"{v['max_abs']:.2e}" if v["max_abs"] is not None else "-",
                        str(v["n_nonzero"]),
                        f"{nc['retrieval']['order_mismatch']}/{nc['retrieval']['n_queries']}",
                        f"{nc['retrieval_pending']['order_mismatch']}/{nc['retrieval_pending']['n_queries']}",
                    ]
                ],
            ),
            "",
        ]
    path = reports / "incremental.md"
    path.write_text("\n".join(out) + "\n")
    return path


# ------------------------------------------------------------------ 게이트


def render_gate(results: Path, reports: Path) -> Path | None:
    out = ["# 게이트 신뢰도: 검출률과 같은 커밋 재실행 실패율", ""]
    for version, suffix in (("v1", ""), ("v2", "-v2")):
        out += _gate_sections(results, version, suffix)
    if len(out) == 2:
        return None
    out += _either_gate(results)
    path = reports / "gate.md"
    path.write_text("\n".join(out) + "\n")
    return path


def _either_gate(results: Path) -> list[str]:
    """gate.yml 은 두 골든셋 판정 중 하나라도 실패하면 막는다. 그 기준의 검출·실패 수."""
    out = []
    for name, flag, label in (("planted", "detected", "검출"), ("reruns", "failed", "실패")):
        key = "name" if name == "planted" else "run"
        a = {r[key]: r[flag] for r in _load(results / name / "rows.jsonl")}
        b = {r[key]: r[flag] for r in _load(results / f"{name}-v2" / "rows.jsonl")}
        if not a or sorted(a) != sorted(b):
            continue
        k = sum(1 for x in a if a[x] or b[x])
        # 로컬 반복은 결정적이라 독립 표본이 아니다. 구간을 붙이지 않는다
        txt = _wilson_txt(k, len(a)) if name == "planted" else f"{k}/{len(a)}"
        out.append(f"- {label} {txt}")
    return (
        ["## 두 골든셋 중 하나라도 실패하면 막을 때 (gate.yml 의 판정)", "", *out, ""]
        if out
        else []
    )


def _gate_sections(results: Path, version: str, suffix: str) -> list[str]:
    base = results / f"baseline{suffix}" / "summary.json"
    if not base.exists():
        return []
    b = json.loads(base.read_text())
    per_q = _load(results / f"baseline{suffix}" / "per_query.jsonl")
    n = len(per_q)
    out = [f"## 기준선 (고정 코퍼스 × 골든셋 {version})", ""]
    rows = []
    for m in ("hit@1", "hit@5", "hit@10", "mrr", "ndcg@10", "recall@10"):
        if m not in b:
            continue
        if m.startswith("hit@"):
            k = int(round(b[m] * n))
            rows.append([m, _wilson_txt(k, n)])
        else:
            rows.append([m, f"{b[m]:.3f}"])
    out += [
        f"설정 지문 `{b['fingerprint']}`, 질의 {n}개, 문서 {b['n_docs']}건. hit@k 옆은 Wilson 95% 구간.",
        "",
        _table(["지표", "값"], rows),
        "",
    ]
    planted = _load(results / f"planted{suffix}" / "rows.jsonl")
    if planted:
        valid = [r for r in planted if r["detected"] is not None]
        k = sum(1 for r in valid if r["detected"])
        out += [
            f"## 심어 둔 회귀 (검출률, 골든셋 {version})",
            "",
            f"검출 {_wilson_txt(k, len(valid))}",
            "",
        ]
        body = []
        for r in planted:
            d = r["metrics"]
            deltas = ", ".join(f"{m} {v:+.3f}" for m, v in d.items()) if d else "-"
            verdict = "검출" if r["detected"] else ("놓침" if r["detected"] is False else "오류")
            why = "; ".join(r["reasons"] or []) if r["detected"] else "-"
            changed = "-" if r.get("changed_rankings") is None else str(r["changed_rankings"])
            body.append([r["name"], r["title"], r["kind"], verdict, deltas, changed, why])
        out += [
            "순위 변경 = 상위 10건 목록이 기준선과 하나라도 다른 질의 수. 판정에는 쓰지 않는다.",
            "",
            _table(
                ["패치", "내용", "분류", "판정", "기준선 대비 차이", "순위 변경", "실패 이유"], body
            ),
            "",
        ]
    reruns = _load(results / f"reruns{suffix}" / "rows.jsonl")
    if reruns:
        valid = [r for r in reruns if r["failed"] is not None]
        k = sum(1 for r in valid if r["failed"])
        changed = Counter(r.get("changed_rankings") for r in valid)
        walls = [r["wall_seconds"] for r in valid if r.get("wall_seconds")]
        out += [
            f"## 같은 커밋 재실행 실패율 (로컬, 골든셋 {version})",
            "",
            f"실패 {k}/{len(valid)}. 한 머신에서 매번 빈 임베딩 캐시로 코퍼스 전체를 다시 임베딩했다.",
            "같은 머신에서 같은 코드를 되풀이한 것이라 독립 표본으로 보지 않고, 구간도 적지 않는다.",
            f"기준선과 순위가 달라진 질의 수 분포: {dict(changed)}. 1회 소요 중앙값 {statistics.median(walls):.0f}초."
            if walls
            else "",
            "",
        ]
    return out


# ------------------------------------------------------------------ 리드타임


def render_leadtime(results: Path, reports: Path) -> Path | None:
    rows = _load(results / "leadtime" / "rows.jsonl")
    if not rows:
        return None
    names = {
        "cold": "캐시 없음(모델 내려받기 포함)",
        "model_cached": "모델만 캐시",
        "warm": "모델 + 임베딩 캐시",
    }
    body = []
    for cond in ("cold", "model_cached", "warm"):
        rs = [r for r in rows if r["condition"] == cond and r.get("wall_seconds")]
        if not rs:
            continue
        walls = [r["wall_seconds"] for r in rs]

        def med(key: str, rs=rs) -> str:
            v = [
                r["timings"].get(key)
                for r in rs
                if r.get("timings") and r["timings"].get(key) is not None
            ]
            return f"{statistics.median(v):.1f}" if v else "-"

        misses = [r["embedding"]["cache_misses_total"] for r in rs if r.get("embedding")]
        body.append(
            [
                names[cond],
                str(len(rs)),
                f"{statistics.median(walls):.1f}"
                + (f" ({min(walls):.1f}~{max(walls):.1f})" if len(walls) > 1 else ""),
                med("load_model"),
                med("evaluate"),
                med("consistency"),
                str(int(statistics.median(misses))) if misses else "-",
            ]
        )
    out = [
        "# 게이트 소요 시간: 캐시 전후 (로컬)",
        "",
        "`make leadtime` 결과(`results/leadtime/rows.jsonl`). `arc gate` 프로세스 전체의 벽시계 시간과 단계별 시간(초).",
        "",
        _table(
            [
                "조건",
                "횟수",
                "전체(중앙값)",
                "모델 적재",
                "품질 평가",
                "증분 정합성",
                "임베딩한 청크 수(두 단계 합계)",
            ],
            body,
        ),
        "",
        "임베딩한 청크 수는 품질 평가와 증분 정합성 검사에서 캐시에 없어 새로 임베딩한 청크를 더한 값이다.",
        "",
    ]
    path = reports / "leadtime.md"
    path.write_text("\n".join(out) + "\n")
    return path


# ------------------------------------------------------------------ GitHub 러너


def _spread(xs: list[float]) -> str:
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{statistics.median(xs):.1f} ({min(xs):.1f}~{max(xs):.1f})"


def render_actions(results: Path, reports: Path) -> Path | None:
    rows = _load(results / "actions" / "rows.jsonl")
    if not rows:
        return None
    jobs = _load(results / "actions" / "jobs.jsonl")
    gates = {"v1": "gate", "v2": "gate-v2"}
    by = {
        (w, v): [r for r in rows if r["workflow"] == w and r["gate"] == g]
        for w in ("gate", "planted", "gate-reruns")
        for v, g in gates.items()
    }

    body = []
    for w, label in (("planted", "심은 회귀 검출"), ("gate-reruns", "같은 커밋 재실행 실패")):
        blocked = {v: {r["name"] for r in by[w, v] if not r["pass"]} for v in gates}
        n = len(by[w, "v1"])
        counts = [len(blocked["v1"]), len(blocked["v2"]), len(blocked["v1"] | blocked["v2"])]
        body.append([label, *(_wilson_txt(k, n) for k in counts)])
    differs = []
    for v, suffix in (("v1", ""), ("v2", "-v2")):
        local = {r["name"]: r for r in _load(results / f"planted{suffix}" / "rows.jsonl")}
        for r in by["planted", v]:
            x = local[r["name"]]
            if x["detected"] == r["pass"] or x["reasons"] != r["reasons"]:
                differs.append(f"{r['name']}({v})")
    reruns = by["gate-reruns", "v1"] + by["gate-reruns", "v2"]
    same = all(len({json.dumps(r["metrics"]) for r in by["gate-reruns", v]}) == 1 for v in gates)
    out = [
        "# GitHub 러너에서 돌린 게이트",
        "",
        f"커밋 `{rows[0]['head'][:7]}` 의 수동 실행 결과(`results/actions/`)를 집계했다.",
        "",
        "## 판정",
        "",
        _table(["측정", "v1", "v2", "하나라도 실패하면 막음"], body),
        "",
        f"- 심은 회귀의 판정이나 실패 이유가 로컬과 다른 패치: {', '.join(differs) or '없음'}",
        f"- 반복 실행의 지표 값: {'골든셋마다 모두 같음' if same else '실행마다 다름'}. "
        f"기준선과 순위가 달라진 질의가 있는 판정: {sum(r['changed_rankings'] > 0 for r in reruns)}/{len(reruns)}",
        "",
        "## 단계별 소요 시간(초)",
        "",
        "여러 번 돌린 것은 중앙값(최소~최대)이다.",
        "",
    ]
    body = []
    for w in ("gate", "gate-reruns"):
        for v in gates:
            rs = by[w, v]
            steps = (
                _spread([r["timings"][k] for r in rs])
                for k in ("total", "load_model", "evaluate", "consistency")
            )
            chunks = statistics.median(r["embedded_chunks"] for r in rs)
            body.append([w, v, str(len(rs)), *steps, f"{chunks:,.0f}"])
    out += [
        _table(
            [
                "워크플로",
                "골든셋",
                "횟수",
                "전체",
                "모델 적재",
                "품질 평가",
                "증분 정합성",
                "임베딩한 청크 수",
            ],
            body,
        ),
        "",
        "## 반복 실행의 CPU별 소요 시간(초)",
        "",
    ]
    cpus: dict[str, list[dict[str, Any]]] = {}
    for r in reruns:
        cpus.setdefault(r["cpu"], []).append(r)
    body = []
    for cpu, rs in cpus.items():
        t = {v: [r["timings"]["total"] for r in rs if r["gate"] == g] for v, g in gates.items()}
        both = statistics.median(t["v1"] + t["v2"])
        body.append([cpu, str(len(t["v1"])), _spread(t["v1"]), _spread(t["v2"]), f"{both:.1f}"])
    body.sort(key=lambda r: float(r[-1]))
    out += [
        _table(["CPU", "작업", "v1", "v2", "v1·v2 합친 중앙값"], body),
        "",
        "## 작업 전체 시간(초)",
        "",
        "체크아웃과 의존성 설치를 포함한다. 결과를 모으는 작업은 뺐다.",
        "",
    ]
    body = []
    for w in ("gate", "planted", "gate-reruns"):
        secs = [
            j["seconds"]
            for j in jobs
            if j["workflow"] == w and j["job"] not in ("list", "summarize")
        ]
        rng = f"{min(secs)}~{max(secs)}" if len(secs) > 1 else "-"
        body.append([w, str(len(secs)), f"{statistics.median(secs):.0f}", rng])
    out += [_table(["워크플로", "작업", "중앙값", "최소~최대"], body), ""]
    path = reports / "actions.md"
    path.write_text("\n".join(out) + "\n")
    return path


# ------------------------------------------------------------------ 실제 스냅샷 두 개


def _header_tail(header: str | None) -> str:
    """머리줄에서 소관위·처리상태만 남긴다(표의 | 와 겹치지 않게 쉼표로 잇는다)."""
    return ", ".join(header.split(" | ")[3:]) if header else "색인 제외"


def render_live_sample(results: Path, reports: Path) -> Path | None:
    src = results / "live_sample"
    if not (src / "pair.json").exists():
        return None
    d = json.loads((src / "pair.json").read_text())
    rec, pair = d["reconstruct"], d["pair"]
    ev = pair["events"]
    week = _load(src / "weekly.jsonl")[-1]
    upd, before = week["update"], week["update"]["before"]
    n_q = pair["n_queries"]
    body = []
    for s, r in pair["strategies"].items():
        a, b = r["retrieval"], r["retrieval_pending"]
        body.append(
            [
                STRATEGY_NAMES[s],
                f"{_pct(r['stale_rate'])} (좀비 {r['zombie']}, 누락 {r['missing']})",
                f"{a['set_mismatch']}/{n_q}",
                f"{b['set_mismatch']}/{n_q}",
            ]
        )
    fields = ", ".join(f"`{k}` {v}건" for k, v in rec["mismatch_by_field"].items()) or "없음"
    out = [
        f"# 실제 스냅샷 두 개로 본 증분 갱신: {d['old']} → {d['new']}",
        "",
        "`make live-sample` 결과(`results/live_sample/`). 인증키 없이 같은 의안번호를 다시 조회하고 그 뒤 새로 발의된",
        "의안을 더한 표본이다. 되짚은 상태가 아니라 두 날짜에 실제로 받은 응답을 썼다.",
        "",
        "## 그 사이 바뀐 것",
        "",
        _table(
            ["신규", "본문 변경(처리상태 포함)", "삭제(철회)", "요약문 정정", "목록에서 사라짐"],
            [
                [
                    str(ev["new"]),
                    str(ev["changed_text"]),
                    str(ev["deleted"]),
                    str(pair["summary_changed"]),
                    str(rec["n_disappeared"]),
                ]
            ],
        ),
        "",
        f"색인 문서는 {pair['n_docs_old']:,}건에서 {pair['n_docs_new']:,}건이 됐다. 갱신하기 전 색인은 "
        f"{before['n_index']}건 중 {before['stale_text'] + before['stale_meta'] + before['zombie']}건"
        f"({_pct(before['stale_rate'])})이 낡은 상태였다.",
        "",
        "## 한 번에 갱신한 뒤 남는 차이",
        "",
        "질의는 골든셋 v1·v2를 합친 "
        f"{n_q}개이고, 상위 10건 집합이 전체 재구축과 다른 질의 수를 센다.",
        "",
        _table(
            ["전략", "낡은 문서 비율", "검색 불일치(필터 없음)", "검색 불일치(계류 필터)"], body
        ),
        "",
        *(
            []
            if ev["deleted"]
            else ["삭제가 한 건도 없었으므로 삭제 경로는 이 비교로 확인되지 않는다.", ""]
        ),
        "## 운영 명령으로 확인",
        "",
        f"`arc weekly` 로 증분 갱신한 색인과 캐시 없이 처음부터 만든 색인을 비교했다. 청크 {week['vectors']['n_common']:,}개 중 "
        f"{week['vectors']['n_nonzero']}개의 벡터가 최대 {week['vectors']['max_abs']:.2e} 달랐고, 상위 10건 순서 불일치는 "
        f"{week['retrieval']['order_mismatch']}/{week['retrieval']['n_queries']}(계류 필터 "
        f"{week['retrieval_pending']['order_mismatch']}/{week['retrieval_pending']['n_queries']})였다.",
        f"증분 갱신은 {upd['embedded_chunks']:,}개 청크를 다뤄 {upd['cache_misses']:,}개를 새로 임베딩했고, 전체 재구축은 "
        f"{upd['n_chunks']:,}개를 모두 임베딩했다.",
        "",
        "## 되짚기가 맞는가",
        "",
        f"{d['new']} 스냅샷을 {rec['day']} 로 되짚은 문서와 그날 실제로 받은 문서를 의안별로 비교했다. "
        f"{rec['n_compared']}건 중 {rec['n_mismatch']}건이 달랐다. 원인 필드(한 의안에 여럿일 수 있음): {fields}.",
        "",
        _table(
            ["의안번호", "그날 받은 머리줄", "되짚은 머리줄"],
            [
                [
                    m["bill_no"],
                    *(_header_tail(m[k]) for k in ("header_then", "header_reconstructed")),
                ]
                for m in rec["mismatches"]
            ],
        ),
        "",
    ]
    path = reports / "live_sample.md"
    path.write_text("\n".join(out) + "\n")
    return path


def render_all(results: Path, reports: Path) -> list[Path]:
    reports.mkdir(parents=True, exist_ok=True)
    out = []
    for fn in (
        render_incremental,
        render_gate,
        render_leadtime,
        render_actions,
        render_live_sample,
    ):
        p = fn(results, reports)
        if p is not None:
            out.append(p)
    return out
