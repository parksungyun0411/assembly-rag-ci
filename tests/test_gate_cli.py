"""``arc gate`` 를 작은 코퍼스와 해시 임베더로 끝까지 돌려, 나쁜 변경에서 종료 코드 1이 나는지 본다."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from assembly_rag import cli, docs, embed
from assembly_rag.embed import Encoder, HashEmbedder
from assembly_rag.gate import file_sha, golden_sha
from assembly_rag.index import VectorIndex

from .conftest import bill

TOPICS = [
    "간병비 요양급여",
    "전세사기 피해자",
    "학교 급식 위생",
    "전동킥보드 주차",
    "산불 진화 헬기",
]


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


@pytest.fixture
def gate_args(tmp_path, monkeypatch):
    # 의안명은 모두 비슷하고 주제는 요약문에만 있다. 앞 두 건은 되짚은 날짜 사이에 회부·철회된다.
    stages = [{"committee_dt": "2026-08-03"}, {"proc_dt": "2026-08-10", "proc_result": "철회"}]
    bills = [
        bill(str(i), summary=f"{t} 지원을 넓히려는 것임.", **(stages[i] if i < 2 else {}))
        for i, t in enumerate(TOPICS)
    ] + [bill("9", summary="공휴일 지정.", propose_dt="2026-08-12")]
    _jsonl(tmp_path / "bills.jsonl", bills)
    golden = tmp_path / "golden"
    kept = [i for i in range(len(TOPICS)) if i != 1]  # 철회된 의안은 정답이 될 수 없다
    _jsonl(golden / "queries.jsonl", [{"qid": f"q{i}", "text": TOPICS[i]} for i in kept])
    _jsonl(
        golden / "qrels.jsonl", [{"qid": f"q{i}", "docid": f"PRC_{i}", "grade": 2} for i in kept]
    )
    (golden / "MANIFEST.json").write_text(json.dumps({"sha256": golden_sha(golden)}))
    pipeline = {"embedding": {"model": "hash", "revision": "0"}}
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(pipeline))
    gate = {
        "golden_dir": str(golden),
        "corpus": {
            "path": str(tmp_path / "bills.jsonl"),
            "sha256": file_sha(tmp_path / "bills.jsonl"),
        },
        "baseline_dir": str(tmp_path / "baseline"),
        "max_drop": {"hit@10": 0.05, "mrr": 0.05, "ndcg@10": 0.05},
        "consistency": {"checkpoints": ["2026-08-01", "2026-08-05", "2026-08-20"]},
    }
    (tmp_path / "gate.yaml").write_text(yaml.safe_dump(gate))
    monkeypatch.setattr(
        cli, "make_encoder", lambda s, cfg, **kw: Encoder(HashEmbedder(), cfg.embedding)
    )
    args = ["gate", "--config", str(tmp_path / "pipeline.yaml")]
    args += ["--gate", str(tmp_path / "gate.yaml"), "--out", str(tmp_path / "out")]
    cli.main([*args, "--write-baseline"])
    return args


def _reasons(tmp_path: Path) -> str:
    return " ".join(json.loads((tmp_path / "out" / "gate.json").read_text())["reasons"])


def test_unchanged_code_exits_zero(gate_args, tmp_path):
    cli.main(gate_args)
    assert _reasons(tmp_path) == ""


def test_quality_regression_exits_one(gate_args, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "clean_summary", lambda s: "")  # 본문을 통째로 잃는 변경
    with pytest.raises(SystemExit) as e:
        cli.main(gate_args)
    assert e.value.code == 1
    assert "mrr" in _reasons(tmp_path)


def test_incremental_regression_exits_one(gate_args, tmp_path, monkeypatch):
    monkeypatch.setattr(VectorIndex, "remove_doc", lambda self, d: None)  # 철회 반영 누락
    with pytest.raises(SystemExit) as e:
        cli.main(gate_args)
    assert e.value.code == 1
    assert "좀비 1" in _reasons(tmp_path)


def test_edited_golden_exits_one(gate_args, tmp_path):
    with open(tmp_path / "golden" / "qrels.jsonl", "a") as f:
        f.write('{"qid": "q0", "docid": "PRC_9", "grade": 1}\n')
    with pytest.raises(SystemExit) as e:
        cli.main(gate_args)
    assert e.value.code == 1
    assert "골든셋 해시" in _reasons(tmp_path)


def _edited_embed(tmp_path: Path, old: str, new: str):
    """embed.py 의 한 줄을 바꾼 사본을 모듈로 불러온다."""
    src = Path(embed.__file__).read_text(encoding="utf-8")
    assert src.count(old) == 1
    path = tmp_path / "embed_edited.py"
    path.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("embed_edited", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_embed_code_regression_exits_one_with_warm_cache(gate_args, tmp_path, monkeypatch):
    def use(mod) -> None:
        def make_encoder(s, cfg, **kw):
            cache = mod.open_cache(tmp_path / "emb")
            return mod.Encoder(mod.HashEmbedder(), cfg.embedding, cache)

        monkeypatch.setattr(cli, "make_encoder", make_encoder)

    def misses() -> int:
        out = json.loads((tmp_path / "out" / "gate.json").read_text())
        return out["embedding"]["cache_misses_total"]

    use(embed)
    cli.main(gate_args)
    assert misses() > 0
    cli.main(gate_args)
    assert misses() == 0  # 같은 코드는 채워 둔 캐시만 쓴다
    # 입력을 앞 20자에서 자르는 변경. 질의는 20자보다 짧아 그대로이고, 문서는 주제가 잘려 나간다
    use(_edited_embed(tmp_path, "range(len(t) - 1)", "range(min(len(t), 20) - 1)"))
    with pytest.raises(SystemExit) as e:
        cli.main(gate_args)
    assert e.value.code == 1
    assert misses() > 0
    assert "mrr" in _reasons(tmp_path)
