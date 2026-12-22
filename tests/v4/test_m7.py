"""V4 M7 · 本地账本：纯函数、缓存键、全部账本场景（含独立进程并发与崩溃）。"""
from __future__ import annotations

import json

import numpy as np

from src.v4 import replay_fixtures as F
from src.v4.ledger import allocate, list_key, score, score_key
from src.v4.run import main
from src.v4.stage_m7 import run_scenarios
from tests.v4.conftest import run_dir


def test_pure_functions_and_keys():
    b = F.batch(5, 120, 5)
    m = F.model(3, 5)
    s1, s2 = score(b["X"], m), score(b["X"], m)
    assert np.array_equal(s1, s2)
    cap = F.cap_for(b["C"], b["M"], 30)
    r = allocate(s1, b["C"], b["M"], cap, b["ids"])
    assert r["spend"] <= cap and r["actions"].shape == (120,)
    k = score_key(m, b["X"], b["ids"], "actions-k5")
    assert k != score_key(m, b["X"], b["ids"][::-1], "actions-k5")                 # 行顺序
    assert k != score_key(m, b["X"], b["ids"], "actions-k5b")                      # 动作版本
    assert k != score_key(F.model(4, 5), b["X"], b["ids"], "actions-k5")           # 模型
    assert list_key(k, cap, b["C"], b["M"], 0) != list_key(k, cap + 1, b["C"], b["M"], 0)
    assert list_key(k, cap, b["C"], b["M"], 0) != list_key(k, cap, b["C"], b["M"], 1)


def test_ledger_scenarios(tmp_path):
    out = run_scenarios(tmp_path / "w")
    bad = {k: v for k, v in out["scenarios"].items() if not v["pass"]}
    assert not bad, bad
    sc = out["scenarios"]
    assert sc["cap_100_72_80_60"]["remaining_at_80"] == 8 and sc["cap_100_72_80_60"]["gap"] == 12
    assert all(r["used"] == 7 for r in sc["concurrency_10_7_7"]["rounds"])
    assert sc["global_audit"]["new_overspend"] == 0 and sc["global_audit"]["duplicate_commitments"] == 0
    log = (tmp_path / "w" / "request_log.jsonl").read_text().splitlines()
    assert log and all("ids" not in json.loads(x) for x in log)


def test_smoke_m7_stage(v4home):
    assert main(["--mode", "bench", "--run-id", "b7", "--through", "M7"]) == 0
    d = run_dir(v4home, "bench", "b7")
    acc = json.loads((d / "acceptance" / "M7.json").read_text())
    assert acc["status"] == "PASS"
    for f in ("ledger_tests.json", "request_log.jsonl", "replay_summary.csv"):
        assert (d / f).is_file()
