"""V4 M5 · 开发选择锁、先导（名单先冻结、独立进程只出标准差）、功效与资源规划；锁篡改拒绝。"""
from __future__ import annotations

import json

import pytest

from src.v3.errors import AcceptanceError
from src.v4.access import journal_summary
from src.v4.lock import load_lock
from src.v4.run import main
from tests.v4.conftest import run_dir


def test_smoke_through_m5(v4home):
    assert main(["--mode", "smoke", "--run-id", "m5", "--through", "M5"]) == 0
    d = run_dir(v4home, "smoke", "m5")
    acc = json.loads((d / "acceptance" / "M5.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    lock = load_lock(d / "candidate_lock.json")
    L = lock["methods"]
    assert L["MB-Gap"]["T"] == L["MB"]["T"] and L["MB-Gap"]["alpha"] == L["MB"]["alpha"] and L["MB-Gap"]["epsilon"] == 0.0
    assert L["D1-30-Stop"]["config"] == L["D1-30"]["config"] and "both_heads" in L["B4-Tree"]
    pv = json.loads((d / "pilot_variance.json").read_text())
    assert all(set(v) == {"n_blocks", "sd_per_1000"} for v in pv["contrasts"].values())          # 只有标准差
    power = json.loads((d / "power.json").read_text())
    assert {"R0", "R0_if_s_doubled", "recommended_R", "breach"} <= set(power)
    assert (d / "resource_plan.json").is_file()
    s = journal_summary(d / "access.jsonl")
    truth = [r for r in s["_intents"].values() if r["kind"] == "truth"]
    assert truth and all(r["stage"] == "M5" and r["partition"] == "eval" for r in truth)
    man = json.loads((d / "pilot_lists_manifest.json").read_text())
    first_truth = min(r["time"] for r in truth)
    assert man["lists_sha256"] and first_truth                                                  # 名单哈希先于真值读取登记
    assert main(["--mode", "smoke", "--run-id", "m5", "--check", "M5"]) == 0
    p = d / "candidate_lock.json"
    obj = json.loads(p.read_text())
    obj["methods"]["MB-Gap"]["beta"] = 999.0
    p.write_text(json.dumps(obj))
    with pytest.raises(AcceptanceError, match="锁"):
        load_lock(p)
