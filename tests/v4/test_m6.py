"""V4 M6 · smoke 全链到 M6：冻结（只读）、内部模拟签收、两步评价；篡改签收 / 冻结 / 名单须拒绝解封。"""
from __future__ import annotations

import json
import os
import stat

import numpy as np
import pandas as pd
import pytest

from src.v3.errors import AcceptanceError
from src.v4 import protocol as PR
from src.v4.formal_eval import holm, paired
from src.v4.run import main
from tests.v4.conftest import run_dir


def test_paired_and_holm():
    r = paired(np.array([1.0, 2.0, 3.0, 4.0]))
    assert abs(r["mean"] - 2.5) < 1e-12 and r["ci"][0] < 2.5 < r["ci"][1] and not r["degenerate"]
    assert paired(np.array([1.0, 1.0, 1.0]))["degenerate"]
    adj = holm([0.01, 0.04, 0.03, None])
    assert adj[0] == pytest.approx(0.04) and adj[3] == 1.0 and adj[2] == pytest.approx(0.09)


def test_smoke_through_m6(v4home):
    assert main(["--mode", "smoke", "--run-id", "m6", "--through", "M6"]) == 0
    d = run_dir(v4home, "smoke", "m6")
    acc = json.loads((d / "acceptance" / "M6.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    for f in ("policy_value.csv", "oracle.csv", "paired_reps.csv", "contrasts.json", "mechanism.csv", "action_switch.csv",
              "access_log.jsonl"):
        assert (d / f).is_file(), f
    fz = d / "freeze"
    for f in (*PR.FREEZE_FILES, "freeze_manifest.json"):
        assert not (os.stat(fz / f).st_mode & stat.S_IWUSR), f"{f} 不是只读"
    C = json.loads((d / "contrasts.json").read_text())
    assert C["primary"]["R"] == len(pd.read_csv(d / "paired_reps.csv"))
    assert "ids" not in (d / "access_log.jsonl").read_text()
    assert main(["--mode", "smoke", "--run-id", "m6", "--check", "M6"]) == 0
    # 篡改签收：拒绝解封
    sp = fz / PR.SIGNOFF_REL
    os.chmod(sp, 0o644)
    so = json.loads(sp.read_text())
    so["frozen_sha256"] = "0" * 64
    sp.write_text(json.dumps(so))
    with pytest.raises(AcceptanceError, match="冻结哈希"):
        PR.verify_signoff(fz, sp, "m6", home=v4home, allow_simulated=True)
    # 篡改冻结文件
    mp = fz / "matrix.csv"
    os.chmod(mp, 0o644)
    mp.write_text(mp.read_text().replace("PLANNED", "OK", 1))
    with pytest.raises(AcceptanceError, match="冻结文件被改动"):
        PR.verify_freeze(fz)
