"""M3 · smoke 贯通到 M3：产物齐全、零超支零非法零重复、B4 按 Select 硬 DR 选出、单动作对照用相同绝对 B。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.v3.run import main
from tests.v3.conftest import run_dir

OUTS = ("solver_diagnostics.json", "baselines.csv", "allocation.parquet", "b4_selection.csv", "shared_init.pt",
        "b4_frontier.csv", "arm_usage.csv", "switch_b4_vs_single.csv", "m3_summary.json")


@pytest.mark.parametrize("dataset,k", [("synthetic", 3), ("hillstrom", 3), ("semi_synthetic", 5)])
def test_smoke_through_m3(v3home, dataset, k):
    argv = ["--dataset", dataset, "--mode", "smoke", "--run-id", "s3"]
    assert main([*argv, "--through", "M3"]) == 0
    d = run_dir(v3home, dataset, "smoke", "s3")
    for name in OUTS:
        assert (d / name).is_file(), name
    acc = json.loads((d / "acceptance" / "M3.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    alloc = pd.read_parquet(d / "allocation.parquet")
    for (_, _, _, _), g in alloc.groupby(["method", "variant", "scenario", "q_pct"]):
        assert g["row_id"].is_unique
        assert g["cost"].sum() <= g["budget"].iloc[0]
        assert ((g["action"] >= 0) & (g["action"] < k)).all()
    sel = pd.read_csv(d / "b4_selection.csv")
    assert set(sel["candidate"]) == {"B4-Tree/probability", "B4-Tree/dr_regression", "B4-Neural"}
    assert sel["selected"].sum() == 1
    win = sel.loc[sel["selected"], "dr_value"].iloc[0]
    assert win == sel["dr_value"].max()
    bl = pd.read_csv(d / "baselines.csv")
    budgets = bl[(bl["scenario"] == "S0") & (bl["q_pct"] == 30)]["budget"].unique()
    assert budgets.size == 1                                      # 单动作限制不缩小 B
    assert {"A0_none", "uniform"} <= set(bl["method"])
    if dataset == "hillstrom":
        assert "segment" in set(bl["method"]) and (d / "pilot_only.csv").is_file()
    assert main([*argv, "--check", "M3"]) == 0
