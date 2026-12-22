"""M5 · smoke 贯通到 M5：梯度验收留证、两分支成对训练与选参、α=0 对账、名单零超支。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src.v3.run import main
from tests.v3.conftest import run_dir


@pytest.mark.parametrize("dataset", ["synthetic", "hillstrom", "semi_synthetic"])
def test_smoke_through_m5(v3home, dataset):
    argv = ["--dataset", dataset, "--mode", "smoke", "--run-id", "s5"]
    assert main([*argv, "--through", "M5"]) == 0
    d = run_dir(v3home, dataset, "smoke", "s5")
    for name in ("gradcheck.json", "solver_trace.csv", "mechanism_pairs.json", "soft_hard_gap.csv", "allocation_d1.parquet"):
        assert (d / name).is_file(), name
    acc = json.loads((d / "acceptance" / "M5.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    assert json.loads((d / "gradcheck.json").read_text())["all_pass"]
    mp = json.loads((d / "mechanism_pairs.json").read_text())
    assert mp["selected"] in mp["configs"] and 1 <= len(mp["configs"]) <= 4
    means = {c: v["pair_mean_dr"] for c, v in mp["configs"].items()}
    assert means[mp["selected"]] == max(means.values())
    tr = pd.read_csv(d / "solver_trace.csv")
    assert set(tr["branch"]) == {"D1-Implicit", "D1-StopGrad"}
    act = tr[tr["status"] == "active"]
    assert (act["residual"].abs() <= 1e-6 * act["B"].clip(lower=1)).all()
    alloc = pd.read_parquet(d / "allocation_d1.parquet")
    for _, g in alloc.groupby(["config", "branch"]):
        assert g["cost"].sum() <= g["budget"].iloc[0] and g["row_id"].is_unique
    assert main([*argv, "--check", "M5"]) == 0
