"""M1 · smoke 贯通：三条线在合成数据上跑到 M1，证据齐全、Test 与真值封存、可只读核验。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src.v3.run import main
from tests.v3.conftest import run_dir

OUTS = ("data_audit.json", "splits.json", "action_map.json", "costs_manifest.json", "cost_examples.csv")


@pytest.mark.parametrize("dataset,k", [("synthetic", 3), ("hillstrom", 3), ("semi_synthetic", 5)])
def test_smoke_through_m1(v3home, dataset, k):
    argv = ["--dataset", dataset, "--mode", "smoke", "--run-id", "s1"]
    assert main([*argv, "--through", "M1"]) == 0
    d = run_dir(v3home, dataset, "smoke", "s1")
    for name in OUTS:
        assert (d / name).is_file(), name
    acc = json.loads((d / "acceptance" / "M1.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    assert acc["data_label"] == "SYNTHETIC_DO_NOT_REPORT"
    amap = json.loads((d / "action_map.json").read_text())
    assert [a["name"] for a in amap["actions"]] == [f"A{i}" for i in range(k)]
    sp = json.loads((d / "splits.json").read_text())
    assert set(sp["partitions"]) >= {"train", "model_valid", "cal", "select", "test"}
    for p in d.glob("data/**/labels/*.parquet"):           # 公开标签不含真值，Test 只在 sealed/
        cols = pd.read_parquet(p).columns
        assert not any(c.startswith("mu_") for c in cols)
        assert p.stem != "test"
    assert not (d / "data" / "features" / "test.parquet").exists()
    if dataset != "hillstrom":
        assert list(d.glob("sealed/*/truth/*.parquet"))
    cm = json.loads((d / "costs_manifest.json").read_text())
    assert cm["label"] == "SIMULATED_COST"
    sel = cm["partitions"]["select"]["S0"]
    assert sel["B"][str(30)] == sel["bmax"] * 30 // 100
    assert main([*argv, "--check", "M1"]) == 0


def test_hillstrom_smoke_select_cap(v3home):
    assert main(["--dataset", "hillstrom", "--mode", "smoke", "--run-id", "c1", "--through", "M1"]) == 0
    d = run_dir(v3home, "hillstrom", "smoke", "c1")
    cm = json.loads((d / "costs_manifest.json").read_text())
    n_sel = json.loads((d / "splits.json").read_text())["partitions"]["select"]["n"]
    assert cm["partitions"]["select"]["S0"]["bmax"] == 12 * n_sel
