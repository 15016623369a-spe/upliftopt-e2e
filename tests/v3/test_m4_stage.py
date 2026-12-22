"""M4 · smoke 贯通到 M4：P1 产物齐全、每路线至多四组、Select 硬 DR 选参、名单零超支。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src.v3.run import main
from tests.v3.conftest import run_dir


@pytest.mark.parametrize("dataset", ["synthetic", "hillstrom", "semi_synthetic"])
def test_smoke_through_m4(v3home, dataset):
    argv = ["--dataset", dataset, "--mode", "smoke", "--run-id", "s4"]
    assert main([*argv, "--through", "M4"]) == 0
    d = run_dir(v3home, dataset, "smoke", "s4")
    for name in ("p1_trace.csv", "p1_policy.json", "p1_repair.csv"):
        assert (d / name).is_file(), name
    acc = json.loads((d / "acceptance" / "M4.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    pol = json.loads((d / "p1_policy.json").read_text())
    assert 1 <= len(pol["configs"]) <= 4 and pol["selected"] in pol["configs"]
    best = max(c["select_dr"] for c in pol["configs"].values())
    assert pol["configs"][pol["selected"]]["select_dr"] == best
    tr = pd.read_csv(d / "p1_trace.csv")
    assert (tr["nu_after"] >= 0).all()
    rep = pd.read_csv(d / "p1_repair.csv")
    assert (rep["repair_spend"] <= rep["budget"]).all() and (rep["alloc_spend"] <= rep["budget"]).all()
    assert main([*argv, "--check", "M4"]) == 0
