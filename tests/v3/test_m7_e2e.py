"""M7 · smoke 按 M6 相同子命令贯通 M0–M7：冻结 → 独立评价 → 报告 → 只读核验；篡改检出、恢复登记、白名单。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src.v3.run import main
from tests.v3.conftest import run_dir


def _cli(ds, rid, *extra, mode="smoke"):
    return main(["--dataset", ds, "--mode", mode, "--run-id", rid, *extra])


@pytest.mark.parametrize("dataset", ["synthetic", "hillstrom", "semi_synthetic"])
def test_smoke_m0_to_m7(v3home, dataset):
    assert _cli(dataset, "e7", "--through", "M6") == 0
    assert _cli(dataset, "e7", "--resume", "--freeze") == 0
    assert _cli(dataset, "e7", "--resume", "--evaluate") == 0
    assert _cli(dataset, "e7", "--resume", "--through", "M7") == 0
    assert _cli(dataset, "e7", "--check", "M7") == 0
    d = run_dir(v3home, dataset, "smoke", "e7")
    acc = json.loads((d / "acceptance" / "M7.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    rep = v3home / "reports" / "v3" / dataset / "smoke" / "e7"
    for name in ("report.md", "policy_value.csv", "action_switch.csv", "mechanism.csv", "manifest.json", "access_log.jsonl",
                 "bootstrap.json"):
        assert (rep / name).is_file(), name
    if dataset != "hillstrom":
        assert (rep / "oracle.csv").is_file()
    text = (rep / "report.md").read_text()
    assert "SYNTHETIC_DO_NOT_REPORT" in text.splitlines()[2]
    pv = pd.read_csv(rep / "policy_value.csv")
    assert (pv["spend"] <= pv["budget"]).all()
    man = json.loads((rep / "manifest.json").read_text())
    assert man["whitelist_ok"] and not any(f.endswith((".parquet", ".pt", ".txt")) for f in man["files"])
    for f in rep.glob("*.csv"):
        assert "row_id" not in pd.read_csv(f, nrows=1).columns
    log = [json.loads(x) for x in (rep / "access_log.jsonl").read_text().splitlines()]
    assert {r["stage"] for r in log if r["partition"] == "test" and r["granted"]} == {"M7"}


def test_evaluate_recovery_and_tamper(v3home):
    ds = "synthetic"
    assert _cli(ds, "t7", "--through", "M6") == 0
    assert _cli(ds, "t7", "--resume", "--evaluate") == 4             # 未冻结不评价
    assert _cli(ds, "t7", "--resume", "--freeze") == 0
    assert _cli(ds, "t7", "--resume", "--evaluate") == 0
    d = run_dir(v3home, ds, "smoke", "t7")
    first = (d / "eval" / "lists_manifest.json").read_text()
    assert _cli(ds, "t7", "--resume", "--evaluate") == 0              # 恢复：名单逐位相同
    la = json.loads((d / "eval" / "label_access.json").read_text())
    assert len(la["recoveries"]) == 1
    assert json.loads(first)["lists_sha256"] == json.loads((d / "eval" / "lists_manifest.json").read_text())["lists_sha256"]
    assert _cli(ds, "t7", "--resume", "--through", "M7") == 0
    pv = d / "eval" / "policy_value.csv"
    pv.write_text(pv.read_text().replace(",", ";", 1))
    assert _cli(ds, "t7", "--check", "M7") == 4


def test_tampered_freeze_blocks_evaluate(v3home):
    ds = "synthetic"
    assert _cli(ds, "f7", "--through", "M6") == 0
    assert _cli(ds, "f7", "--resume", "--freeze") == 0
    d = run_dir(v3home, ds, "smoke", "f7")
    w = sorted(d.glob("models/m6/**/*.pt"))[0]
    w.write_bytes(w.read_bytes() + b"x")
    assert _cli(ds, "f7", "--resume", "--evaluate") == 4
    assert not (d / "eval" / "lists.parquet").exists()


def test_report_without_evaluation_is_blocked(v3home):
    ds = "synthetic"
    assert _cli(ds, "r7", "--through", "M6") == 0
    assert _cli(ds, "r7", "--resume", "--freeze") == 0
    assert _cli(ds, "r7", "--resume", "--through", "M7") == 3
