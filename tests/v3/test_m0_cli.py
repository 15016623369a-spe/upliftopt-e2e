"""M0 · 入口合同：退出码、运行目录、续跑、只读核验、损坏与变更拒绝、锁。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.v3 import run as R
from src.v3.run import CHECK_FIELDS, main
from tests.v3.conftest import run_dir, tree_digest

REPO = Path(__file__).resolve().parents[2]
TOY = ["--dataset", "synthetic", "--mode", "smoke"]


def _m0(run_id="t1", *extra):
    return main([*TOY, "--run-id", run_id, "--through", "M0", *extra])


def test_help_from_repo_root():
    r = subprocess.run([sys.executable, "scripts/run_v3.py", "--help"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for flag in ("--dataset", "--mode", "--run-id", "--through", "--resume", "--check", "--freeze", "--evaluate"):
        assert flag in r.stdout


def test_entry_runs_from_other_cwd(tmp_path, v3home):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_v3.py"), *TOY, "--run-id", "sub1", "--through", "M0"],
                       cwd=tmp_path, capture_output=True, text=True, env={**os.environ})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (run_dir(v3home, "synthetic", "smoke", "sub1") / "manifest" / "M0.json").exists()


@pytest.mark.parametrize("argv", [
    ["--dataset", "nope", "--mode", "smoke", "--run-id", "x", "--through", "M0"],
    ["--dataset", "synthetic", "--mode", "smoke", "--run-id", "../x", "--through", "M0"],
    ["--dataset", "synthetic", "--mode", "smoke", "--run-id", "latest", "--through", "M0"],
    ["--dataset", "synthetic", "--mode", "smoke", "--run-id", "x", "--through", "M9"],
    ["--dataset", "synthetic", "--mode", "smoke", "--run-id", "x", "--through", "M0", "--check", "M0"],
    ["--dataset", "synthetic", "--mode", "smoke", "--run-id", "x"],
    ["--dataset", "synthetic", "--mode", "dev", "--run-id", "x", "--through", "M0"],
    ["--dataset", "synthetic", "--mode", "smoke", "--through", "M0"],
    ["--dataset", "synthetic", "--mode", "smoke", "--run-id", "x", "--through", "M0", "--parent-id", "x"],
])
def test_bad_arguments_exit_2(argv, v3home):
    assert main(argv) == R.EXIT_CONFIG
    assert not (v3home / "artifacts" / "v3" / "synthetic" / "smoke" / "x").exists()


def test_smoke_rejects_data_root(v3home, tmp_path):
    assert _m0("t1", "--data-root", str(tmp_path)) == R.EXIT_CONFIG


def test_m0_smoke_passes_and_writes_evidence(v3home):
    assert _m0() == 0
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    acc = json.loads((d / "acceptance" / "M0.json").read_text())
    assert acc["stage"] == "M0" and acc["status"] == "PASS"
    assert acc["checks"], "空测试不可通过"
    for row in acc["checks"]:
        assert tuple(row) == CHECK_FIELDS
        assert row["status"] == "PASS", row
    ids = {r["check_id"] for r in acc["checks"]}
    assert {"M0.config", "M0.dependencies", "M0.baseline", "M0.protected_v2", "M0.access", "M0.lock"} <= ids
    for name in ("run.json", "logs/M0.log", "progress.md", "manifest/M0.json", "config.resolved.json",
                 "environment.json", "source.json"):
        assert (d / name).exists(), name
    meta = json.loads((d / "run.json").read_text())
    assert meta["labels"]["data"] == "SYNTHETIC_DO_NOT_REPORT"
    assert meta["data_root"] is None
    assert not (d / ".lock").exists()


def test_unimplemented_stage_exits_nonzero(v3home, monkeypatch):
    monkeypatch.delitem(R.STAGE_IMPL, "M1", raising=False)
    assert main([*TOY, "--run-id", "t1", "--through", "M1"]) == R.EXIT_DEPENDENCY
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    assert (d / "manifest" / "M0.json").exists()
    assert not (d / "manifest" / "M1.json").exists()
    assert "NOT_RUN" in (d / "progress.md").read_text()


@pytest.mark.parametrize("flag", ["--freeze", "--evaluate"])
def test_unimplemented_freeze_and_evaluate(v3home, monkeypatch, flag):
    assert _m0() == 0
    monkeypatch.setattr(R, "FREEZE_IMPL", None)
    monkeypatch.setattr(R, "EVALUATE_IMPL", None)
    assert main([*TOY, "--run-id", "t1", "--resume", flag]) == R.EXIT_DEPENDENCY


def test_existing_run_requires_resume(v3home):
    assert _m0() == 0
    assert _m0() == R.EXIT_CONFIG


def test_resume_without_run(v3home):
    assert _m0("ghost", "--resume") == R.EXIT_CONFIG


def test_resume_skips_verified_stage(v3home):
    assert _m0() == 0
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    before = (d / "manifest" / "M0.json").read_bytes()
    assert _m0("t1", "--resume") == 0
    assert (d / "manifest" / "M0.json").read_bytes() == before
    assert "skip M0" in (d / "logs" / "runner.log").read_text()


def test_check_is_read_only(v3home):
    assert _m0() == 0
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    snap = tree_digest(d)
    assert main([*TOY, "--run-id", "t1", "--check", "M0"]) == 0
    assert tree_digest(d) == snap


def test_check_missing_stage_fails(v3home):
    assert _m0() == 0
    assert main([*TOY, "--run-id", "t1", "--check", "M1"]) == R.EXIT_ACCEPTANCE


@pytest.mark.parametrize("victim", ["config.resolved.json", "acceptance/M0.json", "logs/M0.log", "run.json"])
def test_tampered_evidence_rejected(v3home, victim):
    assert _m0() == 0
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    with (d / victim).open("a") as f:
        f.write(" ")
    assert main([*TOY, "--run-id", "t1", "--check", "M0"]) == R.EXIT_ACCEPTANCE
    assert _m0("t1", "--resume") == R.EXIT_ACCEPTANCE


def test_deleted_output_rejected(v3home):
    assert _m0() == 0
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    (d / "environment.json").unlink()
    assert main([*TOY, "--run-id", "t1", "--check", "M0"]) == R.EXIT_ACCEPTANCE


def test_config_change_refuses_resume_and_needs_parent(v3home, cfgdir):
    assert _m0("t1", "--config-dir", str(cfgdir)) == 0
    p = cfgdir / "synthetic.yaml"
    p.write_text(p.read_text().replace("q_sensitivity_pct: [10, 100]", "q_sensitivity_pct: [20, 100]"))
    assert _m0("t1", "--resume", "--config-dir", str(cfgdir)) == R.EXIT_ACCEPTANCE
    assert _m0("t2", "--config-dir", str(cfgdir), "--parent-id", "t1") == 0
    meta = json.loads((run_dir(v3home, "synthetic", "smoke", "t2") / "run.json").read_text())
    assert meta["parent"]["run_id"] == "t1" and len(meta["parent"]["run_json_sha256"]) == 64


def test_parent_must_exist(v3home):
    assert _m0("t2", "--parent-id", "nobody") == R.EXIT_CONFIG


def test_live_lock_blocks_resume(v3home):
    assert _m0() == 0
    d = run_dir(v3home, "synthetic", "smoke", "t1")
    lock = d / ".lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "host": R.socket.gethostname()}))
    assert _m0("t1", "--resume") == R.EXIT_ACCEPTANCE
    assert json.loads(lock.read_text())["pid"] == os.getpid()


def test_dev_requires_data_root(v3home):
    assert main(["--dataset", "hillstrom", "--mode", "dev", "--run-id", "d1", "--through", "M0"]) == R.EXIT_DEPENDENCY


def test_dev_data_root_must_exist(v3home, tmp_path):
    assert main(["--dataset", "hillstrom", "--mode", "dev", "--run-id", "d1", "--through", "M0",
                 "--data-root", str(tmp_path / "missing")]) == R.EXIT_DEPENDENCY


def test_run_directory_layout(v3home):
    assert _m0("lay1") == 0
    d = run_dir(v3home, "synthetic", "smoke", "lay1")
    meta = json.loads((d / "run.json").read_text())
    assert meta["paths"]["run_dir"] == "artifacts/v3/synthetic/smoke/lay1"
    assert meta["paths"]["report_dir"] == "reports/v3/synthetic/smoke/lay1"
