"""V4 M0 · 入口合同：动作互斥、退出码、plan 只读、无数据启动、锁竞争、恢复、只读核验与篡改拒绝。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.v4 import run as R
from src.v4.run import main
from tests.v4.conftest import run_dir, tree_digest

REPO = Path(__file__).resolve().parents[2]
SM = ["--mode", "smoke"]


def _m0(rid="s0", *extra):
    return main([*SM, "--run-id", rid, "--through", "M0", *extra])


def test_help_from_repo_root():
    r = subprocess.run([sys.executable, "scripts/run_v4.py", "--help"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in ("--mode", "--run-id", "--plan", "--through", "--check", "--freeze", "--evaluate", "--resume",
              "--parent-id", "--data-root", "--approval", "--bench-id"):
        assert f in r.stdout


@pytest.mark.parametrize("argv", [
    ["--mode", "prod", "--run-id", "x", "--through", "M0"],
    ["--mode", "smoke", "--run-id", "../x", "--through", "M0"],
    ["--mode", "smoke", "--run-id", "latest", "--through", "M0"],
    ["--mode", "smoke", "--run-id", "x", "--through", "M0", "--plan"],
    ["--mode", "smoke", "--run-id", "x"],
    ["--mode", "smoke", "--run-id", "x", "--through", "M10"],
    ["--mode", "smoke", "--run-id", "x", "--through", "M0", "--parent-id", "x"],
    ["--mode", "smoke", "--run-id", "x", "--through", "M0", "--approval", "a.json"],
    ["--mode", "dev", "--run-id", "x", "--through", "M6"],              # 超出 dev 允许的阶段
    ["--mode", "bench", "--run-id", "x", "--through", "M1"],            # bench 只含 M0、M3、M7、M8
])
def test_bad_arguments_exit_2(v4home, argv):
    assert main(argv) == R.EXIT_CONFIG
    assert not (v4home / "artifacts" / "v4").exists() or not any((v4home / "artifacts" / "v4").rglob("run.json"))


def test_plan_is_read_only_and_lists_steps(v4home, capsys):
    assert main([*SM, "--run-id", "p0", "--plan"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reads_labels"] is False and out["writes"] is False
    assert [s["stage"] for s in out["steps"]][:2] == ["M0", "M1"] and out["inputs"]
    assert not any(v4home.rglob("*"))


def test_m0_smoke_passes_without_data(v4home):
    assert _m0() == 0
    d = run_dir(v4home, "smoke", "s0")
    acc = json.loads((d / "acceptance" / "M0.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    for n in ("run.json", "environment.json", "config.resolved.json", "source_fingerprint.json", "logs/M0.log", "progress.md",
              "manifest/M0.json"):
        assert (d / n).is_file(), n
    env = json.loads((d / "environment.json").read_text())
    assert env["runtime"]["device"] == "cpu" and env["runtime"]["threads"] == 4 and env["runtime"]["deterministic"]
    meta = json.loads((d / "run.json").read_text())
    assert meta["data_root"] is None and meta["labels"]["data"] == "SYNTHETIC_DO_NOT_REPORT"
    assert {"src", "tests", "configs", "docs/v4"} <= set(meta["source"]["code_paths"])


def test_dev_requires_data_root(v4home, tmp_path):
    assert main(["--mode", "dev", "--run-id", "d0", "--through", "M0"]) == R.EXIT_DEPENDENCY
    assert main(["--mode", "dev", "--run-id", "d0", "--through", "M0", "--data-root", str(tmp_path / "no")]) == R.EXIT_DEPENDENCY
    assert _m0("s1", "--data-root", str(tmp_path)) == R.EXIT_CONFIG


def test_unimplemented_stage_nonzero(v4home, monkeypatch):
    monkeypatch.delitem(R.STAGE_IMPL, "M1", raising=False)
    assert main([*SM, "--run-id", "u0", "--through", "M1"]) == R.EXIT_DEPENDENCY
    assert "NOT_RUN" in (run_dir(v4home, "smoke", "u0") / "progress.md").read_text()


def test_existing_resume_and_check(v4home):
    assert _m0() == 0
    assert _m0() == R.EXIT_CONFIG
    assert _m0("ghost", "--resume") == R.EXIT_CONFIG
    d = run_dir(v4home, "smoke", "s0")
    before = (d / "manifest" / "M0.json").read_bytes()
    assert _m0("s0", "--resume") == 0 and (d / "manifest" / "M0.json").read_bytes() == before
    snap = tree_digest(d)
    assert main([*SM, "--run-id", "s0", "--check", "M0"]) == 0
    assert tree_digest(d) == snap


@pytest.mark.parametrize("victim", ["config.resolved.json", "environment.json", "acceptance/M0.json", "run.json"])
def test_tamper_rejected(v4home, victim):
    assert _m0() == 0
    d = run_dir(v4home, "smoke", "s0")
    with (d / victim).open("a") as f:
        f.write(" ")
    assert main([*SM, "--run-id", "s0", "--check", "M0"]) == R.EXIT_ACCEPTANCE
    assert _m0("s0", "--resume") == R.EXIT_ACCEPTANCE


def test_config_change_needs_new_run(v4home, cfgdir):
    assert _m0("c0", "--config-dir", str(cfgdir)) == 0
    p = cfgdir / "smoke.yaml"
    p.write_text(p.read_text().replace("lgbm_max_rounds: 30", "lgbm_max_rounds: 31"))
    assert _m0("c0", "--resume", "--config-dir", str(cfgdir)) == R.EXIT_ACCEPTANCE
    assert _m0("c1", "--parent-id", "c0", "--config-dir", str(cfgdir)) == 0
    assert json.loads((run_dir(v4home, "smoke", "c1") / "run.json").read_text())["parent"]["run_id"] == "c0"


def test_lock_contention_and_stale_takeover(v4home):
    assert _m0() == 0
    lock = run_dir(v4home, "smoke", "s0") / ".lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "host": R.socket.gethostname()}))
    assert _m0("s0", "--resume") == R.EXIT_ACCEPTANCE                   # 活进程持锁：拒绝
    p = subprocess.Popen(["true"])
    p.wait()
    lock.write_text(json.dumps({"pid": p.pid, "host": R.socket.gethostname()}))
    assert _m0("s0", "--resume") == 0                                    # 失效锁：--resume 接管并留档
    assert any(x.name.startswith(".lock.stale.") for x in lock.parent.iterdir())


def test_freeze_and_evaluate_not_implemented_yet(v4home, monkeypatch):
    monkeypatch.setattr(R, "FREEZE_IMPL", None)
    monkeypatch.setattr(R, "EVALUATE_IMPL", None)
    assert _m0() == 0
    assert main([*SM, "--run-id", "s0", "--resume", "--freeze"]) == R.EXIT_DEPENDENCY
    assert main([*SM, "--run-id", "s0", "--resume", "--evaluate"]) == R.EXIT_DEPENDENCY


def test_fingerprint_covers_tests_and_protocol(tmp_path):
    repo = tmp_path / "r"
    for rel in ("src/a.py", "tests/t.py", "docs/v4/protocol.md", "configs/v4/base.yaml"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "i"], cwd=repo, check=True)
    f0 = R.source_fingerprint(repo)["source_sha256"]
    for rel in ("tests/t.py", "docs/v4/protocol.md"):
        (repo / rel).write_text("y\n")
        f1 = R.source_fingerprint(repo)["source_sha256"]
        assert f1 != f0
        f0 = f1
