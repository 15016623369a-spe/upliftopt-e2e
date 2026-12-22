"""M0 · 运行骨架：原子写入、运行锁、指纹。"""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from src.v3 import run as R
from src.v3.errors import LockHeld


def test_atomic_write_replaces_and_leaves_no_temp(tmp_path):
    p = tmp_path / "a" / "x.json"
    sha = R.atomic_write_json(p, {"k": 1})
    assert json.loads(p.read_text()) == {"k": 1}
    assert sha == R.sha256_file(p)
    R.atomic_write_json(p, {"k": 2})
    assert json.loads(p.read_text()) == {"k": 2}
    assert [q.name for q in p.parent.iterdir()] == ["x.json"]


def test_atomic_write_failure_keeps_original(tmp_path, monkeypatch):
    p = tmp_path / "x.txt"
    R.atomic_write_text(p, "old")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(R.os, "replace", boom)
    with pytest.raises(OSError):
        R.atomic_write_text(p, "new")
    assert p.read_text() == "old"
    assert [q.name for q in tmp_path.iterdir()] == ["x.txt"]


def test_json_writer_rejects_non_finite(tmp_path):
    with pytest.raises(ValueError):
        R.atomic_write_json(tmp_path / "x.json", {"v": float("nan")})
    assert not (tmp_path / "x.json").exists()


def test_lock_is_exclusive_and_released(tmp_path):
    with R.RunLock(tmp_path, ["cmd"]):
        assert (tmp_path / ".lock").exists()
        with pytest.raises(LockHeld):
            with R.RunLock(tmp_path, ["cmd2"]):
                pass
    assert not (tmp_path / ".lock").exists()


def _dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_stale_lock_needs_takeover(tmp_path):
    (tmp_path / ".lock").write_text(json.dumps({"pid": _dead_pid(), "host": R.socket.gethostname()}))
    with pytest.raises(LockHeld, match="--resume"):
        with R.RunLock(tmp_path, ["cmd"]):
            pass
    with R.RunLock(tmp_path, ["cmd"], takeover_stale=True) as lk:
        assert lk.took_over is not None
    assert not (tmp_path / ".lock").exists()
    assert any(q.name.startswith(".lock.stale.") for q in tmp_path.iterdir())


def test_corrupt_lock_is_not_silently_taken(tmp_path):
    (tmp_path / ".lock").write_text("garbage")
    with pytest.raises(LockHeld):
        with R.RunLock(tmp_path, ["cmd"]):
            pass


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_source_fingerprint_tracks_uncommitted_changes(tmp_path):
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")
    f0 = R.source_fingerprint(repo)
    assert f0["dirty"] is False and f0["commit"]
    (repo / "src" / "a.py").write_text("x = 2\n")
    f1 = R.source_fingerprint(repo)
    assert f1["dirty"] is True and f1["commit"] == f0["commit"]
    assert f1["source_sha256"] != f0["source_sha256"] and f1["diff_sha256"] != f0["diff_sha256"]
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "src" / "b.py").write_text("y = 1\n")                # 未跟踪的新源码也要计入
    f2 = R.source_fingerprint(repo)
    assert f2["dirty"] is True and f2["source_sha256"] != f0["source_sha256"]


def test_environment_fingerprint_is_deterministic():
    a, b = R.environment_fingerprint(), R.environment_fingerprint()
    assert a["sha256"] == b["sha256"]
    assert a["packages"]["numpy"] and a["python"]
    assert "hostname" not in json.dumps(a)


def test_out_home_respects_override(v3home):
    assert R.out_home() == v3home
    os.environ.pop("UPLIFT_V3_HOME")
    assert R.out_home() == R.REPO_ROOT
