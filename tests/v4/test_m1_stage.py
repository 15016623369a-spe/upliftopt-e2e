"""V4 M1 · smoke 贯通到 M1：生成器独立进程、真值与 Eval 标签封存、勘误、崩溃恢复后产物逐位一致。"""
from __future__ import annotations

import json

import pandas as pd

from src.v4.run import main
from tests.v4.conftest import run_dir, tree_digest

OUTS = ("source.json", "splits.json", "worlds.json", "data_audit.json", "access.jsonl", "errata.md")


def _m1(rid, *extra):
    return main(["--mode", "smoke", "--run-id", rid, "--through", "M1", *extra])


def test_smoke_through_m1(v4home):
    assert _m1("m1") == 0
    d = run_dir(v4home, "smoke", "m1")
    acc = json.loads((d / "acceptance" / "M1.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    for n in OUTS:
        assert (d / n).is_file(), n
    for p in d.glob("data/**/labels/*.parquet"):
        assert p.stem != "eval" and not any(c.startswith("mu_") for c in pd.read_parquet(p).columns)
    for p in d.glob("data/**/features/eval.parquet"):
        assert set(pd.read_parquet(p).columns) == {"row_id", *[f"f{i}" for i in range(12)]}   # Eval 只导出 ID 与 X
    assert list(d.glob("sealed/**/truth/*.parquet")) and list(d.glob("sealed/**/labels/eval.parquet"))
    worlds = json.loads((d / "worlds.json").read_text())
    assert worlds["blocks"]["0"]["worlds"] == ["G1"] and "Gneg" in worlds["definitions"]
    assert main(["--mode", "smoke", "--run-id", "m1", "--check", "M1"]) == 0


def test_generator_crash_recovery_identical(v4home, monkeypatch):
    assert _m1("ok1") == 0
    monkeypatch.setenv("UPLIFT_V4_INJECT_GEN_CRASH", "after_first_block")
    assert _m1("cr1") != 0
    monkeypatch.delenv("UPLIFT_V4_INJECT_GEN_CRASH")
    assert _m1("cr1", "--resume") == 0
    a = run_dir(v4home, "smoke", "ok1")
    b = run_dir(v4home, "smoke", "cr1")
    keep = lambda t: {k: v for k, v in t.items() if k.startswith(("data/", "sealed/")) and k.endswith(".parquet")}  # noqa: E731
    assert keep(tree_digest(a)) == keep(tree_digest(b)) and keep(tree_digest(a))
