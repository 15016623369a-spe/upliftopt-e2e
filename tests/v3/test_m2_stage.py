"""M2 · smoke 贯通：三条线跑到 M2；假 Test 翻转标签不改变任何产物，移走假 Test 仍可训练。"""
from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from src.v3.run import main, sha256_file
from tests.v3.conftest import run_dir

M2_OUTS = ("folds.parquet", "oof.parquet", "nuisance.json", "overlap.csv", "dr_checks.json", "costs_manifest_m2.json")


def _argv(ds, rid):
    return ["--dataset", ds, "--mode", "smoke", "--run-id", rid]


@pytest.mark.parametrize("dataset", ["synthetic", "hillstrom", "semi_synthetic"])
def test_smoke_through_m2(v3home, dataset):
    assert main([*_argv(dataset, "s2"), "--through", "M2"]) == 0
    d = run_dir(v3home, dataset, "smoke", "s2")
    for name in M2_OUTS:
        assert (d / name).is_file(), name
    acc = json.loads((d / "acceptance" / "M2.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    assert list(d.glob("costs/S2/*/*.parquet")) or dataset == "synthetic"
    oof = pd.read_parquet(d / "oof.parquet")
    assert oof.groupby(["world", "outcome"])["row_id"].apply(lambda s: s.is_unique).all()
    assert main([*_argv(dataset, "s2"), "--check", "M2"]) == 0
    for line in (d / "access" / "M2.jsonl").read_text().splitlines():
        assert json.loads(line)["partition"] != "test"


def _m2_hashes(d):
    keep = ["oof.parquet", "folds.parquet", "overlap.csv"]
    keep += [str(p.relative_to(d)) for p in sorted(d.glob("nuisance/**/*.parquet"))]
    keep += [str(p.relative_to(d)) for p in sorted(d.glob("costs/S2/**/*.parquet"))]
    return {k: sha256_file(d / k) for k in keep}


def test_fake_test_labels_do_not_change_outputs(v3home):
    ds = "semi_synthetic"
    assert main([*_argv(ds, "base"), "--through", "M2"]) == 0
    assert main([*_argv(ds, "flip"), "--through", "M1"]) == 0
    flip = run_dir(v3home, ds, "smoke", "flip")
    for p in flip.glob("sealed/*/labels/test.parquet"):
        lab = pd.read_parquet(p)
        lab["y"] = 1 - lab["y"]
        lab.to_parquet(p, index=False)
    # 篡改 M1 证据会被核验拦下；这里只验证 M2 计算本身不读 Test：直接调用阶段函数
    from src.v3 import stage_m2
    from src.v3.run import RunContext, RunLock, load_json
    from src.v3.config import load_config
    cfg = load_config(ds)
    ident = load_json(flip / "run.json")
    with RunLock(flip, ["test"]) as lk:
        ctx = RunContext(cfg, "smoke", "flip", v3home, flip, v3home, None, ["test"], ident, lk, stage="M2")
        stage_m2.run_m2(ctx)
    assert _m2_hashes(flip) == _m2_hashes(run_dir(v3home, ds, "smoke", "base"))
    shutil.rmtree(flip / "sealed")
    for p in ("oof.parquet",):
        (flip / p).unlink()
    with RunLock(flip, ["test"]) as lk:
        ctx = RunContext(cfg, "smoke", "flip", v3home, flip, v3home, None, ["test"], ident, lk, stage="M2")
        stage_m2.run_m2(ctx)
    assert _m2_hashes(flip) == _m2_hashes(run_dir(v3home, ds, "smoke", "base"))
