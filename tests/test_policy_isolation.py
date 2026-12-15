"""策略冻结与 Test 隔离：选择阶段读不到 Test 文件也能完成；扰动 Test 标签后决策哈希、冠军、预算、
协变量与 Hillstrom 参照臂全部不变；冻结前读取 Test 标签被拒绝。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import split_path
from src.policy.evaluation import load_hillstrom_scored, load_scored
from src.policy.registry import PolicyError, require_frozen
from tests.policy_fixture import load_script, make_run

freeze_mod = load_script("02b_select_and_freeze")


def _key(policy: dict) -> tuple:
    d = policy["decisions"]
    return (policy["decision_sha256"], d["model"], d["budget_fraction"], d["cupac"]["covariate"],
            d["hillstrom"]["reference_arm"], tuple(d["calibration"]["values"]))


def test_selection_without_test_files_and_label_perturbation(tmp_path):
    ctx = make_run(tmp_path)
    stash = {}
    for ds in ("criteo", "hillstrom"):                      # 让 Test 标签文件在选择阶段完全不可读
        p = split_path(ctx, ds, "test")
        stash[ds] = pd.read_parquet(p)
        p.unlink()
    first = freeze_mod.select_and_freeze(ctx)

    c = stash["criteo"].copy()                              # 反转 Test 的 visit / conversion
    c["visit"], c["conversion"] = 1 - c["visit"], 1 - c["conversion"]
    c.to_parquet(split_path(ctx, "criteo", "test"), index=False)
    h = stash["hillstrom"].copy()                           # 调换 Hillstrom 两个邮件臂的结果
    m1, m2 = h["arm"] == 1, h["arm"] == 2
    h.loc[m1, "spend"], h.loc[m2, "spend"] = h.loc[m2, "spend"].mean(), h.loc[m1, "spend"].mean() + 100
    h.to_parquet(split_path(ctx, "hillstrom", "test"), index=False)
    second = freeze_mod.select_and_freeze(ctx)
    assert _key(first) == _key(second)
    assert first["run_id"] == second["run_id"]              # Test 标签不进入任何输入指纹


def test_test_labels_locked_until_frozen(tmp_path):
    ctx = make_run(tmp_path)
    with pytest.raises(PolicyError):
        load_scored(ctx, "visit", "test")
    with pytest.raises(PolicyError):
        load_hillstrom_scored(ctx, "test")
    with pytest.raises(PolicyError):
        require_frozen(ctx)                                 # 还没冻结
    freeze_mod.select_and_freeze(ctx)
    pol = require_frozen(ctx)
    assert ctx.run_id == pol["run_id"]
    te = load_scored(ctx, "visit", "test")
    assert {"visit", "treatment", "x_learner", "mu0_hat", "e_hat"} <= set(te.columns)


def test_validation_change_does_change_decisions(tmp_path):
    """对照：改 Policy Valid 的标签会改变输入指纹（新的 run_id），说明上面的“不变”不是因为什么都没读。"""
    ctx = make_run(tmp_path)
    a = freeze_mod.select_and_freeze(ctx)
    p = split_path(ctx, "criteo", "policy_valid")
    d = pd.read_parquet(p)
    d["visit"] = np.random.default_rng(0).permutation(d["visit"].to_numpy())
    d.to_parquet(p, index=False)
    b = freeze_mod.select_and_freeze(ctx)
    assert a["run_id"] != b["run_id"]
