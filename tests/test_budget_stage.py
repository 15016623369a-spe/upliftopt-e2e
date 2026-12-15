"""05 的 Hillstrom 多臂 LP 阶段在冻结策略之后运行：毛利率等标量不被中间变量覆盖，参照臂来自冻结策略，结果有限。"""
from __future__ import annotations

import numpy as np

from src.policy.registry import require_frozen
from tests.policy_fixture import load_script, make_run

freeze_mod = load_script("02b_select_and_freeze")
m05 = load_script("05_budget_optimization")


def test_hillstrom_lp_stage_keeps_margin_and_frozen_arm(tmp_path):
    ctx = make_run(tmp_path)
    freeze_mod.select_and_freeze(ctx)
    D = require_frozen(ctx)["decisions"]
    summ, tab, sens, _ = m05.run_hillstrom_lp(ctx, D["hillstrom"]["reference_arm"])
    margin = ctx.cfg["budget"]["hillstrom"]["margin"]
    assert isinstance(summ["margin"], float) and summ["margin"] == margin
    assert summ["random_policy_arm"] == D["hillstrom"]["reference_arm"]
    assert np.isfinite(tab["ipw_incremental_profit_per_customer"]).all() and np.isfinite(tab["se"]).all()
    assert set(tab["policy"]) >= {"lp", "greedy", "lagrangian", "random_same_budget", "uniform_random_same_budget"}
    lp = tab[tab["policy"] == "lp"]
    assert (lp["spend"] <= lp["budget"] + 1e-6).all()
