"""预算分配：LP 严格满足总预算与单客约束，最优值 ≥ 贪心；对偶解与 LP 一致；IPW 策略价值无偏。"""
from __future__ import annotations

import numpy as np
import pytest

from src.experiment.ab_design import cuped_summary, sample_size_two_proportions
from src.optimization.budget_allocator import (greedy_allocation, ipw_policy_value, lagrangian_allocation,
                                               pava, policy_matrix, single_arm_frontier, solve_lp_allocation)


def _problem(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    costs = np.array([0.12, 0.06])
    tau = np.column_stack([rng.gamma(1.5, 0.6, n), rng.gamma(1.2, 0.5, n)]) - 0.2
    values = 0.3 * tau - costs[None, :]
    return values, costs


@pytest.mark.parametrize("frac", [0.05, 0.2, 0.5, 1.0])
def test_lp_respects_constraints_and_beats_greedy(frac):
    v, c = _problem()
    budget = frac * len(v) * c.max()
    lp = solve_lp_allocation(v, c, budget)
    gr = greedy_allocation(v, c, budget)
    assert (lp.x >= -1e-9).all() and (lp.x <= 1 + 1e-9).all()
    assert (lp.x.sum(axis=1) <= 1 + 1e-9).all()                        # 单客至多一种策略
    assert (lp.x * c[None, :]).sum() <= budget + 1e-6                   # 总预算
    assert lp.objective >= gr.objective - 1e-9                          # LP 最优 ≥ 贪心
    assert gr.spend <= budget + 1e-9 and (gr.x.sum(axis=1) <= 1).all()


def test_lp_strictly_better_when_cheaper_arm_frees_budget():
    # 两人：A 策略贵但只略好；预算只够 1 个贵的或 2 个便宜的 → LP 选两个便宜的
    v = np.array([[1.0, 0.9], [1.0, 0.9]])
    c = np.array([2.0, 1.0])
    lp = solve_lp_allocation(v, c, budget=2.0)
    gr = greedy_allocation(v, c, budget=2.0)
    assert lp.objective == pytest.approx(1.8)
    assert gr.objective == pytest.approx(1.0)


def test_lagrangian_matches_lp_within_one_user():
    v, c = _problem(n=600, seed=1)
    budget = 0.3 * len(v) * c.max()
    lp = solve_lp_allocation(v, c, budget)
    lg = lagrangian_allocation(v, c, budget)
    assert lg.spend <= budget + 1e-9
    assert lp.objective - lg.objective <= np.abs(v).max() + 1e-9
    assert lg.objective <= lp.objective + 1e-9


def test_no_negative_value_assignments():
    v, c = _problem(n=300, seed=2)
    lp = solve_lp_allocation(v, c, budget=1e9)                         # 预算不约束时只发正收益
    assert lp.x[v.max(axis=1) < 0].sum() == pytest.approx(0, abs=1e-9)


def test_ipw_policy_value_unbiased_on_rct():
    rng = np.random.default_rng(3)
    n = 200000
    arm = rng.integers(0, 3, n)
    true_mean = np.array([1.0, 1.5, 1.2])
    r = true_mean[arm] + rng.normal(0, 1, n)
    always_1 = np.tile([0.0, 1.0, 0.0], (n, 1))
    est = ipw_policy_value(always_1, arm, r, np.full(3, 1 / 3))
    assert est["value"] == pytest.approx(1.5, abs=4 * est["se"])
    pm = policy_matrix(np.array([[0.3, 0.2], [0.0, 0.0]]))
    np.testing.assert_allclose(pm.sum(axis=1), 1.0)


def test_frontier_full_budget_equals_ate():
    rng = np.random.default_rng(4)
    n = 50000
    t = (rng.random(n) < 0.85).astype(int)
    y = (rng.random(n) < 0.04 + 0.01 * t).astype(int)
    fr = single_arm_frontier(y, t, {"rand": rng.random(n)}, [1.0], value=3.0, cost=0.02)
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert fr.iloc[0]["incremental"] == pytest.approx(ate * n)
    assert fr.iloc[0]["roi"] == pytest.approx((3.0 * ate * n - 0.02 * n) / (0.02 * n))


def test_weighted_frontier_unbiased_under_pooled_subexperiments():
    """两个处理比例不同的子实验拼接：未加权前沿高估全量增量，e(X) 加权前沿无偏，且增量 = 触达比例 × 加权组间差。"""
    from src.experiment.ab_design import topk_policy, weighted_uplift

    rng = np.random.default_rng(6)
    n = 400000
    g = (rng.random(n) < 0.3).astype(int)
    e = np.where(g == 1, 0.92, 0.82)
    t = (rng.random(n) < e).astype(float)
    x = rng.normal(size=n)
    tau = 0.01 + 0.03 * (x > 1)
    y = (rng.random(n) < np.where(g == 1, 0.20, 0.03) + tau * t).astype(float)
    score = tau + 0.001 * rng.normal(size=n)
    w = single_arm_frontier(y, t, {"m": score}, [0.3, 1.0], value=3.0, cost=0.02, e=e)
    u = single_arm_frontier(y, t, {"m": score}, [1.0], value=3.0, cost=0.02)
    full_w, full_u = w[w["budget_frac"] == 1.0].iloc[0], u.iloc[0]
    truth_full = tau.sum()
    assert full_w["incremental_ci_low"] <= truth_full <= full_w["incremental_ci_high"]
    assert not (full_u["incremental_ci_low"] <= truth_full <= full_u["incremental_ci_high"])   # 未加权有偏
    r30 = w[w["budget_frac"] == 0.3].iloc[0]
    pi = topk_policy(score, 0.3)
    assert r30["n_targeted"] == pytest.approx(0.3 * n)
    assert r30["incremental"] == pytest.approx(pi.sum() * weighted_uplift(y, t, pi, e))
    assert r30["incremental_ci_low"] <= float((pi * tau).sum()) <= r30["incremental_ci_high"]


def test_pava_monotone():
    out = pava(np.array([0.1, 0.3, 0.2, 0.5, 0.4]), np.ones(5))
    assert np.all(np.diff(out) >= 0)
    np.testing.assert_allclose(out, [0.1, 0.25, 0.25, 0.45, 0.45])


def test_ab_design_formulas():
    n = sample_size_two_proportions(0.05, 0.055)
    assert 30000 < n < 32000                                           # 经典表值约 3.1 万/组
    rng = np.random.default_rng(5)
    x = rng.normal(size=100000)
    y = 0.6 * x + rng.normal(size=100000)
    s = cuped_summary(y, x)
    assert s["variance_reduction"] == pytest.approx(s["rho"] ** 2, abs=1e-3)
