"""离散预算分配的最优性：两用户反例、随机小问题上 可行解 ≤ 枚举最优 ≤ 对偶上界，以及零预算、无正收益、
相同成本、极端成本比、并列与“放不下就跳过”的补齐语义。"""
from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from src.optimization.certificate import (best_certificate, brute_force_optimum, local_swap_improve, milp_optimum,
                                          net_certificate, upper_bound)
from src.optimization.pacing import dual_threshold_allocation, fill_in_order


def test_two_user_counterexample():
    v, c, budget = np.array([0.050, 0.069]), np.array([0.020, 0.030]), 0.030
    d = dual_threshold_allocation(v, c, budget)
    assert np.array_equal(d.x, [1, 0])                       # 阈值法按 v/c 先选 A，装不下 B
    cert = net_certificate(v, c, d.x, budget, lam=1.3)
    opt = max(np.dot(x, v - c) for x in product([0, 1], repeat=2) if np.dot(x, c) <= budget)
    assert np.isclose(cert["lower"], 0.030) and np.isclose(opt, 0.039) and np.isclose(cert["upper"], 0.043)
    assert cert["lower"] <= opt <= cert["upper"]
    imp = local_swap_improve(v, c, d.x, budget)
    assert np.array_equal(imp.x, [0, 1]) and np.isclose(imp.gain, 0.009)    # 单点替换找到 B
    assert np.isclose(milp_optimum(v, c, budget)["objective"], 0.039)


@pytest.mark.parametrize("seed", range(40))
def test_random_small_problems_bounds(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 14))
    c = rng.choice([0.01, 0.015, 0.02, 0.03, 0.07], n)
    v = c * rng.uniform(0.3, 3.0, n)
    budget = float(rng.uniform(0.0, c.sum()))
    d = dual_threshold_allocation(v, c, budget)
    assert d.spend <= budget + 1e-12
    opt, _ = brute_force_optimum(v, c, budget)
    cert = best_certificate(v, c, d.x, budget, [d.lam, d.lam_lo])
    assert cert["lower"] <= opt + 1e-12 <= cert["upper"] + 2e-12
    imp = local_swap_improve(v, c, d.x, budget)
    lower2 = float(imp.x @ (v - c))
    assert cert["lower"] - 1e-12 <= lower2 <= opt + 1e-12 and imp.x @ c <= budget + 1e-12


def test_equal_costs_threshold_is_optimal_and_edge_cases():
    rng = np.random.default_rng(1)
    c = np.full(12, 0.02)
    v = rng.uniform(0, 0.06, 12)
    for budget in (0.0, 0.05, 0.1, 1.0):
        d = dual_threshold_allocation(v, c, budget)
        assert np.isclose(d.x @ (v - c), brute_force_optimum(v, c, budget)[0])   # 同成本时按价值装入即最优
    d0 = dual_threshold_allocation(v, c, 0.0)
    assert d0.x.sum() == 0 and d0.spend == 0
    neg = dual_threshold_allocation(v * 0.1, c, 1.0)         # 正收益为空
    cert = net_certificate(v * 0.1, c, neg.x, 1.0, 0.0)
    assert neg.x.sum() == 0 and cert["upper"] == 0 and cert["no_positive_opportunity"]
    v2, c2 = np.array([1.0, 0.03]), np.array([0.5, 0.001])   # 极端成本比
    assert brute_force_optimum(v2, c2, 0.5)[0] == pytest.approx(0.5)
    d2 = dual_threshold_allocation(v2, c2, 0.5)
    assert d2.spend <= 0.5 and best_certificate(v2, c2, d2.x, 0.5, [d2.lam, d2.lam_lo])["upper"] >= 0.5 - 1e-12


def test_fill_skips_unaffordable_and_keeps_cheaper():
    c = np.array([0.02, 0.03, 0.01, 0.01, 0.03])
    sel, rem, _ = fill_in_order(np.arange(5), c, 0.045)
    assert sorted(sel.tolist()) == [0, 2, 3] and rem == pytest.approx(0.005)   # 0.03 放不下被跳过，后面 0.01 仍装入
    seq, r = [], 0.045
    for i in range(5):                                       # 逐个判断的参照实现
        if c[i] <= r + 1e-15:
            seq.append(i)
            r -= c[i]
    assert sorted(seq) == sorted(sel.tolist())


def test_certificate_rejects_invalid_inputs():
    v, c = np.array([0.05, 0.07]), np.array([0.02, 0.03])
    with pytest.raises(ValueError):
        net_certificate(v, c, [1, 1], 0.03, 1.0)              # 超预算
    with pytest.raises(ValueError):
        net_certificate(v, c, [0.5, 0], 0.03, 1.0)            # 非整数解
    with pytest.raises(ValueError):
        upper_bound(v, c, 0.03, -1.0)
    with pytest.raises(ValueError):
        net_certificate(v, np.array([0.0, 0.03]), [0, 0], 0.03, 1.0)
