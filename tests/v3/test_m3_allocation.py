"""M3 · 统一硬分配器：手算例、≥40 组小例对账（可行值 ≤ 穷举 = MILP ≤ LP ≤ U）、不变性与边界。"""
from __future__ import annotations

import numpy as np
import pytest

from src.v3 import allocation as AL
from src.v3.errors import AcceptanceError

TOL = 1e-9


def test_hand_example():
    s = np.array([[0, 6, 7], [0, 5, 9]], float)
    C = np.array([[0, 1, 2], [0, 1, 2]])
    r = AL.allocate(s, C, np.ones((2, 3), bool), 2, np.array([1, 2]))
    assert r.status == "FEASIBLE" and r.actions.tolist() == [1, 1] and r.objective == 11
    assert r.cost == 2 and r.upper >= 11 - TOL
    assert AL.solve_enumerate(s, C, np.ones((2, 3), bool), 2)[0] == 11
    assert AL.solve_milp(s, C, np.ones((2, 3), bool), 2)[0] == pytest.approx(11)


def _instance(rng, n, k, with_mask, tie):
    s = rng.integers(-3, 8, (n, k)).astype(float) if tie else rng.normal(size=(n, k))
    C = rng.integers(0, 5, (n, k))
    C[:, 0] = 0
    mask = np.ones((n, k), bool)
    if with_mask:
        mask[:, 1:] = rng.random((n, k - 1)) > 0.3
    return s, C, mask


def test_small_instances_chain():
    rng = np.random.default_rng(2026)
    n_checked = 0
    for t in range(60):
        n, k = int(rng.integers(1, 6)), int(rng.integers(2, 5))
        s, C, mask = _instance(rng, n, k, with_mask=t % 3 == 0, tie=t % 2 == 0)
        cap = int(np.where(mask, C, 0).max(1).sum())
        B = [0, cap, cap // 2, int(rng.integers(0, cap + 1))][t % 4]
        ids = rng.permutation(1000)[:n].astype(np.int64)
        r = AL.allocate(s, C, mask, B, ids)
        enum = AL.solve_enumerate(s, C, mask, B)[0]
        milp = AL.solve_milp(s, C, mask, B)[0]
        lp = AL.solve_lp(s, C, mask, B)
        assert r.status == "FEASIBLE"
        assert r.objective <= enum + TOL
        assert enum == pytest.approx(milp, abs=1e-7)
        assert milp <= lp + 1e-7
        assert lp <= r.upper + 1e-7
        assert r.cost <= B and mask[np.arange(n), r.actions].all()
        n_checked += 1
    assert n_checked >= 40


def test_infeasible_cases():
    s = np.zeros((2, 2))
    C = np.array([[1, 2], [1, 2]])
    r = AL.allocate(s, C, np.ones((2, 2), bool), 1, np.array([1, 2]))
    assert r.status == "INFEASIBLE" and r.actions is None
    mask = np.ones((2, 2), bool)
    mask[1] = False
    r = AL.allocate(s, np.zeros((2, 2), int), mask, 5, np.array([1, 2]))
    assert r.status == "INFEASIBLE"


def test_non_positive_gains_give_all_reference():
    rng = np.random.default_rng(0)
    s = np.zeros((50, 3))
    s[:, 1:] = -rng.random((50, 2))
    C = np.tile([0, 2, 1], (50, 1))
    r = AL.allocate(s, C, np.ones((50, 3), bool), 40, np.arange(50))
    assert (r.actions == 0).all() and r.cost == 0


def test_zero_budget_and_ties_prefer_lower_cost():
    s = np.array([[1.0, 1.0, 1.0]])
    C = np.array([[0, 1, 2]])
    r = AL.allocate(s, C, np.ones((1, 3), bool), 2, np.array([7]))
    assert r.actions.tolist() == [0]
    s = np.array([[0.0, 2.0, 2.0]])
    C = np.array([[0, 2, 1]])
    r = AL.allocate(s, C, np.ones((1, 3), bool), 2, np.array([7]))
    assert r.actions.tolist() == [2]
    r0 = AL.allocate(np.array([[0.0, 5.0]]), np.array([[0, 1]]), np.ones((1, 2), bool), 0, np.array([1]))
    assert r0.actions.tolist() == [0]


def _big(seed=1, n=3000, k=5):
    rng = np.random.default_rng(seed)
    s = rng.normal(0.05, 0.05, (n, k))
    s[:, 0] = 0
    C = np.tile(np.arange(k) * 10, (n, 1))
    return s, C, np.ones((n, k), bool), int(C.max(1).sum() * 30 // 100), rng.permutation(10 ** 6)[:n].astype(np.int64)


def test_reference_shift_row_permutation_and_scaling_invariance():
    s, C, mask, B, ids = _big()
    r = AL.allocate(s, C, mask, B, ids)
    shift = np.random.default_rng(3).normal(size=(len(s), 1))
    assert np.array_equal(AL.allocate(s + shift, C, mask, B, ids).actions, r.actions)
    perm = np.random.default_rng(4).permutation(len(s))
    assert np.array_equal(AL.allocate(s[perm], C[perm], mask[perm], B, ids[perm]).actions, r.actions[perm])
    assert np.array_equal(AL.allocate(s, C * 3, mask, B * 3, ids).actions, r.actions)


def test_large_instance_certificate():
    s, C, mask, B, ids = _big(n=20000)
    r = AL.allocate(s, C, mask, B, ids)
    assert r.status == "FEASIBLE" and r.cost <= B
    assert r.upper >= r.objective - TOL
    assert (r.upper - r.objective) / abs(r.upper) < 1e-3
    lp = AL.solve_lp(s[:400], C[:400], mask[:400], int(C[:400].max(1).sum() * 30 // 100))
    small = AL.allocate(s[:400], C[:400], mask[:400], int(C[:400].max(1).sum() * 30 // 100), ids[:400])
    assert small.objective <= lp + 1e-9 <= small.upper + 1e-6
    # 独立重算
    assert AL.recompute(r.actions, s, C, mask) == (pytest.approx(r.objective), r.cost)
    assert r.optimal_claim in ("CERTIFIED", "HEURISTIC")


def test_lambda_zero_is_certified_when_slack():
    s, C, mask, _, ids = _big(n=500)
    r = AL.allocate(s, C, mask, int(C.max(1).sum()), ids)
    assert r.method == "lambda0" and r.optimal_claim == "CERTIFIED" and r.upper == pytest.approx(r.objective)


def test_rejects_bad_input():
    s, C, mask, B, ids = _big(n=10)
    bad = s.copy()
    bad[0, 1] = np.nan
    with pytest.raises(AcceptanceError):
        AL.allocate(bad, C, mask, B, ids)
    with pytest.raises(AcceptanceError):
        AL.allocate(s, C - 100, mask, B, ids)
    with pytest.raises(AcceptanceError):
        AL.allocate(s, C, mask, B, np.zeros(10, np.int64))
    with pytest.raises(AcceptanceError):
        AL.allocate(s, C.astype(float) + 0.5, mask, B, ids)
