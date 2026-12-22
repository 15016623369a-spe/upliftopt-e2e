"""M1 · 模拟成本与预算：整数点数、A0 恒可行且零成本、按 ID 稳定、分档规则、Bmax 与 B。"""
from __future__ import annotations

import numpy as np
import pytest

from src.v3 import costs as K
from src.v3.config import load_config
from src.v3.errors import AcceptanceError

HS = load_config("hillstrom")
SIM = load_config("semi_synthetic")


@pytest.mark.parametrize("n,tiers,sizes", [(10, 3, [4, 3, 3]), (11, 3, [4, 4, 3]), (9, 3, [3, 3, 3]), (2, 3, [1, 1, 0])])
def test_equal_tiers_remainder_to_low_tiers(n, tiers, sizes):
    t = K.tiers_from_order(np.arange(n), tiers)
    assert np.bincount(t, minlength=tiers).tolist() == sizes


def test_constant_scenarios():
    ids = np.arange(100, 110, dtype=np.int64)
    for name, vec in (("S0", [0, 12, 6]), ("EQ", [0, 12, 12]), ("REV", [0, 6, 12])):
        C, mask = K.cost_matrix(HS, name, ids)
        assert C.dtype == np.int64 and C.shape == (10, 3)
        assert (C == np.array(vec)).all() and mask.all()


def test_hash_tiers_stable_per_id():
    ids = np.arange(3000, dtype=np.int64)
    C, _ = K.cost_matrix(SIM, "S1", ids)
    perm = np.random.default_rng(3).permutation(ids.size)
    C2, _ = K.cost_matrix(SIM, "S1", ids[perm])
    assert np.array_equal(C[perm], C2)                     # 重排输入后每个 ID 的成本不变
    assert (C[:, 0] == 0).all()
    assert sorted(np.unique(C[:, 4]).tolist()) == [20, 40, 60]
    assert np.bincount(np.searchsorted([20, 40, 60], C[:, 4]), minlength=3).tolist() == [1000, 1000, 1000]


def test_proxy_tiers_direction():
    ids = np.arange(300, dtype=np.int64)
    proxy = np.linspace(-1, 1, 300)
    up, _ = K.cost_matrix(HS, "S2", ids, proxy=proxy)
    down, _ = K.cost_matrix(HS, "S3", ids, proxy=proxy)
    assert up[-1, 1] == 18 and up[0, 1] == 6               # 增量越大越贵
    assert down[-1, 1] == 6 and down[0, 1] == 18
    perm = np.random.default_rng(0).permutation(300)
    up2, _ = K.cost_matrix(HS, "S2", ids[perm], proxy=proxy[perm])
    assert np.array_equal(up[perm], up2)
    with pytest.raises(AcceptanceError):
        K.cost_matrix(HS, "S2", ids)


def test_bmax_and_budget():
    C, mask = K.cost_matrix(HS, "S0", np.arange(3200, dtype=np.int64))
    bm = K.bmax(C, mask)
    assert bm == 38400 and K.budget_points(bm, 30) == 11520
    C, mask = K.cost_matrix(HS, "S0", np.arange(12800, dtype=np.int64))
    assert K.budget_points(K.bmax(C, mask), 30) == 46080
    mask[:, 1] = False                                     # 不合法动作不计入 Bmax
    assert K.bmax(C, mask) == 12800 * 6
    assert K.budget_points(7, 30) == 2 and K.budget_points(10, 100) == 10


def test_unknown_scenario():
    with pytest.raises(AcceptanceError):
        K.cost_matrix(HS, "S9", np.arange(3, dtype=np.int64))
