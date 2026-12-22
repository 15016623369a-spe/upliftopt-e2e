"""M2 · 公共离线评价器：DR 伪结果、策略价值、配对差、DM / IPW、重叠诊断。"""
from __future__ import annotations

import numpy as np
import pytest

from src.v3 import dr
from src.v3.errors import AcceptanceError

A = np.array([0, 1, 2])
Y = np.array([1, 0, 1])
E = np.full((3, 3), [0.5, 0.25, 0.25])
M = np.array([[0.1, 0.2, 0.4], [0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
OLD = dr.onehot(np.array([0, 1, 1]), 3)
NEW = dr.onehot(np.array([1, 0, 2]), 3)


def test_hand_example():
    G = dr.gamma(M, A, Y, E)
    assert np.allclose(G, [[1.9, 0.2, 0.4], [0.1, -0.9, 0.5], [0.2, 0.4, 2.2]], atol=1e-12)
    rows = (NEW * G).sum(1) - (OLD * G).sum(1)
    assert np.allclose(rows, [-1.7, 1.0, 1.8], atol=1e-12)
    assert abs(dr.delta_per_1000(NEW, OLD, G) / 1000 - 11 / 30) < 1e-12
    assert G.max() > 1 and G.min() < 0                  # Γ 可以超出 [0, 1]


def test_g_is_relative_to_reference():
    G = dr.gamma(M, A, Y, E)
    g = dr.g_matrix(G)
    assert np.allclose(g[:, 0], 0) and np.allclose(g[:, 1], G[:, 1] - G[:, 0])


def test_self_zero_swap_sign_and_reencoding():
    rng = np.random.default_rng(0)
    n, k = 500, 4
    m = rng.uniform(0.05, 0.6, (n, k))
    a = rng.integers(0, k, n)
    y = (rng.random(n) < 0.3).astype(int)
    e = np.full((n, k), 1 / k)
    G = dr.gamma(m, a, y, e)
    P = dr.onehot(rng.integers(0, k, n), k)
    Q = rng.dirichlet(np.ones(k), n)
    assert dr.delta_per_1000(P, P, G) == 0
    assert dr.delta_per_1000(P, Q, G) == pytest.approx(-dr.delta_per_1000(Q, P, G), abs=1e-12)
    perm = np.array([2, 0, 3, 1])                       # 新编码 j 对应旧动作 perm[j]
    inv = np.argsort(perm)
    G2 = dr.gamma(m[:, perm], inv[a], y, e[:, perm])
    assert dr.policy_value(P[:, perm], G2) == pytest.approx(dr.policy_value(P, G), abs=1e-12)


def test_dm_ipw_dr_estimates():
    est = dr.estimates(NEW, M, A, Y, E)
    assert est["dm"] == pytest.approx(np.mean([0.2, 0.1, 0.6]))
    assert est["ipw"] == pytest.approx(np.mean([0, 0, 1 / 0.25]))
    G = dr.gamma(M, A, Y, E)
    assert est["dr"] == pytest.approx(dr.policy_value(NEW, G))


def test_diagnostics_matches_and_ess():
    d = dr.diagnostics(NEW, A, Y, E)
    assert d["matches"] == 1 and d["match_positives"] == 1
    w = np.array([0, 0, 4.0])
    assert d["ess"] == pytest.approx(w.sum() ** 2 / (w ** 2).sum())
    assert d["arm_n"] == [1, 1, 1] and d["estimable"]
    none = dr.diagnostics(dr.onehot(np.array([2, 2, 0]), 3), A, Y, E)
    assert none["matches"] == 0 and not none["estimable"] and none["ess"] is None


def test_mask_without_support_and_masked_zero_propensity():
    e = E.copy()
    e[:, 2] = 0
    e[:, 0] = 0.75
    with pytest.raises(AcceptanceError, match="支持"):
        dr.gamma(M, np.array([0, 1, 1]), Y, e)
    mask = np.ones((3, 3), bool)
    mask[:, 2] = False
    G = dr.gamma(M, np.array([0, 1, 1]), Y, e, mask=mask)
    assert np.isfinite(G).all() and (G[:, 2] == 0).all()


def test_policy_must_respect_mask_and_rows():
    mask = np.ones((3, 3), bool)
    mask[0, 1] = False
    G = dr.gamma(M, A, Y, E, mask=mask)
    with pytest.raises(AcceptanceError):
        dr.policy_value(NEW, G, mask=mask)
    with pytest.raises(AcceptanceError):
        dr.policy_value(NEW * 0.5, G)


@pytest.mark.parametrize("bad", ["m", "y", "e"])
def test_non_finite_rejected(bad):
    m, y, e = M.copy(), Y.astype(float), E.copy()
    {"m": m, "y": y, "e": e}[bad].flat[0] = np.nan
    with pytest.raises(AcceptanceError):
        dr.gamma(m, A, y, e)
