"""V4 提速求解器：对 V3 求解器逐位一致（名单、目标、上界、证书、价格、求值次数、修复率），含并列、近并列、掩码与退化实例。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.v3 import allocation as AL
from src.v3.errors import AcceptanceError
from src.v4 import fast_allocation as FA
from src.v4 import replay_fixtures as F
from src.v4.allocator import verify_list
from src.v4.ledger import score

FIELDS = ("status", "objective", "cost", "budget", "upper", "gap", "rel_gap", "method", "lambda_star", "n_lambda", "repair_rate",
          "optimal_claim", "notes")


def same(s, C, M, B, ids):
    a, b = AL.allocate(s, C, M, B, ids), FA.allocate(s, C, M, B, ids)
    for f in FIELDS:
        assert getattr(a, f) == getattr(b, f), (f, getattr(a, f), getattr(b, f))
    if a.actions is not None:
        assert b.actions.dtype == a.actions.dtype and np.array_equal(a.actions, b.actions)
    return a


def instance(rng, kind, n, k):
    s = rng.normal(0, 0.05, (n, k))
    C = np.array([0, 10, 20, 30, 40, 55, 70])[:k][None, :].repeat(n, 0) * rng.integers(1, 4, (n, 1))
    M = np.ones((n, k), bool)
    if kind == "ties":                                                  # 分数取少数几个值：大量行同时翻转
        s = rng.integers(-2, 4, (n, k)) / 8.0
    elif kind == "constant":                                            # 整批同分同价：全体在同一价格翻转
        s = np.tile(rng.normal(0, 0.05, k), (n, 1))
        C = np.tile(np.array([0, 10, 20, 30, 40, 55, 70])[:k], (n, 1))
    elif kind == "near_ties":                                           # 只差几个末位：逼出舍入造成的翻转
        base = rng.integers(1, 5, (n, 1)) * 0.0125
        s = base * C / 40.0
        s = s + rng.integers(-3, 4, (n, k)) * np.spacing(np.abs(s) + 1e-3)
        s[:, 0] = 0.0
    elif kind == "duplicate_arms":                                      # 两个动作完全相同，只能靠哈希定
        s[:, -1], C[:, -1] = s[:, 1], C[:, 1]
    elif kind == "masked":
        M = rng.random((n, k)) > 0.4
        M[np.arange(n), rng.integers(0, k, n)] = True
    elif kind == "free_and_wild_costs":
        C = rng.integers(0, 5, (n, k)) * rng.choice([0, 1, 7, 10 ** 6], (n, k))
    elif kind == "scale":
        s = s * 10.0 ** rng.integers(-12, 7, (n, 1))
    elif kind == "all_negative":
        s[:, 0], s[:, 1:] = 0.0, -np.abs(s[:, 1:]) - 1e-3
    elif kind == "nonzero_reference":
        C = C + 3
    elif kind == "hair_split" and k >= 3:                               # 成本达千万亿、两动作只差 1 点，分数只差末位：谁更优由舍入决定，
        u = min(25 * 10 ** 14, 2 ** 62 // (6 * n))                           # 随价格反复翻转；区间两端选择相同不代表中间相同
        C = np.array([0, u, u + 1, 2 * u, 3 * u, 4 * u, 5 * u])[:k][None, :].repeat(n, 0)
        s = np.abs(s) * (C > 0)
        s[:, 2] = s[:, 1] + rng.integers(0, 3, n) * np.spacing(s[:, 1])
    elif kind == "varied_costs":                                        # 成本零碎：一轮升级要连续取很多行，前缀跨出临界行
        C = np.sort(rng.integers(1, 400, (n, k)), axis=1)
        C[:, 0] = 0
        s = np.sort(np.abs(s), axis=1) * rng.choice([1.0, 1.0, 0.02], (n, 1))
        s[:, 0] = 0.0
    elif kind == "concave_steps":                                       # 每档多 1 点、收益递减，另有少数大额跳变：余量很大，
        C = np.arange(k)[None, :].repeat(n, 0)                          # 一轮要取成百上千行；分几次取会换掉先后顺序，名单就变了
        s = np.zeros((n, k))
        s[:, 1:] = np.cumsum(-np.sort(-rng.random((n, k - 1)), axis=1), axis=1)
        z = rng.random(n) < 0.05
        C[z] *= rng.integers(5, 3000, (int(z.sum()), 1))
        s[z] = C[z] * rng.uniform(0.3, 0.7, (int(z.sum()), 1))
    return s, C.astype(np.int64), M


KINDS = ("plain", "ties", "constant", "near_ties", "duplicate_arms", "masked", "free_and_wild_costs", "scale", "all_negative",
         "nonzero_reference", "hair_split", "varied_costs", "concave_steps")


@pytest.mark.parametrize("kind", KINDS)
def test_bitwise_equal_to_v3(kind):
    rng = np.random.default_rng([7, KINDS.index(kind)])
    seen = set()
    for t in range(40):
        n, k = int(rng.choice([1, 2, 7, 60, 400, 1500], p=[.1, .15, .2, .25, .2, .1])), int(rng.integers(1, 8))
        s, C, M = instance(rng, kind, n, max(k, 2) if kind != "plain" else k)
        ids = rng.permutation(10 * n)[:n].astype(np.int64)
        lo = int(np.where(M, C, np.iinfo(np.int64).max).min(1).sum())
        hi = int(np.where(M, C, 0).max(1).sum())
        for B in {max(0, lo - 1), lo, lo + (hi - lo) // 20, lo + (hi - lo) // 5, lo + (hi - lo) // 2, hi}:
            seen.add(same(s, C, M, B, ids).method)
    assert "bisection+repair" in seen or kind in ("all_negative", "nonzero_reference")


@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("q", [1, 4, 8, 12, 30, 60])
def test_bitwise_equal_on_large_batches(k, q):
    b = F.batch(42 + q, 60_000, k)
    s = score(b["X"], F.model(42, k))
    r = same(s, b["C"], b["M"], F.cap_for(b["C"], b["M"], q), b["ids"])
    p = np.random.default_rng(q).permutation(b["ids"].size)             # 换行序：每人动作不变
    r2 = FA.allocate(s[p], b["C"][p], b["M"][p], r.budget, b["ids"][p])
    assert np.array_equal(r2.actions, r.actions[p])


def test_rows_with_thin_margin_at_either_end_stay_active():
    """冻结须两端都有余量：动作 1 在一端领先很多、另一端几乎打平时，该行不得冻结；两端都宽裕才冻结。"""
    S = np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.2, 0.5, 0.5]])
    N = np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 1.0]])
    v = FA._View(None, S, N, (N * 10).astype(np.int64), None, np.arange(4))
    one = np.ones(4, np.int64)
    # 区间 [0.4, 0.5]：优势依次为 0.3→0.25（宽裕）、0→-0.05（低端打平）、0.3→0.25、0.1→0.0（高端打平）
    assert v.unsettled(one, one, 0.4, 0.5, 1e-13).tolist() == [1, 3]
    assert v.unsettled(one, np.array([1, 1, 0, 1]), 0.4, 0.5, 1e-13).tolist() == [1, 2, 3]


def test_prefix_is_taken_in_one_round():
    """余量 2、三行：先后各取 1 点（0.5、0.3），而不是同一行连升两档（0.5、0.4）。手算名单 [1, 1, 0]。"""
    big = -9.0
    s = np.array([[0, 0.5, 0.9, big], [0, 0.3, big, big], [0, big, big, 3.0]])
    C = np.array([[0, 1, 2, 5]] * 3)
    r = same(s, C, s > big, 2, np.array([1, 2, 3]))
    assert r.actions.tolist() == [1, 1, 0]


def test_exact_sum_equals_fsum():
    rng = np.random.default_rng(3)
    for x in (np.zeros(0), np.zeros(5), np.array([1e300, 1.0, -1e300]), np.array([0.1] * 10), np.array([5e-324, -5e-324, 2.0]),
              rng.normal(size=200_001), rng.normal(size=70_000) * 10.0 ** rng.integers(-30, 30, 70_000), -np.abs(rng.normal(size=65_537))):
        assert FA.exact_sum(x) == math.fsum(x.tolist())


def test_same_rejections():
    ok = (np.zeros((2, 2)), np.array([[0, 1], [0, 1]]), np.ones((2, 2), bool), 1, np.array([1, 2]))
    bad = [(0, np.array([[0, np.nan], [0, 1]])), (1, np.array([[0, -1], [0, 1]])), (1, np.array([[0, 1.5], [0, 1]])), (3, -1), (3, 1.5),
           (3, True), (4, np.array([1, 1])), (2, np.ones((2, 3), bool)), (4, np.array([1, 2, 3]))]
    for i, v in bad:
        a = list(ok)
        a[i] = v
        for f in (AL.allocate, FA.allocate):
            with pytest.raises(AcceptanceError):
                f(*a)


def test_verify_list_is_exact_for_huge_costs():
    big = 2 ** 62                                                       # 三行相加超出 int64：必须仍按整数精确判超支
    C = np.array([[0, big]] * 3)
    M, ids, a = np.ones((3, 2), bool), np.arange(3), np.ones(3, np.int64)
    assert verify_list(a, C, M, 3 * big, ids, ids) == 3 * big
    with pytest.raises(AcceptanceError, match="超支"):
        verify_list(a, C, M, 3 * big - 1, ids, ids)
