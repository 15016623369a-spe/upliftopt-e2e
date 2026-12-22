"""M7 · 统计推断与真值评分：p 值公式、Holm、配对 Bootstrap（重算 B 与名单）、遗憾界与 G0 零差。"""
from __future__ import annotations

import numpy as np
import pytest

from src.v3 import bootstrap as BS
from src.v3 import oracle as OR
from src.v3.errors import AcceptanceError


def test_p_value_formula():
    d = 2.0
    draws = np.array([1.0, 2.5, 4.5, 3.0, -0.5])                 # |d*−d| = 1, .5, 2.5, 1, 2.5 → ≥2：两个
    assert BS.p_value(d, draws) == pytest.approx((1 + 2) / (5 + 1))


def test_holm_step_down():
    adj = BS.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert BS.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def _toy(n=800, k=3, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.normal(0.1, 0.3, (n, k))
    G[:, 1] += 0.05
    C = np.tile([0, 12, 6], (n, 1))
    s = {"good": np.c_[np.zeros(n), G[:, 1] - G[:, 0], G[:, 2] - G[:, 0]],
         "rand": rng.normal(size=(n, k))}
    s["rand"][:, 0] = 0
    return G, C, np.ones((n, k), bool), np.arange(1000, 1000 + n, dtype=np.int64), s


def test_paired_bootstrap_recomputes_budget_and_lists():
    G, C, M, ids, s = _toy()
    out = BS.paired_bootstrap(G, s, C, M, ids, q=30, contrasts=[("good", "rand")], reps=60, seed=42)
    c = out["contrasts"]["good-rand"]
    assert c["ci_low"] <= c["point"] <= c["ci_high"] and c["point"] > 0
    assert out["reps_done"] == 60 and out["failed_rounds"] == []
    again = BS.paired_bootstrap(G, s, C, M, ids, q=30, contrasts=[("good", "rand")], reps=60, seed=42)
    assert again["contrasts"]["good-rand"]["draws_sha256"] == c["draws_sha256"]
    assert out["budget_rule"].startswith("每轮重算")


def test_bootstrap_failure_is_not_dropped(monkeypatch):
    G, C, M, ids, s = _toy(n=50)
    real = BS.AL.allocate
    calls = {"n": 0}

    def flaky(*a, **k):                                            # 第 3 轮（原样本之后第 7 次调用）注入失败
        calls["n"] += 1
        if calls["n"] == 9:
            return BS.AL.AllocResult("INFEASIBLE", None, notes=["注入"])
        return real(*a, **k)

    monkeypatch.setattr(BS.AL, "allocate", flaky)
    with pytest.raises(AcceptanceError, match="第 3 轮"):
        BS.paired_bootstrap(G, s, C, M, ids, q=30, contrasts=[("good", "rand")], reps=5, seed=1)


def test_oracle_regret_bounds_and_zero_world():
    rng = np.random.default_rng(3)
    n = 300
    mu = rng.uniform(0.05, 0.3, (n, 3))
    C = np.tile([0, 12, 6], (n, 1))
    M = np.ones((n, 3), bool)
    ids = np.arange(n, dtype=np.int64)
    scores = mu - mu[:, [0]] + rng.normal(0, 0.05, (n, 3))
    r = OR.oracle_unit(mu, scores, mu.copy(), C, M, ids, q=30, small_batches=5, batch_rows=12, seed=0)
    assert 0 <= r["regret_low_per_1000"] <= r["regret_high_per_1000"]
    assert r["exact_small_regret_per_1000"] >= -1e-9
    flat = np.repeat(rng.uniform(0.05, 0.3, (n, 1)), 3, axis=1)        # G0：各臂真值相同
    z = OR.oracle_unit(flat, scores, flat.copy(), C, M, ids, q=30, small_batches=3, batch_rows=10, seed=0)
    assert abs(z["regret_high_per_1000"]) < 1e-9 and abs(z["true_minus_reference_per_1000"]) < 1e-12


def test_oracle_rejects_upper_below_value():
    with pytest.raises(AcceptanceError, match="U<V"):
        OR.check_bounds(V=10.0, L=9.0, U=9.5)
