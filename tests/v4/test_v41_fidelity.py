"""V4.1 探索：保真度定温度的性质；α=0 退化为 B4-Neural；仿真与 V4 的种子无关。"""
from __future__ import annotations

import numpy as np
import pytest

from src.v3 import neural as NN
from src.v4 import fast_allocation as FA
from src.v41 import fidelity as FD
from experiments.v41_fidelity_dev import gap_closed, simulate, verdict

CFG = {"hidden": [16], "activation": "relu", "optimizer": "adamw", "learning_rate": 0.003, "weight_decay": 0.01, "batch_size": 256,
       "pretrain_epochs": 1, "finetune_epochs": 2}
COST = np.array([0, 10, 20, 30, 40])


def _data(n=1024, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12))
    A = rng.integers(0, 5, n)
    return X, A, (rng.random(n) < 0.2).astype(float), rng.normal(0, 0.1, (n, 5)), np.tile(COST, (n, 1)), np.arange(n)


@pytest.mark.parametrize("q", [5, 15, 30])
def test_calibrated_temperature_hits_target(q):
    rng = np.random.default_rng(q)
    s = rng.normal(0, 0.04, (3000, 5))
    s[:, 0] = 0
    C, ids = np.tile(COST, (3000, 1)), np.arange(3000)
    B = 40 * 3000 * q // 100
    T = FD.calibrate(s, C, ids, B, 40.0, 0.95)
    hard = s[ids, FA.allocate(s, C, np.ones(C.shape, bool), B, ids).actions].sum()
    r = [FD.fidelity(s, C, B, 40.0, t, hard) for t in (T, T * 1.02, 0.2)]
    assert r[0] >= 0.95 > r[1] and r[2] < 0.6                            # 刚好达标；T=0.2 时远不达标
    T10 = FD.calibrate(10 * s, C, ids, B, 40.0, 0.95)                    # 分数放大 10 倍，温度同比放大
    assert T10 == pytest.approx(10 * T, rel=0.01)


def test_alpha_zero_equals_b4_and_alpha_matters():
    X, A, Y, g, C, ids = _data()
    init = NN.pretrain(X, A, Y, k=5, cfg=CFG, seed=3, epochs=1)
    b4, _ = NN.finetune(init, X, A, Y, cfg=CFG, seed=3, epochs=2)
    kw = dict(Q=[5, 30], cfg=CFG, seed=3, d=40.0)
    same = FD.train(init, X, A, Y, g, C, ids, alpha=0.0, T=0.2, **kw)["model"]
    assert np.array_equal(NN.scores(b4, init["std"], X), NN.scores(same, init["std"], X))
    out = FD.train(init, X, A, Y, g, C, ids, alpha=1.0, target=0.95, **kw)
    assert not np.array_equal(NN.scores(b4, init["std"], X), NN.scores(out["model"], init["std"], X))
    assert len(out["temps"]) == 4 and all(FD.T_MIN <= t["T"] <= FD.T_MAX for t in out["temps"])
    with pytest.raises(ValueError):
        FD.train(init, X, A, Y, g, C, ids, alpha=1.0, T=0.1, target=0.95, **kw)


def test_simulation_is_fresh_and_reproducible():
    z = np.random.default_rng(0).normal(size=(4000, 12)).clip(-3, 3)
    a, b, c = simulate(z, "G3", 1, 0), simulate(z, "G3", 1, 0), simulate(z, "G3", 1, 1)
    assert np.array_equal(a["y"], b["y"]) and not np.array_equal(a["y"], c["y"]) and np.array_equal(a["mu"], c["mu"])
    assert np.bincount(a["a"], minlength=5)[0] > 2000                    # G3 弱支持：A0 约 60%
    assert abs(a["y"].mean() - a["mu"][np.arange(4000), a["a"]].mean()) < 0.02


def test_gap_closed_and_verdict():
    assert gap_closed(2.0, 1.0, 5.0) == 0.25 and gap_closed(0.5, 1.0, 5.0) < 0
    ok = {"mean": 0.2, "ci": [0.1, 0.3]}
    weak = {"mean": 0.05, "ci": [-0.1, 0.2]}
    assert verdict(ok, 4, ok, 0.0)["code"] == "GO"
    assert verdict(ok, 4, weak, 0.0)["code"] == "DECISION_ONLY"
    for args in ((weak, 4, ok, 0.0), (ok, 2, ok, 0.0), (ok, 4, ok, -0.06), ({"mean": 0.09, "ci": [0.01, 0.2]}, 4, ok, 0.0)):
        assert verdict(*args)["code"] == "STOP"
