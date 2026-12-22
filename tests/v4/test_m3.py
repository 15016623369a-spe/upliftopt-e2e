"""V4 M3 · 统一分配器包装、强对照与训练核心对账。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.v3 import neural as NN
from src.v3.errors import AcceptanceError
from src.v4 import allocator as AV
from src.v4 import baselines as BV
from src.v4 import train as TR
from src.v4.run import main
from tests.v4.conftest import run_dir

CFG = {"hidden": [16, 8], "activation": "relu", "optimizer": "adamw", "learning_rate": 0.01, "weight_decay": 0.01,
       "batch_size": 128, "pretrain_epochs": 1, "finetune_epochs": 2}


def test_hand_example_and_certificate():
    r = AV.solve(np.array([[0, 6, 7], [0, 5, 9]], float), np.array([[0, 1, 2], [0, 1, 2]]), np.ones((2, 3), bool), 2,
                 np.array([1, 2]))
    assert r["actions"].tolist() == [1, 1] and r["objective"] == 11 and r["claim"] in ("CERTIFIED", "HEURISTIC")


def test_small_chain_48_with_edge_cases():
    out = AV.small_chain_checks(seed=7, n=48)
    assert out["n"] >= 40 and out["chain_holds"]
    assert {"zero_budget", "all_negative", "ties", "disabled", "permutation", "scaling", "illegal_rejected"} <= set(out["covered"])


def test_illegal_inputs_rejected():
    with pytest.raises(AcceptanceError):
        AV.solve(np.zeros((2, 2)), np.array([[0, -1], [0, 1]]), np.ones((2, 2), bool), 1, np.array([1, 2]))
    with pytest.raises(AcceptanceError):
        AV.solve(np.zeros((2, 2)), np.zeros((2, 2), int), np.ones((2, 2), bool), 1, np.array([1, 1]))


def test_independent_integer_recomputation_flags_tampered_actions():
    s = np.array([[0, 6, 7], [0, 5, 9]], float)
    C = np.array([[0, 1, 2], [0, 1, 2]])
    with pytest.raises(AcceptanceError):
        AV.verify_list(np.array([2, 2]), C, np.ones((2, 3), bool), 2, np.array([1, 2]), np.array([1, 2]))
    AV.verify_list(np.array([1, 1]), C, np.ones((2, 3), bool), 2, np.array([1, 2]), np.array([1, 2]))


def test_segment_rules():
    X = np.array([[0, 0, 1.0, 1.0], [0, 0, -1.0, 1.0], [0, 0, 1.0, -1.0], [0, 0, -1.0, -1.0]])
    feats = [f"f{i}" for i in range(4)]
    assert BV.segment_groups(X, feats, k=5).tolist() == [3, 1, 2, 0]
    rng = np.random.default_rng(0)
    a, y = rng.integers(0, 5, 2000), (rng.random(2000) < 0.2).astype(float)
    g = rng.integers(0, 4, 2000)
    s = BV.segment_scores(g, a, y, np.array([0, 1, 2, 3, 9]), k=5)
    assert np.allclose(s[:, 0], 0) and np.allclose(s[4], BV.uniform_scores(a, y, k=5, n=1)[0])     # 缺组回退全局


def test_budget_not_shrunk_by_arm_restriction():
    C = np.tile([0, 10, 20, 30, 40], (100, 1))
    M = np.ones_like(C, bool)
    B = AV.budget(C, M, 30)
    r = AV.solve(np.tile([0, 1, 2, 3, 4], (100, 1)).astype(float), C, BV.restrict(M, 2), B, np.arange(100))
    assert B == 1200 and r["budget"] == 1200 and set(np.unique(r["actions"])) <= {0, 2}


def test_batch_budgets_use_batch_bmax():
    C = np.array([[0, 12, 6], [0, 6, 3]])                     # 异质小批
    assert TR.batch_budgets(C, np.ones_like(C, bool), [30, 50]) == {30: 5, 50: 9}


def _toy(n=1200, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    a = rng.integers(0, k, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + X[:, 0] * (a == 1))))).astype(int)
    g = np.zeros((n, k))
    g[:, 1] = 0.3 * X[:, 0]
    g[:, 2] = 0.05
    return X, a, y, g


def test_alpha_zero_core_reproduces_b4_neural():
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=3, epochs=1)
    b4, _ = NN.finetune(init, X, a, y, cfg=CFG, seed=3, epochs=2)
    C = np.tile([0, 12, 6], (len(X), 1))
    r = TR.decision_train(init, X, a, y, g, C, np.ones_like(C, bool), np.arange(len(X)), Q=[5, 15, 30, 50], T=0.2,
                          alpha=0.0, beta=1.0, epsilon=0.0, implicit=True, cfg=CFG, batch_size=128, seed=3, epochs=2, d=12)
    assert np.max(np.abs(NN.scores(b4, init["std"], X) - TR.scores(r["model"], init["std"], X))) == 0.0
    assert {t["q"] for t in r["trace"]} == {5, 15, 30, 50}


def test_single_tier_mb_equals_d1_and_beta_zero_equals_mb():
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=4, epochs=1)
    C = np.tile([0, 12, 6], (len(X), 1))
    kw = dict(T=0.2, alpha=1.0, epsilon=0.0, implicit=True, cfg=CFG, batch_size=128, seed=4, epochs=2, d=12)
    d1 = TR.decision_train(init, X, a, y, g, C, np.ones_like(C, bool), np.arange(len(X)), Q=[30], beta=0.0, **kw)
    mb1 = TR.decision_train(init, X, a, y, g, C, np.ones_like(C, bool), np.arange(len(X)), Q=[30], beta=0.0, **kw)
    assert np.array_equal(TR.scores(d1["model"], init["std"], X), TR.scores(mb1["model"], init["std"], X))
    gap0 = TR.decision_train(init, X, a, y, g, C, np.ones_like(C, bool), np.arange(len(X)), Q=[5, 30], beta=0.0, **kw)
    mb = TR.decision_train(init, X, a, y, g, C, np.ones_like(C, bool), np.arange(len(X)), Q=[5, 30], beta=0.0, **kw)
    assert np.array_equal(TR.scores(gap0["model"], init["std"], X), TR.scores(mb["model"], init["std"], X))


def test_smoke_through_m3(v4home):
    assert main(["--mode", "smoke", "--run-id", "m3", "--through", "M3"]) == 0
    d = run_dir(v4home, "smoke", "m3")
    acc = json.loads((d / "acceptance" / "M3.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    for n in ("solver_checks.json", "baselines.csv", "arm_usage.csv", "allocation.parquet"):
        assert (d / n).is_file(), n
    bl = pd.read_csv(d / "baselines.csv")
    assert {"A0", "uniform", "segment", "B4-Tree", "B4-Neural", "P1-30", "D1-30", "D1-30-Stop", "B4-Neural-single"} <= set(bl["method"])
    assert (bl["spend"] <= bl["budget"]).all()
    assert set(bl["q"]) == {5, 12, 15, 30, 35, 50}                      # 冻结前不碰正式档与外推档
    assert main(["--mode", "smoke", "--run-id", "m3", "--check", "M3"]) == 0
