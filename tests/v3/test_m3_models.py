"""M3 · B4-Tree（概率头 / DR 回归头）、B4-Neural（共享干、只在事实臂算 BCE、共享起点）与简单策略。"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.v3 import baselines as BL
from src.v3 import neural as NN
from src.v3 import pto

LGB = {"num_leaves": 7, "learning_rate": 0.1, "max_rounds": 30, "early_stopping": 5, "min_child_samples": 20}
NEURAL = {"hidden": [16, 8], "activation": "relu", "optimizer": "adamw", "learning_rate": 0.01, "weight_decay": 0.01,
          "batch_size": 128, "pretrain_epochs": 1, "finetune_epochs": 2}


def _toy(n=2000, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    a = rng.integers(0, k, n)
    p = 1 / (1 + np.exp(-(-1 + 0.5 * X[:, 0] + 0.8 * (a == 1) * X[:, 1])))
    return X, a, (rng.random(n) < p).astype(int)


def test_prob_head_scores_relative_to_reference():
    X, a, y = _toy()
    Xv, av, yv = _toy(500, seed=1)
    head = pto.fit_prob_head(X, a, y, Xv, av, yv, k=3, params=LGB, seed=42)
    s = head.scores(Xv)
    assert s.shape == (500, 3) and np.allclose(s[:, 0], 0)
    assert head.info["metric"] == "factual_logloss" and np.isfinite(head.info["valid_metric"])


def test_dr_head_regresses_g():
    X, a, y = _toy()
    Xv, _, _ = _toy(500, seed=1)
    g = np.zeros((len(X), 3))
    g[:, 1] = 0.3 * X[:, 1] + np.random.default_rng(0).normal(0, 0.5, len(X))
    gv = np.zeros((500, 3))
    gv[:, 1] = 0.3 * Xv[:, 1]
    head = pto.fit_dr_head(X, g, Xv, gv, k=3, params=LGB, seed=42)
    s = head.scores(Xv)
    assert np.allclose(s[:, 0], 0) and np.corrcoef(s[:, 1], Xv[:, 1])[0, 1] > 0.5
    assert head.info["metric"] == "pseudo_outcome_mse"


def test_factual_bce_ignores_other_arms():
    logits = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
    A = torch.tensor([0, 1, 2, 1])
    Y = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    NN.factual_bce(logits, A, Y).backward()
    g = logits.grad.numpy()
    mask = np.zeros((4, 3), bool)
    mask[np.arange(4), A.numpy()] = True
    assert (g[~mask] == 0).all() and (g[mask] != 0).all()


def test_batch_order_deterministic_and_covering():
    b1 = NN.batch_order(1000, 128, seed=42, epoch=3)
    b2 = NN.batch_order(1000, 128, seed=42, epoch=3)
    assert all(np.array_equal(x, y) for x, y in zip(b1, b2))
    assert np.array_equal(np.sort(np.concatenate(b1)), np.arange(1000))
    assert not np.array_equal(np.concatenate(b1), np.concatenate(NN.batch_order(1000, 128, seed=42, epoch=4)))


def test_shared_init_roundtrip_and_b4_neural(tmp_path):
    X, a, y = _toy()
    Xv, _, _ = _toy(300, seed=2)
    init = NN.pretrain(X, a, y, k=3, cfg=NEURAL, seed=42, epochs=1)
    p = tmp_path / "shared_init.pt"
    NN.save_init(p, init)
    again = NN.load_init(p)
    m1, m2 = NN.model_from_init(init), NN.model_from_init(again)
    assert np.array_equal(NN.scores(m1, init["std"], Xv), NN.scores(m2, again["std"], Xv))
    model, hist = NN.finetune(init, X, a, y, cfg=NEURAL, seed=42, epochs=2)
    s = NN.scores(model, init["std"], Xv)
    assert s.shape == (300, 3) and np.allclose(s[:, 0], 0) and np.isfinite(s).all()
    assert [h["epoch"] for h in hist] == [1, 2]
    model2, _ = NN.finetune(NN.load_init(p), X, a, y, cfg=NEURAL, seed=42, epochs=2)
    assert np.array_equal(NN.scores(model2, init["std"], Xv), s)          # 同起点同批序 → 逐位相同


def test_uniform_and_segment_scores():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 3000)
    y = (rng.random(3000) < np.where(a == 1, 0.2, 0.1)).astype(int)
    s = BL.uniform_scores(a, y, k=3, n=5)
    assert (s == s[0]).all() and s[0, 0] == 0 and s[0, 1] > s[0, 2] - 0.05
    mens = rng.integers(0, 2, 3000)
    womens = np.where(mens == 0, 1, rng.integers(0, 2, 3000))
    grp = BL.segment_groups(mens, womens)
    assert set(np.unique(grp)) == {0, 1, 2}
    seg = BL.segment_scores(grp, a, y, np.array([0, 1, 2, 3]), k=3)
    glob = BL.uniform_scores(a, y, k=3, n=1)[0]
    assert np.allclose(seg[3], glob)                                   # 空格回退全局臂均值


def test_restriction_keeps_absolute_budget_and_flags():
    mask = np.ones((4, 3), bool)
    r = BL.restrict(mask, [0, 2])
    assert r[:, 1].sum() == 0 and r[:, [0, 2]].all()
    assert BL.single_paid_arm(np.array([0, 2, 2, 0]))
    assert not BL.single_paid_arm(np.array([0, 1, 2, 0]))
    assert not BL.single_paid_arm(np.array([0, 0]))


def test_switch_table_sums_to_total():
    rng = np.random.default_rng(1)
    G = rng.normal(size=(200, 3))
    C = np.tile([0, 12, 6], (200, 1))
    old, new = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    t = BL.switch_table(old, new, C, G, k=3)
    assert t.loc[t["from"] == t["to"], "value_per_1000"].abs().max() == 0
    total = 1000 * (G[np.arange(200), new] - G[np.arange(200), old]).mean()
    assert t["value_per_1000"].sum() == pytest.approx(total)
    assert t["n"].sum() == 200


def test_pilot_replay_lp_respects_cap():
    rng = np.random.default_rng(3)
    n = 6000
    a = rng.integers(0, 3, n)
    grp = rng.integers(0, 3, n)
    y = (rng.random(n) < 0.1 + 0.05 * (a == grp % 3)).astype(int)
    out = BL.pilot_replay(grp, a, y, costs=[0, 2, 1], cap=0.3, seeds=[7, 19], n_folds=5)
    assert set(out["per_seed"]) == {7, 19}
    assert out["max_cap_violation"] <= 1e-9
    assert np.isfinite(out["mean_diff_per_1000"])
