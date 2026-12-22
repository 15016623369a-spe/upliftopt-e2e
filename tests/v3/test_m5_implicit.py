"""M5 · 熵正则预算层：前向相同、松弛一致、活跃正交、手算反例、数值梯度、极端输入、α=0 对账。"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.v3 import implicit as IM
from src.v3 import neural as NN
from src.v3.errors import AcceptanceError

F64 = torch.float64


def _t(x, grad=False):
    return torch.tensor(np.asarray(x, dtype=np.float64), dtype=F64, requires_grad=grad)


def _grad(s_np, C, mask, B, T, g, implicit):
    s = _t(s_np, True)
    out = IM.budget_layer(s, _t(C), torch.as_tensor(mask), B, T, implicit=implicit)
    loss = IM.decision_loss(out["p"], _t(g))
    loss.backward()
    return s.grad.numpy(), out


def test_hand_counterexample():
    s, C, g = [[0.0, 0.0]], [[0.0, 1.0]], [[0.0, 1.0]]
    mask = np.ones((1, 2), bool)
    gi, out = _grad(s, C, mask, 0.25, 1.0, g, True)
    gs, out2 = _grad(s, C, mask, 0.25, 1.0, g, False)
    assert out["status"] == "active"
    assert out["p"].detach().numpy() == pytest.approx(np.array([[0.75, 0.25]]), abs=1e-12)
    assert out["lam0"] == pytest.approx(math.log(3), abs=1e-12)
    assert gi == pytest.approx(np.zeros((1, 2)), abs=1e-12)
    assert gs == pytest.approx(np.array([[0.1875, -0.1875]]), abs=1e-12)


def _problem(rng, n=6, k=3):
    s = rng.normal(0, 1, (n, k))
    C = rng.uniform(0, 1, (n, k))
    C[:, 0] = 0
    g = rng.normal(0, 1, (n, k))
    return s, C, g, np.ones((n, k), bool)


def test_same_forward_both_branches():
    rng = np.random.default_rng(0)
    s, C, g, mask = _problem(rng)
    B = 0.4 * C.max(1).sum() * 0.5
    a = IM.budget_layer(_t(s, True), _t(C), torch.as_tensor(mask), B, 0.5, implicit=True)
    b = IM.budget_layer(_t(s, True), _t(C), torch.as_tensor(mask), B, 0.5, implicit=False)
    assert torch.equal(a["p"], b["p"]) and a["lam0"] == b["lam0"]
    assert float(IM.decision_loss(a["p"], _t(g)).detach()) == float(IM.decision_loss(b["p"], _t(g)).detach())


def test_slack_gradients_identical():
    rng = np.random.default_rng(1)
    s, C, g, mask = _problem(rng)
    B = C.max(1).sum()                                       # 100% 预算：无额外限制
    gi, out = _grad(s, C, mask, B, 0.5, g, True)
    gs, _ = _grad(s, C, mask, B, 0.5, g, False)
    assert out["status"] == "slack" and out["lam0"] == 0.0
    assert np.array_equal(gi, gs)


def test_active_gradient_orthogonal_to_cost_direction():
    rng = np.random.default_rng(2)
    for _ in range(10):
        s, C, g, mask = _problem(rng, n=20, k=4)
        lo = C.min(1).sum()
        B = lo + 0.2 * (C.mean(1).sum() - lo)
        gi, out = _grad(s, C, mask, B, 0.5, g, True)
        assert out["status"] == "active"
        assert abs((C * gi).sum()) <= 1e-10 * (1 + np.abs(C * gi).sum())
        gs, _ = _grad(s, C, mask, B, 0.5, g, False)
        assert abs((C * gs).sum()) > 1e-8                     # StopGrad 一般不正交
        assert abs(float(out["residual"])) <= 1e-6 * max(1, B)


def _numeric(s, C, mask, B, T, g, implicit, eps=1e-5):
    base = IM.budget_layer(_t(s), _t(C), torch.as_tensor(mask), B, T, implicit=False)
    lam_fixed = base["lam0"]
    num = np.zeros_like(s)
    for idx in np.ndindex(*s.shape):
        vals = []
        for d in (eps, -eps):
            sp = s.copy()
            sp[idx] += d
            if implicit:
                o = IM.budget_layer(_t(sp), _t(C), torch.as_tensor(mask), B, T, implicit=False)
                p = o["p"]
            else:
                p = IM.softmax_at(_t(sp), _t(C), torch.as_tensor(mask), lam_fixed, T)
            vals.append(float(IM.decision_loss(p, _t(g))))
        num[idx] = (vals[0] - vals[1]) / (2 * eps)
    return num


@pytest.mark.parametrize("regime", ["active", "slack"])
def test_numeric_gradient_24_points(regime):
    rng = np.random.default_rng({"active": 11, "slack": 12}[regime])
    done = 0
    while done < 24:
        s, C, g, mask = _problem(rng, n=5, k=3)
        T = 0.5
        p0 = IM.softmax_at(_t(s), _t(C), torch.as_tensor(mask), 0.0, T).numpy()
        F0 = (p0 * C).sum()
        lo = C.min(1).sum()
        B = lo + 0.5 * (F0 - lo) if regime == "active" else F0 * 1.3 + 0.1
        if regime == "active" and (F0 - B) < 0.05:           # 远离切换点
            continue
        for implicit in (True, False):
            ana, out = _grad(s, C, mask, B, T, g, implicit)
            assert out["status"] == regime
            num = _numeric(s, C, mask, B, T, g, implicit)
            assert np.all(np.abs(ana - num) <= 1e-6 + 1e-4 * np.abs(num)), (regime, implicit, ana - num)
        done += 1


def test_switching_point_and_continuity():
    rng = np.random.default_rng(5)
    s, C, g, mask = _problem(rng)
    p0 = IM.softmax_at(_t(s), _t(C), torch.as_tensor(mask), 0.0, 0.5).numpy()
    F0 = float((p0 * C).sum())
    at = IM.budget_layer(_t(s), _t(C), torch.as_tensor(mask), F0, 0.5, implicit=True)
    below = IM.budget_layer(_t(s), _t(C), torch.as_tensor(mask), F0 - 1e-9, 0.5, implicit=True)
    assert at["status"] == "slack" and below["status"] == "active"
    assert torch.allclose(at["p"], below["p"], atol=1e-7)


def test_extreme_inputs():
    mask = torch.ones((3, 3), dtype=torch.bool)
    s = _t(np.random.default_rng(0).normal(size=(3, 3)))
    eq = _t(np.full((3, 3), 0.5))
    assert IM.budget_layer(s, eq, mask, 2.0, 0.5)["status"] == "slack"      # 全等成本：λ 无作用
    assert IM.budget_layer(s, eq, mask, 1.5, 0.5)["status"] == "endpoint"
    with pytest.raises(AcceptanceError, match="不可行"):
        IM.budget_layer(s, eq, mask, 1.0, 0.5)
    C = _t([[0, 1, 0.5]] * 3)
    m2 = mask.clone()
    m2[0, 1] = False
    out = IM.budget_layer(s, C, m2, 0.3, 0.5)
    assert float(out["p"][0, 1]) == 0 and torch.allclose(out["p"].sum(1), torch.ones(3, dtype=F64))
    end = IM.budget_layer(s, C, mask, 0.0, 0.5)                               # 最低可行预算
    assert end["status"] == "endpoint" and torch.allclose(end["p"][:, 0], torch.ones(3, dtype=F64))
    big = IM.budget_layer(s * 1e6, C, mask, 0.3, 0.5)
    assert torch.isfinite(big["p"]).all() and abs(float(big["residual"])) <= 1e-6
    try:
        low = IM.budget_layer(_t(np.random.default_rng(1).normal(size=(3, 3)), True), C, mask, 0.3, 1e-6)
        assert torch.isfinite(low["p"]).all()
    except AcceptanceError as e:                                              # 极低温：要么正常，要么明确拒绝
        assert "D" in str(e) or "温度" in str(e)
    bad = s.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(AcceptanceError):
        IM.budget_layer(bad, C, mask, 0.3, 0.5)
    with pytest.raises(AcceptanceError):
        IM.budget_layer(s, C, torch.zeros((3, 3), dtype=torch.bool), 0.3, 0.5)
    with pytest.raises(AcceptanceError):
        IM.budget_layer(s, C, mask, 0.3, 0.0)


CFG = {"hidden": [16, 8], "activation": "relu", "optimizer": "adamw", "learning_rate": 0.01, "weight_decay": 0.01,
       "batch_size": 128, "pretrain_epochs": 1, "finetune_epochs": 2}


def _toy(n=1200, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    a = rng.integers(0, k, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + X[:, 0] * (a == 1))))).astype(int)
    g = np.zeros((n, k))
    g[:, 1] = 0.3 * X[:, 0]
    g[:, 2] = 0.1
    return X, a, y, g


def test_alpha_zero_reproduces_b4_neural():
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=3, epochs=1)
    b4, _ = NN.finetune(init, X, a, y, cfg=CFG, seed=3, epochs=2)
    C = np.tile([0, 1.0, 0.5], (len(X), 1))
    res = IM.train_d1(init, X, a, y, g, C, np.ones_like(C, bool), b_n=0.3, T=0.2, alpha=0.0, implicit=True, cfg=CFG,
                      seed=3, epochs=2)
    s1 = NN.scores(b4, init["std"], X)
    s2 = NN.scores(res["model"], init["std"], X)
    assert np.max(np.abs(s1 - s2)) <= 1e-12
    assert res["trace"] and all(abs(t["residual"]) <= 1e-6 * max(1, t["B"]) for t in res["trace"] if t["status"] == "active")


def test_decision_loss_alone_has_finite_nonzero_gradient():
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=3, epochs=1)
    C = np.tile([0, 1.0, 0.5], (256, 1))
    for implicit in (True, False):
        model = NN.model_from_init(init)
        logits = model(NN.apply_std(init["std"], X[:256]))
        s = IM.prob_diff(logits)
        out = IM.budget_layer(s, _t(C), torch.ones((256, 3), dtype=torch.bool), 0.3 * 256, 0.2, implicit=implicit)
        IM.decision_loss(out["p"], _t(g[:256])).backward()
        gn = sum(float((p.grad ** 2).sum()) for p in model.parameters())
        assert out["status"] == "active" and np.isfinite(gn) and gn > 0
