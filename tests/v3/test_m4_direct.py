"""M4 · P1：掩码 softmax、原始–对偶一步、乘子单调性、部署规则、仅修超支、保存重载。"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.v3 import allocation as AL
from src.v3 import direct as P1
from src.v3 import neural as NN
from src.v3.config import load_config
from src.v3.costs import scenario_max_points

CFG = {"hidden": [16, 8], "activation": "relu", "optimizer": "adamw", "learning_rate": 0.01, "weight_decay": 0.01,
       "batch_size": 128, "pretrain_epochs": 1, "finetune_epochs": 2}


def _toy(n=1500, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    a = rng.integers(0, k, n)
    y = (rng.random(n) < 0.2).astype(int)
    g = np.zeros((n, k))
    g[:, 1] = 0.3 * X[:, 0]
    g[:, 2] = -0.3 * X[:, 0] + 0.05
    return X, a, y, g


def test_masked_softmax_rows_and_mask():
    z = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 9.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, True], [True, True, False]])
    p = P1.masked_softmax(z, mask, T=0.5)
    assert torch.allclose(p.sum(1), torch.ones(2, dtype=torch.float64))
    assert p[1, 2] == 0
    assert torch.allclose(p[0], torch.softmax(z[0] / 0.5, 0))


def test_loss_matches_definition():
    p = torch.tensor([[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]], dtype=torch.float64)
    g = torch.tensor([[0.0, 1.0, -1.0], [0.0, 2.0, 0.5]], dtype=torch.float64)
    Cn = torch.tensor([[0.0, 1.0, 0.5], [0.0, 1.0, 0.5]], dtype=torch.float64)
    L, E = P1.p1_loss(p, g, Cn, b_n=0.3, nu=2.0)
    e_ref = np.mean([0.25 + 0.125, 0.3 + 0.25]) - 0.3
    v_ref = np.mean([0.25 - 0.25, 0.6 + 0.25])
    assert float(E) == pytest.approx(e_ref)
    assert float(L) == pytest.approx(-v_ref + 2.0 * e_ref)


def test_nu_update_monotone_and_non_negative():
    assert P1.nu_update(0.0, -0.5, 0.05) == 0.0
    assert P1.nu_update(1.0, 0.2, 0.05) > 1.0
    # 固定网络与初始 ν：同一前向，放宽预算（b 更大）的一步更新不更大
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=1, epochs=1)
    model = NN.model_from_init(init)
    Xt = NN.apply_std(init["std"], X[:256])
    Cn = torch.tensor(np.tile([0, 1.0, 0.5], (256, 1)))
    mask = torch.ones((256, 3), dtype=torch.bool)
    with torch.no_grad():
        p = P1.masked_softmax(model(Xt), mask, T=1.0)
    nus = [P1.nu_update(0.3, float(P1.p1_loss(p, torch.tensor(g[:256]), Cn, b, 0.3)[1]), 0.05) for b in (0.05, 0.2, 0.6)]
    assert nus[0] >= nus[1] >= nus[2] >= 0
    E_small = float(P1.p1_loss(p, torch.tensor(g[:256]), Cn, 0.05, 0.3)[1])
    assert E_small > 0 and nus[0] > 0.3


def test_step_order_descent_then_detached_multiplier():
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=1, epochs=1)
    model = NN.model_from_init(init)
    opt = NN.new_optimizer(model, CFG)
    Xt = NN.apply_std(init["std"], X[:128])
    Cn = torch.tensor(np.tile([0, 1.0, 0.5], (128, 1)))
    mask = torch.ones((128, 3), dtype=torch.bool)
    with torch.no_grad():
        p0 = P1.masked_softmax(model(Xt), mask, 1.0)
        E0 = float(P1.p1_loss(p0, torch.tensor(g[:128]), Cn, 0.1, 0.0)[1])
    nu, info = P1.step(model, opt, Xt, torch.tensor(g[:128]), Cn, mask, b_n=0.1, nu=0.0, T=1.0, eta=0.05)
    assert info["E"] == pytest.approx(E0)                     # ν 用的是本次前向（更新前）的超支
    assert nu == pytest.approx(max(0.0, 0.05 * E0))


def test_train_deploy_reload_and_repair(tmp_path):
    X, a, y, g = _toy()
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=1, epochs=1)
    C = np.tile([0, 12, 6], (len(X), 1))
    mask = np.ones_like(C, bool)
    res = P1.train_p1(init, X, g, C / 12.0, mask, b_n=0.3 * 12 / 12 * 0.3, T=1.0, eta=0.05, cfg=CFG, seed=1, epochs=2)
    assert all(r["nu_after"] >= 0 for r in res["trace"]) and np.isfinite([r["loss"] for r in res["trace"]]).all()
    assert [r["epoch"] for r in res["trace"]][0] == init["pretrain_epochs"]
    s = P1.preference_scores(res["model"], init["std"], X)
    with torch.no_grad():
        z = res["model"](NN.apply_std(init["std"], X)).numpy()
    assert np.allclose(s, z - z[:, [0]])                       # 部署分 = z − z_参照，不扣 νC
    B = int(C.max(1).sum() * 30 // 100)
    r1 = AL.allocate(s, C, mask, B, np.arange(len(X)))
    p = tmp_path / "p1.pt"
    P1.save_model(p, res["model"])
    s2 = P1.preference_scores(P1.load_model(p, init), init["std"], X)
    assert np.array_equal(AL.allocate(s2, C, mask, B, np.arange(len(X))).actions, r1.actions)
    native = P1.native_argmax(s, mask)
    fixed = AL.repair_overspend(s, C, mask, B, np.arange(len(X)), native)
    rows = np.arange(len(X))
    assert C[rows, fixed].sum() <= B
    assert (C[rows, fixed] <= C[rows, native]).all()          # 只降档
    same = AL.repair_overspend(s, C, mask, 10 ** 9, np.arange(len(X)), native)
    assert np.array_equal(same, native)                        # 不超支则原样返回


def test_scenario_max_points():
    hs, sim = load_config("hillstrom"), load_config("semi_synthetic")
    assert scenario_max_points(hs, "S0") == 12 and scenario_max_points(hs, "S1") == 18
    assert scenario_max_points(sim, "S0") == 40 and scenario_max_points(sim, "REV") == 40
