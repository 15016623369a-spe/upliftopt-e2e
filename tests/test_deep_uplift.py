"""DragonNet：输出维度与数值有效、靶向正则的梯度流、预处理只用 Train 统计量、在合成异质性数据上恢复排序。"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.synthetic import make_synthetic_criteo
from src.metrics.uplift_metrics import compute_qini_coefficient
from src.models.deep_uplift import DragonNet, DragonNetModule, FeaturePreprocessor, dragonnet_loss

PARAMS = {"hidden": 64, "head_hidden": 32, "dropout": 0.05, "alpha": 1.0, "beta": 1.0, "lr": 3e-3,
          "weight_decay": 1e-4, "batch_size": 512, "max_epochs": 8, "patience": 3, "device": "cpu",
          "clip": (0.05, 0.95), "quantile_clip": (0.005, 0.995)}


def test_forward_shapes_and_finite():
    torch.manual_seed(0)
    net = DragonNetModule(12, 32, 16, 0.0)
    q0, q1, el = net(torch.randn(257, 12))
    assert q0.shape == q1.shape == el.shape == (257,)
    assert all(torch.isfinite(v).all() for v in (q0, q1, el))


def test_targeted_regularization_gradient_flow():
    torch.manual_seed(1)
    net = DragonNetModule(5, 16, 8, 0.0)
    x = torch.randn(400, 5)
    t = (torch.rand(400) < 0.85).float()
    y = (torch.rand(400) < 0.1).float()
    with torch.no_grad():
        net.epsilon.fill_(0.3)
    q0, q1, el = net(x)
    loss, parts = dragonnet_loss(y, t, q0, q1, el, net.epsilon, alpha=1.0, beta=1.0, clip=(0.05, 0.95))
    loss.backward()
    assert net.epsilon.grad is not None and float(net.epsilon.grad.abs()) > 0     # ε 被训练
    assert net.e_head.weight.grad.abs().sum() > 0                                 # 倾向头收到梯度
    assert set(parts) == {"outcome", "propensity", "treg"} and all(np.isfinite(list(parts.values())))
    # β = 0 时 ε 不在计算图里有作用（梯度为 0）
    net.zero_grad()
    q0, q1, el = net(x)
    dragonnet_loss(y, t, q0, q1, el, net.epsilon, 1.0, 0.0, (0.05, 0.95))[0].backward()
    assert net.epsilon.grad is None or float(net.epsilon.grad.abs()) == 0


def test_preprocessor_uses_train_statistics_only():
    rng = np.random.default_rng(2)
    tr = rng.normal(size=(5000, 3)).astype(np.float32)
    te = rng.normal(loc=5.0, size=(1000, 3)).astype(np.float32)
    pp = FeaturePreprocessor().fit(tr)
    out = pp.transform(te)
    hi = (pp.stats["hi"] - pp.stats["mean"]) / pp.stats["std"]
    assert np.all(out <= hi + 1e-5)                         # Test 极值被截在 Train 的 P99.5
    assert abs(pp.transform(tr).mean()) < 0.05


def test_dragonnet_recovers_heterogeneity_on_synthetic():
    df = make_synthetic_criteo(30000, seed=4)
    ite = df.attrs["true_ite_visit"]
    X = df[[f"f{i}" for i in range(12)]].to_numpy(np.float32)
    t, y = df["treatment"].to_numpy().astype(float), df["visit"].to_numpy().astype(float)
    tr, va, te = slice(0, 18000), slice(18000, 24000), slice(24000, 30000)
    m = DragonNet(PARAMS, seed=0).fit(X[tr], t[tr], y[tr], X[va], t[va], y[va])
    tau = m.predict(X[te])
    assert tau.shape == (6000,) and np.isfinite(tau).all()
    assert np.corrcoef(tau, ite[te])[0, 1] > 0.3
    assert compute_qini_coefficient(y[te], t[te], tau) > 0.02
    e = m.predict_propensity(X[te])
    assert 0.75 < e.mean() < 0.95                            # 倾向头学到 85/15
    assert m.info["best_epoch"] >= 1 and m.info["inference"]
