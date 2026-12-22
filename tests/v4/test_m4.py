"""V4 M4 · 多预算训练与一致性项：梯度验收、正则导数、偏差界、恒等式、零触达例、短批 / 行置换 / 一次打分多档解码。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.v3 import neural as NN
from src.v3.implicit import budget_layer, gradient_suite
from src.v4 import losses as LS
from src.v4 import train as TR
from src.v4.metrics import reach_layers
from src.v4.run import main
from tests.v4.conftest import run_dir

CFG = {"hidden": [16, 8], "activation": "relu", "optimizer": "adamw", "learning_rate": 0.01, "weight_decay": 0.01,
       "batch_size": 128, "pretrain_epochs": 1, "finetune_epochs": 1}


def test_v3_layer_gradient_suite_passes():
    assert gradient_suite(0)["all_pass"]


def test_regularizer_derivative_spec_case():
    assert LS.dS_coefficient(S=0.5, H=0.3, alpha=1.0, beta=4.0, epsilon=0.0) == pytest.approx(0.6)
    assert LS.dS_coefficient(S=0.3, H=0.3, alpha=1.0, beta=4.0, epsilon=0.0) == pytest.approx(-1.0)


def test_regularizer_numeric_derivative_away_from_hinge():
    for S, H, beta, eps in ((0.5, 0.3, 4.0, 0.0), (0.4, 0.38, 1.0, 0.0), (0.2, 0.25, 16.0, 0.0), (0.6, 0.3, 0.25, 0.1)):
        h = 1e-5
        num = (LS.gap_term(S + h, H, beta, eps) - LS.gap_term(S - h, H, beta, eps)) / (2 * h)
        assert num == pytest.approx(LS.dS_coefficient(S, H, 1.0, beta, eps), abs=1e-6 + 1e-4 * abs(num))


def test_gap_bound_holds_and_is_zero_for_onehot():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n, k = 40, 5
        g = rng.normal(size=(n, k))
        p = rng.dirichlet(np.ones(k), n)
        h = rng.integers(0, k, n)
        mask = rng.random((n, k)) > 0.2
        mask[:, 0] = True
        mask[np.arange(n), h] = True
        p = np.where(mask, p, 0)
        p /= p.sum(1, keepdims=True)
        S, H = LS.soft_hard_values(p, h, g)
        assert abs(S - H) <= LS.gap_bound(p, h, g, mask) + 1e-12
    onehot = np.eye(k)[h]
    assert LS.gap_bound(onehot, h, g) == 0.0


def test_identity_delta_h():
    rng = np.random.default_rng(1)
    g = rng.normal(size=(30, 3))
    pa, pb = rng.dirichlet(np.ones(3), 30), rng.dirichlet(np.ones(3), 30)
    ha, hb = rng.integers(0, 3, 30), rng.integers(0, 3, 30)
    Sa, Ha = LS.soft_hard_values(pa, ha, g)
    Sb, Hb = LS.soft_hard_values(pb, hb, g)
    assert Ha - Hb == pytest.approx((Sa - Sb) - ((Sa - Ha) - (Sb - Hb)))


def test_zero_reach_with_positive_soft_probability_in_budget_layer():
    n = 500
    s = torch.zeros((n, 2), dtype=torch.float64)
    s[:, 1] = float(np.log(0.3 / 0.7))
    C = torch.tensor(np.tile([0.0, 1.0], (n, 1)))
    out = budget_layer(s, C, torch.ones((n, 2), dtype=torch.bool), 0.5 * n, 1.0, implicit=True)
    assert out["status"] == "slack" and float((1 - out["p"][:, 0]).mean()) == pytest.approx(0.3)
    lay = reach_layers(s.numpy(), np.tile([0, 5], (n, 1)), np.ones((n, 2), bool), B=5 * n // 2, row_id=np.arange(n), T=1.0)
    assert lay["final"]["sends"] == 0


def test_last_short_batch_and_traces():
    rng = np.random.default_rng(2)
    n = 1000                                                             # 1000 = 7×128 + 104：最后一个短批
    X = rng.normal(size=(n, 4))
    a = rng.integers(0, 3, n)
    y = (rng.random(n) < 0.2).astype(int)
    g = np.c_[np.zeros(n), 0.3 * X[:, 0], np.full(n, 0.05)]
    init = NN.pretrain(X, a, y, k=3, cfg=CFG, seed=1, epochs=1)
    C = np.tile([0, 12, 6], (n, 1))
    r = TR.decision_train(init, X, a, y, g, C, np.ones_like(C, bool), np.arange(n), Q=[5, 15, 30, 50], T=0.2, alpha=1.0,
                          beta=4.0, epsilon=0.0, implicit=True, cfg=CFG, batch_size=128, seed=1, epochs=1, d=12)
    tr = pd.DataFrame(r["trace"])
    assert tr["batch"].nunique() == 8 and set(tr["q"]) == {5, 15, 30, 50}
    assert (tr.loc[tr.status == "active", "residual"].abs() <= 1e-6 * tr.loc[tr.status == "active", "B"].clip(lower=1)).all()
    assert {"S", "H", "gap", "triggered", "reverse", "soft_cost", "hard_cost", "lam0", "D", "grad_norm"} <= set(tr.columns)


def test_smoke_through_m4(v4home):
    assert main(["--mode", "smoke", "--run-id", "m4", "--through", "M4"]) == 0
    d = run_dir(v4home, "smoke", "m4")
    acc = json.loads((d / "acceptance" / "M4.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    for n in ("gradcheck.json", "loss_trace.parquet", "gap_by_q.csv", "paired_init.json", "weight_index.json"):
        assert (d / n).is_file(), n
    gq = pd.read_csv(d / "gap_by_q.csv")
    assert {"MB", "MB-Stop", "MB-Gap"} <= set(gq["method"]) and {"S_soft", "H_hard", "gap", "bound"} <= set(gq.columns)
    gc = json.loads((d / "gradcheck.json").read_text())
    assert gc["all_pass"] and gc["reconcile"]["alpha0_vs_b4_neural"] and gc["reconcile"]["single_tier_mb_vs_d1"]
    assert gc["reconcile"]["beta0_vs_mb"]
    assert main(["--mode", "smoke", "--run-id", "m4", "--check", "M4"]) == 0
