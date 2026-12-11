"""元学习器：IPW 转换结果在 e=0.85 下无偏（朴素 50/50 标签有偏）、DR 伪结果双稳健、交叉拟合不记忆自身样本。"""
from __future__ import annotations

import numpy as np
import pytest

from src.data.synthetic import make_synthetic_criteo
from src.metrics.uplift_metrics import compute_qini_coefficient
from src.models.lgbm_base import LGBMSpec
from src.models.meta_learners import (CrossFitNuisance, DRLearner, XLearner, dr_pseudo_outcome,
                                      ipw_transformed_outcome, stratified_folds)

FAST = LGBMSpec(params={"learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 100}, n_estimators=200,
                early_stopping_rounds=20, seed=42, n_jobs=4)


def _rct(n=400000, p=0.85, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < p).astype(float)
    p0 = 0.05 + 0.02 * (x > 0)
    tau = 0.01 + 0.02 * (x > 1)
    y = (rng.random(n) < p0 + tau * t).astype(float)
    return x, t, y, tau, p0


def test_ipw_transformed_outcome_unbiased_and_naive_label_biased():
    x, t, y, tau, _ = _rct()
    ystar = ipw_transformed_outcome(y, t, np.full(len(y), 0.85))
    se = ystar.std() / np.sqrt(len(y))
    assert ystar.mean() == pytest.approx(tau.mean(), abs=4 * se)
    # 朴素 Z = YT + (1-Y)(1-T)，2·E[Z] - 1 只在 e=0.5 时等于 ATE
    z = y * t + (1 - y) * (1 - t)
    assert abs((2 * z.mean() - 1) - tau.mean()) > 0.5


def test_dr_pseudo_outcome_double_robust():
    x, t, y, tau, p0 = _rct(seed=1)
    e = np.full(len(y), 0.85)
    wrong_mu = np.full(len(y), 0.3)                       # 结果模型完全错误，倾向得分正确 → 仍无偏
    phi = dr_pseudo_outcome(y, t, wrong_mu, wrong_mu, e)
    assert phi.mean() == pytest.approx(tau.mean(), abs=4 * phi.std() / np.sqrt(len(y)))
    phi2 = dr_pseudo_outcome(y, t, p0, p0 + tau, np.full(len(y), 0.6))   # 倾向得分错误，结果模型正确 → 仍无偏
    assert phi2.mean() == pytest.approx(tau.mean(), abs=4 * phi2.std() / np.sqrt(len(y)))


def test_folds_are_stratified_partition():
    rng = np.random.default_rng(2)
    t = (rng.random(10000) < 0.85).astype(int)
    y = (rng.random(10000) < 0.05).astype(int)
    f = stratified_folds(t, y, 5, seed=0)
    assert set(np.unique(f)) == set(range(5))
    for k in range(5):
        assert t[f == k].mean() == pytest.approx(t.mean(), abs=0.01)


def test_cross_fitting_does_not_memorize_own_rows():
    """纯噪声结果 + 极易过拟合的树：样本内预测与 y 高度相关，而 OOF 预测应几乎无关。"""
    rng = np.random.default_rng(3)
    n = 6000
    X = rng.normal(size=(n, 5)).astype(np.float32)
    t = (rng.random(n) < 0.85).astype(float)
    y = rng.normal(size=n)
    overfit = LGBMSpec(params={"learning_rate": 0.3, "num_leaves": 255, "min_child_samples": 2}, n_estimators=300,
                       early_stopping_rounds=1000, seed=0, n_jobs=4)
    Xv = rng.normal(size=(500, 5)).astype(np.float32)
    nu = CrossFitNuisance(overfit, n_folds=5, propensity="constant", task="regression")
    nu.fit(X, t, y, Xv, (rng.random(500) < 0.85).astype(float), rng.normal(size=500))
    tm = t == 1
    insample = np.mean([m.predict(X[tm]) for m in nu.models["mu1"]], axis=0)
    assert np.corrcoef(insample, y[tm])[0, 1] > 0.3                # 平均模型见过这些行 → 记住了噪声
    assert abs(np.corrcoef(nu.oof["mu1"][tm], y[tm])[0, 1]) < 0.05  # OOF 没见过自己 → 与噪声无关


def test_x_and_dr_learners_recover_heterogeneity():
    df = make_synthetic_criteo(40000, seed=4)
    ite = df.attrs["true_ite_visit"]
    X = df[[f"f{i}" for i in range(12)]].to_numpy(np.float32)
    t, y = df["treatment"].to_numpy().astype(float), df["visit"].to_numpy().astype(float)
    tr, va, te = slice(0, 24000), slice(24000, 32000), slice(32000, 40000)
    nu = CrossFitNuisance(FAST, n_folds=3, propensity="lgbm").fit(X[tr], t[tr], y[tr], X[va], t[va], y[va])
    assert 0.8 < nu.info["e_oof_mean"] < 0.9
    for M in (XLearner(FAST), DRLearner(FAST)):
        s = M.fit(X[tr], t[tr], y[tr], X[va], t[va], y[va], nuisance=nu).predict(X[te])
        assert np.corrcoef(s, ite[te])[0, 1] > 0.3
        assert compute_qini_coefficient(y[te], t[te], s) > 0.0
