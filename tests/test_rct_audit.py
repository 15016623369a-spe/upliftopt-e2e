"""RCT 审计：Wald LATE 恢复已知的依从者效应、SRM 能检出比例失衡、SMD 与依从者分解恒等式。"""
from __future__ import annotations

import numpy as np
import pytest

from src.causal.rct_audit import complier_baseline, diff_in_means, naive_as_treated, smd, srm_test, wald_late
from src.data.loader import stratified_sample
from src.data.synthetic import make_synthetic_criteo


def _one_sided(n=400000, seed=0):
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < 0.85).astype(int)
    complier = rng.random(n) < 0.2 + 0.3 * (rng.random(n) < 0.5)      # 依从者占比约 35%
    d = (complier & (t == 1)).astype(int)
    base = np.where(complier, 0.12, 0.03)                              # 依从者本身访问倾向更高（选择偏差来源）
    effect = 0.10
    y = (rng.random(n) < base + effect * d).astype(int)
    return y, t, d, effect, complier


def test_wald_late_recovers_complier_effect():
    y, t, d, effect, _ = _one_sided()
    res = wald_late(y, t, d)
    assert res["late"] == pytest.approx(effect, abs=4 * res["se"])
    assert res["itt"] == pytest.approx(res["late"] * res["compliance_rate"], rel=1e-10)
    assert res["exposure_rate_c"] == 0.0


def test_naive_exposed_comparison_is_biased_upward():
    y, t, d, effect, _ = _one_sided(seed=1)
    naive = naive_as_treated(y, d)["naive_diff"]
    assert naive > effect + 0.05                   # 依从者基线更高 → 朴素比较严重高估


def test_complier_decomposition_identity():
    y, t, d, effect, complier = _one_sided(seed=2)
    c = complier_baseline(y, t, d)
    late = wald_late(y, t, d)["late"]
    assert c["complier_y1"] - c["complier_y0"] == pytest.approx(late, rel=1e-9)
    assert c["complier_y0"] == pytest.approx(0.12, abs=0.01)


def test_synthetic_criteo_late_matches_truth():
    df = make_synthetic_criteo(300000, seed=3)
    res = wald_late(df["visit"].to_numpy(), df["treatment"].to_numpy(), df["exposure"].to_numpy())
    itt = diff_in_means(df["visit"].to_numpy(), df["treatment"].to_numpy())
    true_itt = df.attrs["true_ite_visit"].mean()
    assert itt["estimate"] == pytest.approx(true_itt, abs=4 * itt["se"])
    assert 0.25 < res["compliance_rate"] < 0.35    # 合成数据处理组曝光率约 30%
    assert res["late"] == pytest.approx(itt["estimate"] / res["compliance_rate"], rel=1e-10)
    assert res["late"] > 2.5 * itt["estimate"]


def test_weighted_itt_late_corrects_pooled_subexperiments():
    """处理比例与基础访问率都更高的子实验混在一起：朴素 ITT / LATE 偏高，e(X) 加权版恢复真值。"""
    from src.causal.rct_audit import weighted_itt_late

    rng = np.random.default_rng(7)
    n = 600000
    g = (rng.random(n) < 0.3).astype(int)
    e = np.where(g == 1, 0.92, 0.82)
    t = (rng.random(n) < e).astype(int)
    complier = rng.random(n) < 0.3
    d = (complier & (t == 1)).astype(int)
    effect = 0.08                                                  # 只对依从者、只通过曝光起作用
    y = (rng.random(n) < np.where(g == 1, 0.20, 0.03) + effect * d).astype(int)
    naive = wald_late(y, t, d)
    w = weighted_itt_late(y, t, d, e)
    assert abs(naive["itt"] - 0.3 * effect) > 0.005               # 朴素 ITT 被子实验混合抬高
    assert w["itt"]["estimate"] == pytest.approx(0.3 * effect, abs=4 * w["itt"]["se"])
    assert w["late"]["estimate"] == pytest.approx(effect, abs=4 * w["late"]["se"])
    assert w["late"]["estimate"] == pytest.approx(w["itt"]["estimate"] / w["compliance_rate"], rel=1e-12)


def test_crossfit_propensity_detects_mixing():
    from src.causal.rct_audit import crossfit_propensity

    rng = np.random.default_rng(8)
    n = 40000
    x = rng.normal(size=(n, 3)).astype(np.float32)
    e_true = np.where(x[:, 0] > 0, 0.9, 0.8)
    t = (rng.random(n) < e_true).astype(int)
    e, info = crossfit_propensity(x, t, {"n_folds": 3, "n_estimators": 50, "learning_rate": 0.1, "num_leaves": 7,
                                         "min_child_samples": 200}, seed=0, n_jobs=2)
    assert info["oof_auc"] > 0.55 and np.all((e >= 0.05) & (e <= 0.95))
    assert e[x[:, 0] > 0].mean() > e[x[:, 0] <= 0].mean() + 0.05


def test_srm_detects_ratio_mismatch():
    ok = srm_test([150000, 850000], [0.15, 0.85])
    bad = srm_test([155000, 845000], [0.15, 0.85])
    assert ok["p_value"] > 0.5 and bad["p_value"] < 1e-6


def test_smd_and_stratified_sample():
    rng = np.random.default_rng(4)
    a, b = rng.normal(0, 1, 100000), rng.normal(0.1, 1, 100000)
    assert smd(b, a) == pytest.approx(0.1, abs=0.02)
    df = make_synthetic_criteo(50000, seed=5)
    key = df["treatment"].to_numpy() * 4 + df["visit"].to_numpy() * 2 + df["conversion"].to_numpy()
    sub = stratified_sample(df, key, 10000, seed=0)
    assert len(sub) == 10000
    assert sub["treatment"].mean() == pytest.approx(df["treatment"].mean(), abs=0.001)
    assert sub["visit"].mean() == pytest.approx(df["visit"].mean(), abs=0.001)
