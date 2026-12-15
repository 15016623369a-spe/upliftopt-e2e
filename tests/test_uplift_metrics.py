"""Qini / AUUC / Uplift@K / 分位表 / Bootstrap 的数学正确性，重点覆盖 85/15 非平衡 T/C。"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from src.data.synthetic import make_synthetic_criteo
from src.metrics.uplift_metrics import (AUUC, QINI, bootstrap_samples, compute_auuc, compute_decile_table,
                                        compute_qini_coefficient, compute_qini_curve, compute_uplift_at_k,
                                        holm_adjust, paired_bootstrap_test, perfect_score, spearman_corr,
                                        uplift_at, uplift_at_k)


def _imbalanced(n: int = 40000, p_treat: float = 0.85, p0: float = 0.05, effect: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < p_treat).astype(int)
    y = (rng.random(n) < p0 + effect * t).astype(int)
    return y, t, rng


def test_hand_computed_small_example():
    # 降序后：s=.9(t1,y1) .8(t0,y0) .7(t1,y0) .6(t0,y1) .5(t1,y1)
    y = np.array([1, 0, 0, 1, 1])
    t = np.array([1, 0, 1, 0, 1])
    s = np.array([.9, .8, .7, .6, .5])
    cur = compute_qini_curve(y, t, s)
    # k=1: N_C=0 → G=Y_T=1；k=2: 1-0·1/1=1；k=3: 1-0=1；k=4: 1-1·2/2=0；k=5: 2-1·3/2=0.5
    np.testing.assert_allclose(cur["qini"].to_numpy(), [0, 1, 1, 1, 0, 0.5])
    np.testing.assert_allclose(cur["random"].to_numpy(), np.arange(6) / 5 * 0.5)
    x = cur["frac"].to_numpy()
    g = cur["qini"].to_numpy() - cur["random"].to_numpy()
    expected = np.sum((x[1:] - x[:-1]) * (g[1:] + g[:-1]) / 2) / 5
    assert compute_qini_coefficient(y, t, s, normalize=False) == pytest.approx(expected)
    # Uplift 曲线：k=5 时 (2/3 - 1/2)·5
    assert cur["uplift_curve"].iloc[-1] == pytest.approx((2 / 3 - 1 / 2) * 5)


def test_qini_endpoint_identity_uses_scaled_formula():
    y, t, rng = _imbalanced(effect=0.01)
    cur = compute_qini_curve(y, t, rng.random(len(y)))
    nt, nc = t.sum(), (1 - t).sum()
    expected = y[t == 1].sum() - y[t == 0].sum() * nt / nc
    assert cur["qini"].iloc[-1] == pytest.approx(expected)
    assert cur["uplift_curve"].iloc[-1] == pytest.approx((y[t == 1].mean() - y[t == 0].mean()) * len(y))


def test_random_strategy_qini_near_zero_under_85_15():
    vals = []
    for seed in range(30):
        y, t, rng = _imbalanced(effect=0.01, seed=seed)
        vals.append(compute_qini_coefficient(y, t, rng.random(len(y))))
    vals = np.array(vals)
    assert abs(vals.mean()) < 0.01            # 归一化后完美=1，随机均值应接近 0
    assert np.abs(vals).max() < 0.05


def test_unscaled_formula_is_biased_under_imbalance():
    """零效应 + 按结果排序：比例缩放的 G 恒为 0，未缩放 Y_T - Y_C 给出约 0.7·k 的虚假增量。"""
    y, t, _ = _imbalanced(effect=0.0, seed=1)
    s = y + 1e-9 * np.arange(len(y))          # 响应者全部排最前
    cur = compute_qini_curve(y, t, s)
    top = cur[(cur["n"] <= y.sum()) & (cur["n_c"] > 0)]      # N_C=0 的极顶端按约定 G=Y_T，排除
    np.testing.assert_allclose(top["qini"].to_numpy(), 0.0, atol=1e-9)
    naive = (top["y_t"] - top["y_c"]).to_numpy()
    assert naive[-1] > 0.6 * y.sum()


def test_perfect_ordering_reaches_upper_bound():
    df = make_synthetic_criteo(30000, seed=3)
    y, t = df["visit"].to_numpy(), df["treatment"].to_numpy()
    assert compute_qini_coefficient(y, t, perfect_score(y, t)) == pytest.approx(1.0)
    assert compute_auuc(y, t, perfect_score(y, t), normalize=True) == pytest.approx(1.0)
    oracle = make_synthetic_criteo(30000, seed=3).attrs["true_ite_visit"]
    rng = np.random.default_rng(0)
    for s in (oracle, rng.random(len(y)), -oracle):
        assert compute_qini_coefficient(y, t, s) < 1.0
    assert compute_qini_coefficient(y, t, oracle) > 0.02 > compute_qini_coefficient(y, t, -oracle)


def test_constant_score_equals_random_baseline():
    y, t, _ = _imbalanced(effect=0.02, seed=2)
    assert compute_qini_coefficient(y, t, np.zeros(len(y))) == pytest.approx(0.0, abs=1e-12)
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert compute_auuc(y, t, np.zeros(len(y))) == pytest.approx(ate / 2)


def test_tie_handling_is_order_invariant():
    y, t, rng = _imbalanced(effect=0.02, n=5000, seed=4)
    s = rng.integers(0, 5, len(y)).astype(float)
    perm = rng.permutation(len(y))
    a = compute_qini_coefficient(y, t, s)
    b = compute_qini_coefficient(y[perm], t[perm], s[perm])
    assert a == pytest.approx(b, abs=1e-12)


def test_deciles_and_uplift_at_k_ignore_row_order_within_ties():
    """大面积并列得分：若按数据原始顺序打破并列，尾部分位会被行序“制造”出差异；按比例分摊后与行序无关。"""
    rng = np.random.default_rng(11)
    n = 20000
    t = (rng.random(n) < 0.85).astype(int)
    late_rows = np.arange(n) >= n // 2                     # 行序本身与效应相关（模拟按子实验拼接的文件）
    y = (rng.random(n) < 0.05 + 0.04 * t * late_rows).astype(int)
    s = np.where(rng.random(n) < 0.2, rng.random(n), 0.0)   # 80% 的样本得分并列为 0
    perm = rng.permutation(n)
    a, b = compute_decile_table(y, t, s), compute_decile_table(y[perm], t[perm], s[perm])
    np.testing.assert_allclose(a.table["uplift"], b.table["uplift"], atol=1e-12)
    np.testing.assert_allclose(a.table["n"], np.full(10, n / 10))
    tail = a.table["uplift"].iloc[3:].to_numpy()          # 第 4–10 分位全部落在并列组内 → 相同的期望 uplift
    np.testing.assert_allclose(tail, tail[0], atol=1e-12)
    ua = compute_uplift_at_k(y, t, s, k_list=[0.5])["uplift"].iloc[0]
    ub = compute_uplift_at_k(y[perm], t[perm], s[perm], k_list=[0.5])["uplift"].iloc[0]
    assert ua == pytest.approx(ub, abs=1e-12)


def test_uplift_at_k_and_full_population():
    y, t, rng = _imbalanced(effect=0.02, seed=5)
    s = rng.random(len(y))
    tab = compute_uplift_at_k(y, t, s, k_list=[0.2, 1.0])
    full = tab.iloc[-1]
    assert full["n"] == pytest.approx(len(y))
    assert full["uplift"] == pytest.approx(y[t == 1].mean() - y[t == 0].mean())
    # 手工前 20%
    o = np.argsort(-s, kind="stable")[: int(0.2 * len(y))]
    manual = y[o][t[o] == 1].mean() - y[o][t[o] == 0].mean()
    assert tab.iloc[0]["uplift"] == pytest.approx(manual)
    assert uplift_at_k(y, t, s, 0.2) == pytest.approx(manual)
    assert tab.iloc[0]["ci_low"] < tab.iloc[0]["uplift"] < tab.iloc[0]["ci_high"]


def test_decile_table_consistency_and_spearman():
    df = make_synthetic_criteo(40000, seed=6)
    y, t = df["visit"].to_numpy(), df["treatment"].to_numpy()
    oracle = df.attrs["true_ite_visit"]
    res = compute_decile_table(y, t, oracle)
    tab = res.table
    assert tab["n"].sum() == len(y) and tab["n_t"].sum() == t.sum()
    assert np.all(np.diff(tab["score_mean"]) <= 0)
    assert res.spearman > 0.6                  # 真实 CATE 排序应基本单调
    assert res.n_negative >= 1                 # 合成数据含负效应人群，尾部分位应为负
    rho_ref = spearmanr(-tab["decile"], tab["uplift"]).statistic
    assert res.spearman == pytest.approx(rho_ref)


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(7)
    a, b = rng.integers(0, 5, 200), rng.normal(size=200)
    assert spearman_corr(a, b) == pytest.approx(spearmanr(a, b).statistic, abs=1e-12)


@pytest.mark.parametrize("metric", [QINI, AUUC, uplift_at(0.2)])
def test_weighted_fast_path_equals_index_resampling(metric):
    y, t, rng = _imbalanced(n=3000, effect=0.03, seed=8)
    s = rng.normal(size=len(y))                # 连续得分，无并列
    idx = np.random.default_rng(1).integers(0, len(y), len(y))
    w = np.bincount(idx, minlength=len(y)).astype(float)
    kern = metric.kernel(y.astype(float), t.astype(float), s, {})
    assert kern(w) == pytest.approx(metric(y[idx], t[idx], s[idx]), rel=1e-10, abs=1e-12)


def test_bootstrap_fast_path_equals_generic_path():
    y, t, rng = _imbalanced(n=2000, effect=0.03, seed=9)
    sa, sb = rng.normal(size=len(y)), rng.normal(size=len(y))
    plain = {"q": lambda yy, tt, ss: compute_qini_coefficient(yy, tt, ss)}
    fast = bootstrap_samples(y, t, {"a": sa, "b": sb}, {"q": QINI}, n_boot=20, seed=3)
    slow = bootstrap_samples(y, t, {"a": sa, "b": sb}, plain, n_boot=20, seed=3)
    np.testing.assert_allclose(fast["a"]["q"], slow["a"]["q"], rtol=1e-10)
    np.testing.assert_allclose(fast["b"]["q"], slow["b"]["q"], rtol=1e-10)


def test_paired_bootstrap_detects_difference_and_identity():
    df = make_synthetic_criteo(30000, seed=10)
    y, t = df["visit"].to_numpy(), df["treatment"].to_numpy()
    good = df.attrs["true_ite_visit"]
    noise = np.random.default_rng(0).random(len(y))
    res = paired_bootstrap_test(y, t, good, noise, QINI, n_boot=200)
    assert res["p_value"] < 0.05 and res["ci_low"] > 0
    same = paired_bootstrap_test(y, t, good, good.copy(), QINI, n_boot=50)
    assert same["diff_observed"] == 0 and same["p_value"] == 1.0


def _pooled(n=300000, seed=12):
    """两个处理比例不同的子实验拼接（Criteo 结构）：处理比例与基础访问率都更高的子实验 → 未加权组间差有偏。"""
    rng = np.random.default_rng(seed)
    g = (rng.random(n) < 0.3).astype(int)
    e = np.where(g == 1, 0.92, 0.82)
    t = (rng.random(n) < e).astype(int)
    x = rng.normal(size=n)
    tau = 0.01 + 0.03 * (x > 1)
    y = (rng.random(n) < np.where(g == 1, 0.20, 0.03) + tau * t).astype(int)
    return y, t, e, tau, tau + 0.001 * rng.normal(size=n)


def test_weighted_metrics_reduce_to_unweighted_with_constant_e():
    y, t, rng = _imbalanced(effect=0.02, seed=13)
    s = rng.normal(size=len(y))
    e = np.full(len(y), t.mean())
    a = compute_uplift_at_k(y, t, s, k_list=[0.2, 0.5])
    b = compute_uplift_at_k(y, t, s, k_list=[0.2, 0.5], e=e)
    np.testing.assert_allclose(b["uplift"], a["uplift"], atol=1e-12)
    np.testing.assert_allclose(b["n"], a["n"])
    np.testing.assert_allclose(b["se"], a["se"], rtol=2e-3)          # 线性化 vs Bessel 校正，只差 n/(n-1)
    da, db = compute_decile_table(y, t, s), compute_decile_table(y, t, s, e=e)
    np.testing.assert_allclose(db.table["uplift"], da.table["uplift"], atol=1e-12)
    np.testing.assert_allclose(db.table["n"], da.table["n"])


def test_weighted_uplift_at_k_unbiased_under_pooled_subexperiments():
    y, t, e, tau, s = _pooled()
    o = np.argsort(-s, kind="stable")[: int(0.3 * len(y))]
    truth = tau[o].mean()
    w = compute_uplift_at_k(y, t, s, k_list=[0.3], e=e).iloc[0]
    u = compute_uplift_at_k(y, t, s, k_list=[0.3]).iloc[0]
    assert abs(w["uplift"] - truth) < 4 * w["se"]
    assert abs(u["uplift"] - truth) > 6 * u["se"]                    # 未加权被子实验混合抬高
    full_w = compute_uplift_at_k(y, t, s, k_list=[1.0], e=e).iloc[0]
    assert full_w["uplift"] == pytest.approx(tau.mean(), abs=4 * full_w["se"])
    dec = compute_decile_table(y, t, s, e=e)
    assert dec.table["n"].sum() == pytest.approx(len(y))
    assert dec.n_sig_negative == 0


def test_weighted_bootstrap_kernel_equals_index_resampling():
    y, t, e, tau, s = _pooled(n=4000, seed=14)
    s = s + 1e-6 * np.random.default_rng(0).normal(size=len(s))        # 去掉并列
    idx = np.random.default_rng(2).integers(0, len(y), len(y))
    w = np.bincount(idx, minlength=len(y)).astype(float)
    m = uplift_at(0.2, e=e)
    kern = m.kernel(y.astype(float), t.astype(float), s, {})
    assert kern(w) == pytest.approx(uplift_at_k(y[idx], t[idx], s[idx], 0.2, e=e[idx]), rel=1e-10, abs=1e-12)


def test_holm_adjust_monotone():
    adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_input_validation():
    with pytest.raises(ValueError):
        compute_qini_coefficient([1, 0], [1, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        compute_qini_coefficient([1, 0], [1, 0], [0.1])


def test_monte_carlo_error_helpers():
    from src.metrics.uplift_metrics import holm_multipliers, mc_error, paired_summary, quantile_mc_interval
    rng = np.random.default_rng(0)
    s = rng.normal(size=2000)
    lo, hi = quantile_mc_interval(s, 0.025)
    assert lo < np.quantile(s, 0.025) < hi and lo < -1.96 < hi           # 真分位落在蒙特卡洛区间内
    w_small = np.subtract(*quantile_mc_interval(rng.normal(size=20000), 0.025)[::-1])
    assert w_small < hi - lo                                              # 重抽样次数越多，蒙特卡洛误差越小
    m = mc_error(s, 0.04)
    assert m["p_mc_se"] == pytest.approx(np.sqrt(0.04 * 0.96 / 2000)) and m["ci_endpoint_mc_halfwidth"] > 0
    ps = paired_summary(s + 0.1, s * 0, 0.1, 0.0)
    assert {"p_mc_se", "ci_mc_halfwidth"} <= set(ps)
    assert holm_multipliers({"a": 0.01, "b": 0.2, "c": 0.03}) == {"a": 3, "c": 2, "b": 1}
