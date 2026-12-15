"""DR / Hájek / DM 策略比较：配对恒等式、AIPW 关系、非法输入，以及已知真值的四种设定
（仅倾向正确 / 仅结果正确 / 两者都正确 / 两者都错）下多次重复的平均偏差与覆盖率。"""
from __future__ import annotations

import numpy as np
import pytest

from src.causal.diagnostics import disagreement_summary, wald_with_weights, weighted_smd
from src.causal.policy_value import (EstimationError, aipw_ate, dm_pair, dr_pair, ess, hajek_pair, safe_pair)


def test_plan_micro_example():
    """V2 方案 6.2 节的微型案例：手算 Δ = 0.5，交换后变号且区间反向，自比为 0。"""
    y = np.array([1., 0., 1., 1.])
    t = np.array([1., 0., 1., 0.])
    e = np.full(4, 0.5)
    m0, m1 = np.full(4, 0.5), np.ones(4)
    none, all_users = np.zeros(4), np.ones(4)
    ab = dr_pair(y, t, e, m0, m1, none, all_users)
    ba = dr_pair(y, t, e, m0, m1, all_users, none)
    aa = dr_pair(y, t, e, m0, m1, none, none)
    assert np.isclose(ab["delta"], 0.5)
    assert np.isclose(ab["delta"], -ba["delta"])
    assert np.allclose([ab["ci_low"], ab["ci_high"]], [-ba["ci_high"], -ba["ci_low"]])
    assert aa["delta"] == aa["se"] == 0
    assert np.isclose(ab["delta"], aipw_ate(y, t, e, m0, m1))


def _dgp(n, rng):
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    e = 1 / (1 + np.exp(-(1.2 + 1.0 * x1)))                 # 处理概率随 x1 变化
    m0 = 0.3 + 0.2 * x1 + 0.1 * x2
    tau = 0.1 + 0.1 * x1
    t = (rng.random(n) < e).astype(float)
    y = m0 + t * tau + rng.normal(scale=0.5, size=n)
    pa, pb = (x2 > 0).astype(float), (x1 > 0).astype(float)
    return y, t, e, m0, m0 + tau, tau, pa, pb


@pytest.mark.parametrize("scenario,should_be_unbiased", [("both", True), ("propensity_only", True),
                                                        ("outcome_only", True), ("both_wrong", False)])
def test_double_robustness_bias_and_coverage(scenario, should_be_unbiased):
    rng = np.random.default_rng(11)
    R, n = 300, 4000
    err, cover = [], []
    for _ in range(R):
        y, t, e, m0, m1, tau, pa, pb = _dgp(n, rng)
        truth = float(((pb - pa) * tau).mean())             # 本次样本上的真实策略差
        e_use = e if scenario in ("both", "propensity_only") else np.full(n, t.mean())
        if scenario in ("both", "outcome_only"):
            m0u, m1u = m0, m1
        else:
            m0u, m1u = np.full(n, y[t == 0].mean()), np.full(n, y[t == 1].mean())
        r = dr_pair(y, t, e_use, m0u, m1u, pa, pb)
        err.append(r["delta"] - truth)
        cover.append(r["ci_low"] <= truth <= r["ci_high"])
    bias, mc_se = float(np.mean(err)), float(np.std(err, ddof=1) / np.sqrt(R))
    if should_be_unbiased:
        assert abs(bias) < 4 * mc_se + 1e-3
        assert np.mean(cover) > 0.88
    else:
        assert abs(bias) > 6 * mc_se                        # 两者都错：DR 同样偏离真值


def test_hajek_and_dm_identities_and_signs():
    rng = np.random.default_rng(2)
    y, t, e, m0, m1, tau, pa, pb = _dgp(20000, rng)
    h_ab, h_ba = hajek_pair(y, t, e, pa, pb), hajek_pair(y, t, e, pb, pa)
    assert np.isclose(h_ab["delta"], -h_ba["delta"]) and np.isclose(h_ab["se"], h_ba["se"])
    assert hajek_pair(y, t, e, pa, pa)["delta"] == 0
    dm = dm_pair(m0, m1, pa, pb)
    assert np.isclose(dm["delta"], ((pb - pa) * (m1 - m0)).mean())
    dis = disagreement_summary(t, e, pa, pb)
    assert np.isclose(dis["share_users"], np.mean(pa != pb))


def test_invalid_inputs_and_unsupported_policy():
    y = np.array([1., 0., 1., 0.])
    t = np.array([1., 0., 1., 0.])
    e = np.full(4, 0.5)
    ok = np.ones(4)
    for bad in (dict(t=np.ones(4)), dict(e=np.array([0., .5, .5, .5])), dict(e=np.array([1., .5, .5, .5])),
                dict(y=np.array([np.nan, 0., 1., 0.])), dict(y=np.ones(3))):
        kw = dict(y=y, t=t, e=e) | bad
        with pytest.raises(EstimationError):
            dr_pair(kw["y"], kw["t"], kw["e"], np.zeros(len(kw["y"])), np.zeros(len(kw["y"])), np.zeros(len(kw["y"])),
                    np.ones(len(kw["y"])))
    with pytest.raises(EstimationError):
        dr_pair(y, t, e, np.zeros(4), np.zeros(4), np.zeros(4), np.full(4, 1.5))
    # Hájek：策略 B 只触达对照组用户 → 触达部分在处理组没有支持，必须拒绝而不是填 0
    pb = np.array([0., 1., 0., 1.])
    with pytest.raises(EstimationError, match="没有观测支持"):
        hajek_pair(y, t, e, np.zeros(4), pb)
    r = safe_pair(hajek_pair, y, t, e, np.zeros(4), pb)
    assert r["status"] == "not_estimable" and "支持" in r["reason"]
    assert ess(ok) == 4 and ess(np.array([1., 0., 0., 0.])) == 1


def test_weighted_smd_and_first_stage():
    rng = np.random.default_rng(5)
    n = 200000
    x = rng.normal(size=n)
    e = 1 / (1 + np.exp(-(1.5 + 0.8 * x)))
    t = (rng.random(n) < e).astype(float)
    tab = weighted_smd(x[:, None], t, np.where(t == 1, 1 / e, 1 / (1 - e)), ["x"])
    assert abs(tab["smd_raw"].iloc[0]) > 0.1 and abs(tab["smd_weighted"].iloc[0]) < 0.02
    d = t * (rng.random(n) < 0.04)                          # 单边不依从，一阶段 ≈ 0.04
    y = 0.05 + 0.5 * d + 0.0 * x + rng.normal(scale=0.1, size=n)
    w = wald_with_weights(y, d, t, e)
    assert abs(w["first_stage"] - 0.04) < 0.003 and abs(w["late"] - 0.5) < 0.05
    w0 = wald_with_weights(y, np.zeros(n), t, e)
    assert w0["late"] is None


def test_weighted_topk_matches_expanded_sample_and_unweighted():
    from src.causal.policy_value import weighted_topk_policy
    from src.experiment.ab_design import topk_policy
    rng = np.random.default_rng(8)
    s = np.round(rng.normal(size=400), 1)                    # 大量并列
    for frac in (0.1, 0.3, 0.55):
        assert np.allclose(weighted_topk_policy(s, np.ones(400), frac), topk_policy(s, frac))
        w = rng.poisson(1.0, 400).astype(float)
        pi_w = weighted_topk_policy(s, w, frac)
        assert (w * pi_w).sum() == pytest.approx(frac * w.sum())
        idx = np.repeat(np.arange(400), w.astype(int))       # 按计数复制每一行后直接取前 frac
        pi_exp = topk_policy(s[idx], frac)
        for i in np.flatnonzero(w > 0):
            assert np.allclose(pi_exp[idx == i], pi_w[i])


def test_policy_bootstrap_matches_point_estimates_and_linearized_se():
    from src.causal.policy_value import bootstrap_policy_pair
    from src.experiment.ab_design import topk_policy
    rng = np.random.default_rng(4)
    y, t, e, m0, m1, tau, _, _ = _dgp(20000, rng)
    sa, sb = m0 + rng.normal(scale=0.1, size=len(y)), tau + rng.normal(scale=0.05, size=len(y))
    r = bootstrap_policy_pair(y, t, e, m0, m1, sa, sb, [0.2, 0.5], n_boot=300, seed=1)
    for b in (0.2, 0.5):
        pa, pb = topk_policy(sa, b), topk_policy(sb, b)
        h, d = hajek_pair(y, t, e, pa, pb), dr_pair(y, t, e, m0, m1, pa, pb)
        rb = r["budgets"][b]
        assert np.isclose(rb["hajek_recompute"]["observed"], h["delta"]) and np.isclose(rb["dr_fixed"]["observed"], d["delta"])
        assert 0.7 < rb["dr_fixed"]["sd"] / d["se"] < 1.3                 # 固定策略时 Bootstrap SD ≈ 线性化 SE
        assert rb["hajek_recompute"]["ci_low"] < rb["hajek_recompute"]["observed"] < rb["hajek_recompute"]["ci_high"]
        assert abs(rb["share_fixed_b"]["p05"] - b) < 0.02 and rb["share_fixed_b"]["p95"] > rb["share_fixed_b"]["p05"]
    same = bootstrap_policy_pair(y, t, e, m0, m1, sb, sb, [0.3], n_boot=50, seed=2)["budgets"][0.3]
    assert same["dr_recompute"]["sd"] == 0 and same["hajek_fixed"]["ci_low"] == same["hajek_fixed"]["ci_high"] == 0
