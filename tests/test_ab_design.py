"""上线策略价值估计：处理比例随 X 变化时常数 p 的 HT 有偏、e(X) 加权 Hájek 无偏；
无负效应时策略价值不高于“全部触达”；增量分解与预算前沿口径一致；并列得分按比例分摊。"""
from __future__ import annotations

import numpy as np
import pytest

from src.experiment.ab_design import ht_constant_policy_value, policy_value_hajek, topk_policy, weighted_uplift


def _pooled_rct(n=400000, seed=0):
    """两个子实验拼接：子实验 1 处理比例更高、基础访问率也更高（Criteo 的结构）；效应处处非负。"""
    rng = np.random.default_rng(seed)
    g = (rng.random(n) < 0.3).astype(int)
    e = np.where(g == 1, 0.92, 0.82)
    t = (rng.random(n) < e).astype(float)
    x = rng.normal(size=n)
    p0 = np.where(g == 1, 0.20, 0.03) + 0.01 * (x > 0)
    tau = 0.01 + 0.03 * (x > 1)
    y = (rng.random(n) < p0 + tau * t).astype(float)
    score = tau + 0.002 * g + 0.001 * rng.normal(size=n)
    return y, t, e, p0, tau, score


def test_topk_policy_exact_share_and_ties():
    rng = np.random.default_rng(1)
    s = np.r_[rng.random(700), np.zeros(300)]                   # 30% 并列在最低分
    pi = topk_policy(s, 0.8)
    assert pi.sum() == pytest.approx(800)
    assert np.allclose(pi[s > 0], 1.0) and np.allclose(pi[s == 0], 1 / 3)
    perm = rng.permutation(len(s))
    assert np.allclose(topk_policy(s[perm], 0.8), pi[perm])     # 与行序无关
    distinct = rng.random(1000)
    assert np.array_equal(topk_policy(distinct, 0.25), (distinct >= np.sort(distinct)[-250]).astype(float))
    assert (s >= np.quantile(s, 1 - 0.8)).mean() == 1.0         # 旧写法把整组并列纳入，超出预算


def test_hajek_unbiased_where_constant_ht_is_not():
    y, t, e, p0, tau, score = _pooled_rct()
    pi = topk_policy(score, 0.5)
    truth = float(np.mean(p0 + pi * tau))
    hj = policy_value_hajek(y, t, pi, e)
    assert hj["value"] == pytest.approx(truth, abs=4 * hj["se"])
    ht = ht_constant_policy_value(y, t, pi, float(t.mean()))
    assert abs(ht - truth) > 5 * hj["se"]                       # 常数 p 的 HT 明显有偏
    naive_ate = y[t == 1].mean() - y[t == 0].mean()
    w_ate = policy_value_hajek(y, t, np.ones_like(y), e)["value"] - policy_value_hajek(y, t, np.zeros_like(y), e)["value"]
    assert abs(naive_ate - tau.mean()) > 0.01                   # 朴素组间差被子实验混合放大
    assert w_ate == pytest.approx(tau.mean(), abs=0.002)


def test_policy_not_above_treat_all_and_increment_consistent():
    y, t, e, p0, tau, score = _pooled_rct(seed=2)
    v_all = policy_value_hajek(y, t, np.ones_like(y), e)
    v_none = policy_value_hajek(y, t, np.zeros_like(y), e)
    for frac in (0.1, 0.3, 0.5):
        pi = topk_policy(score, frac)
        v = policy_value_hajek(y, t, pi, e)
        se_gap = np.sqrt(((v_all["phi"] - v["phi"]) ** 2).sum())
        assert v["value"] <= v_all["value"] + 1.96 * se_gap   # 无负效应时不会虚高于全部触达
        inc = frac * weighted_uplift(y, t, pi, e)             # 与预算前沿同口径：触达比例 × 圈中人群的组间差
        assert v["value"] - v_none["value"] == pytest.approx(inc, abs=3e-4)


def test_linearized_se_matches_monte_carlo():
    est, ses = [], []
    for seed in range(40):
        y, t, e, p0, tau, score = _pooled_rct(n=20000, seed=100 + seed)
        r = policy_value_hajek(y, t, topk_policy(score, 0.3), e)
        est.append(r["value"])
        ses.append(r["se"])
    assert np.mean(ses) == pytest.approx(np.std(est, ddof=1), rel=0.35)


def test_plan_sample_size_no_gain_and_whole_days():
    from src.experiment.ab_design import days_needed, plan_sample_size
    for rel in (0.0, -0.02):
        r = plan_sample_size(0.0457, rel, 0.05, 0.8, 0.3, 500000, 0.05)
        assert r["status"] == "not_applicable" and "days" not in r          # 不为负收益给出“预计成功天数”
    r = plan_sample_size(0.0457, 0.0194, 0.05, 0.8, 0.337, 500000, 0.05)
    assert r["status"] == "ok" and isinstance(r["days"], int)
    assert r["days"] == int(np.ceil(r["n_per_group"] / 25000))               # 整天向上取整
    assert r["n_per_group"] == int(np.ceil(r["n_per_group_plain"] * (1 - 0.337)))
    assert days_needed(25001, 500000, 0.05) == 2 and days_needed(0, 500000, 0.05) == 0
    r2 = plan_sample_size(0.0457, 0.0194, 0.05, 0.8, 0.337, 500000, 0.10)      # 分流翻倍，天数约减半
    assert r2["n_per_group"] == r["n_per_group"] and r2["days"] == int(np.ceil(r["n_per_group"] / 50000))
    with pytest.raises(ValueError):
        plan_sample_size(0.0457, 0.02, 0.05, 0.8, 1.2, 500000, 0.05)


def test_obf_boundaries_and_ramp_schedule():
    from src.experiment.ab_design import obf_boundaries, ramp_schedule
    b = obf_boundaries(3, 0.05, 0.8, sims=200000, seed=1)
    assert b["constant_C"] == pytest.approx(2.004, abs=0.02)                 # 文献值（K=3，双侧 α=0.05）
    assert b["z_boundaries"][0] > b["z_boundaries"][1] > b["z_boundaries"][2]
    assert 1.0 < b["max_sample_inflation"] < 1.06
    r = ramp_schedule(600000, 500000, 0.05, [0.01, 0.05, 0.2, 0.5], 7)
    assert r["reaches_target"] and r["total_days"] == sum(s["days"] for s in r["stages"])
    assert all(s["days"] >= 7 for s in r["stages"])
    assert r["stages"][-1]["cumulative_per_group"] >= 600000 > r["stages"][-2]["cumulative_per_group"]
