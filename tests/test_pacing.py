"""大规模对偶分配与在线 Pacing：预算硬约束永不突破、对偶解贴合预算且不劣于等成本排序、
流量超预期时静态阈值提前耗尽而在线对偶 / PID 能把预算撑到晚高峰。"""
from __future__ import annotations

import numpy as np
import pytest

from src.optimization.pacing import (assign_hours, dual_threshold_allocation, equal_cost_ranking, reference_spend_profile,
                                     simulate_pacing)


def _users(n=300000, seed=0):
    rng = np.random.default_rng(seed)
    v = 3.0 * np.clip(rng.gamma(0.6, 0.012, n) - 0.002, 0, None)
    c = rng.choice([0.015, 0.020, 0.030], n)
    return v, c


def test_dual_respects_budget_and_fits_tightly():
    v, c = _users()
    budget = 0.15 * c.sum()
    r = dual_threshold_allocation(v, c, budget)
    assert r.spend <= budget + 1e-9
    assert r.fit_error < 1e-3                                  # 预算贴合误差 < 0.1%
    assert r.lam > 0
    sel = r.x > 0
    assert (v[sel] / c[sel]).min() >= (v[~sel] / c[~sel]).max() - 1e-9 or (v[~sel] / c[~sel] <= 1 + r.lam).all()


def test_dual_fits_budget_even_with_heavy_ties():
    rng = np.random.default_rng(5)
    n = 200000
    v = 3.0 * rng.choice([0.0, 0.004, 0.01, 0.03], n, p=[0.4, 0.3, 0.2, 0.1])   # 分箱校准式的大面积并列
    c = rng.choice([0.015, 0.020, 0.030], n)
    score = rng.normal(size=n)
    budget = 0.12 * c.sum()
    r = dual_threshold_allocation(v, c, budget, tiebreak=score)
    assert r.spend <= budget + 1e-9 and r.fit_error < 1e-3
    no_fill = (v / c > 1 + r.lam)
    assert (c[no_fill].sum() - budget) / budget < 0                          # 不补齐时剩余明显
    sel_tie = (r.x > 0) & ~no_fill                                           # 补进来的边际用户按原始得分择优
    if sel_tie.any():
        boundary = (np.isclose(v / c, (v / c)[sel_tie].min())) & ~no_fill
        assert score[sel_tie & boundary].min() >= score[boundary & (r.x == 0)].max() - 1e-12


def test_dual_not_worse_than_equal_cost_ranking():
    v, c = _users(seed=1)
    budget = 0.10 * c.sum()
    d = dual_threshold_allocation(v, c, budget)
    e = equal_cost_ranking(v, c, budget)
    assert (e * c).sum() <= budget + 1e-9
    net_d, net_e = (d.x * (v - c)).sum(), (e * (v - c)).sum()
    assert net_d >= net_e - 1e-9


def test_budget_not_binding_returns_lambda_zero():
    v, c = _users(n=1000, seed=2)
    r = dual_threshold_allocation(v, c, budget=1e9)
    assert r.lam == 0.0 and np.array_equal(r.x > 0, v > c)


def test_pacing_hard_budget_and_adaptivity_under_traffic_surge():
    w = np.r_[np.full(8, 0.4), np.full(10, 1.0), np.full(6, 1.8)]          # 晚高峰流量大
    q = np.r_[np.full(8, -1.0), np.zeros(10), np.full(6, 1.0)]              # 晚高峰质量高
    v_ref, c_ref = _users(seed=30)                                          # 参考日（前一日）
    h_ref = assign_hours(v_ref / c_ref, w, q, tilt=1.5, seed=1)
    lam0 = dual_threshold_allocation(v_ref, c_ref, 0.15 * c_ref.sum()).lam  # 参考日上的静态阈值
    profile = reference_spend_profile(v_ref, c_ref, h_ref, lam0)
    v, c = _users(seed=3)                                                   # 当日
    hours = assign_hours(v / c, w, q, tilt=1.5, seed=0)
    surge = 1.25
    budget = 0.15 * c.sum() / surge                                         # 预算按预测流量（比实际少 20%）制定
    res = {s: simulate_pacing(v, c, hours, budget, profile, s, lam0, seed=0) for s in ("static", "odg", "pid")}
    for r in res.values():
        assert r.spend <= budget + 1e-9                                     # 硬约束
        assert np.all(np.cumsum(r.spend_by_hour) <= budget + 1e-9)
    assert res["static"].exhausted_hour is not None and res["static"].exhausted_hour < 23
    for s in ("odg", "pid"):
        assert res[s].spend >= 0.95 * budget
        assert res[s].exhausted_hour is None or res[s].exhausted_hour >= 22
        assert (res[s].x * v).sum() > (res["static"].x * v).sum()           # 把预算留给高质量晚高峰


def test_assign_hours_follows_traffic_weights():
    rng = np.random.default_rng(4)
    q = rng.random(200000)
    w = np.r_[np.ones(12), 3 * np.ones(12)]
    h = assign_hours(q, w, np.zeros(24), tilt=0.0, seed=1)
    share_late = (h >= 12).mean()
    assert share_late == pytest.approx(0.75, abs=0.01)


def _day(n=60000, seed=9):
    v, c = _users(n, seed)
    return v, c, assign_hours(v / c, np.ones(24), np.zeros(24), tilt=0.0, seed=seed)


@pytest.mark.parametrize("strategy", ["static", "odg", "pid"])
def test_pacing_edge_cases_never_violate_budget(strategy):
    v, c, h = _day()
    prof = np.full(24, 1 / 24)
    cases = {"zero_budget": (v, c, h, 0.0, prof),
             "empty_hours": (v, c, np.where(h < 6, 6, h), 0.1 * c.sum(), prof),          # 0–5 时无流量
             "low_traffic": (v[: len(v) // 3], c[: len(c) // 3], h[: len(h) // 3], 0.1 * c.sum(), prof),
             "cost_surge": (v, np.where(h >= 18, 1.3 * c, c), h, 0.1 * c.sum(), prof),
             "all_tied": (np.full(len(v), 0.05), c, h, 0.1 * c.sum(), prof),
             "no_positive": (0.5 * c, c, h, 0.1 * c.sum(), prof),
             "zero_profile": (v, c, h, 0.1 * c.sum(), np.zeros(24)),
             "trailing_zero_profile": (v, c, h, 0.1 * c.sum(), np.r_[np.full(12, 1 / 12), np.zeros(12)])}
    for name, (vv, cc, hh, b, pr) in cases.items():
        r = simulate_pacing(vv, cc, hh, b, pr, strategy, lam0=0.5, seed=1)
        assert r.spend <= b + 1e-9, name
        assert np.isfinite(r.lam_path).all() and np.isfinite(r.spend_by_hour).all(), name
        if name == "no_positive" or name == "zero_budget":
            assert r.x.sum() == 0, name


def test_reference_profile_falls_back_to_uniform():
    v, c, h = _day()
    prof = reference_spend_profile(0.5 * c, c, h, lam=0.0)                       # 没有任何正收益用户
    assert np.allclose(prof, 1 / 24)
