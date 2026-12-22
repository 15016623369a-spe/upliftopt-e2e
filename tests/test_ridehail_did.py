"""网约车双重差分：合成订单上还原已知效应、无效应时区间含零、固定效应、手算小例与判定规则。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ridehail import calendar as C
from src.ridehail import did as D


def world(effect: float, seed: int, slope: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """60 × 60 个区，前 15 个为收费区；收费与不收费线路的季节性和年度趋势不同，但同比差距稳定。"""
    rng = np.random.default_rng(seed)
    pu, dro = (v.ravel() for v in np.meshgrid(np.arange(60), np.arange(60), indexing="ij"))
    ch = (pu < 15) | (dro < 15)
    base = np.exp(rng.normal(5.2, 0.7, pu.size))
    fare = np.exp(rng.normal(3, 0.5, pu.size))
    season, year = np.where(ch, -0.10, -0.04), np.where(ch, 0.05, 0.11) + rng.normal(0, 0.05, pu.size)
    rows = []
    for p, s, t, post in (("Dec23", 0, 0, 0), ("Feb24", 1, 0, 0), ("Dec24", 0, 1, 0), ("Feb25", 1, 1, 1)):
        m = base * np.exp(season * s + year * t + post * ch * (effect + slope * (fare - fare.mean())))
        for wk in (1, 2, 3):
            rows.append(pd.DataFrame({"period": p, "week": wk, "firm": "Uber", "pu": pu, "dro": dro, "trips": rng.poisson(m), "fare_med": fare}))
    return pd.concat(rows), pd.DataFrame({"pu": pu, "dro": dro, "grp": np.where(ch, "charged", "free")})


@pytest.mark.parametrize("effect", [0.0, -0.06])
def test_recovers_known_effect(effect):
    rw, routes = world(effect, 1)
    d = D.route_frame(rw, routes, "Uber")
    for fe in (False, True):
        r = D.did(d, fe=fe)
        assert abs(r["b"] - effect) < 0.01 and r["ci"][0] < 100 * (np.exp(effect) - 1) < r["ci"][1]
    g = D.weekly_gap(rw, d, "Uber")
    pre, post = g[g.phase == "收费前"].gap, g[g.phase == "收费后"].gap
    assert pre.max() - pre.min() < 1.0 and abs((post.mean() - pre.mean()) - 100 * effect) < 1.0


def test_fare_quartiles_find_who_is_sensitive():
    rw, routes = world(-0.06, 2, slope=0.004)
    q = D.fare_quartiles(D.route_frame(rw, routes, "Uber"))
    assert list(q.quartile) == [1, 2, 3, 4] and q.pct.is_monotonic_increasing and q.fare_max.iloc[0] <= q.fare_min.iloc[1]


def test_wls_matches_hand_calculation():
    r = D.wls(np.array([1.0, 3.0, 2.0, 6.0]), np.array([0, 0, 1, 1]), np.array([1, 1, 1, 3]), np.array([0, 1, 2, 3]))
    assert r["b"] == pytest.approx(5.0 - 2.0)                             # 加权均值 (2+18)/4 减 (1+3)/2
    # 聚类得分：w·x̃·残差，x̃ = ∓2/3（对照）、1/3（处理）；Σ得分² = 4/9 + 4/9 + 1 + 1，Sxx = 4/3
    assert r["se"] == pytest.approx(np.sqrt((8 / 9 + 2) * 4 / 3) / (4 / 3))
    with pytest.raises(ValueError):
        D.wls(np.ones(3), np.ones(3), np.ones(3), np.arange(3))


def test_selection_uses_pre_period_only():
    rw, routes = world(-0.06, 3)
    a = D.route_frame(rw, routes, "Uber")
    rw2 = rw.copy()
    rw2.loc[(rw2.period == "Feb25") & (rw2.pu == 3), "trips"] = 0         # 收费后归零的线路必须留在样本里
    b = D.route_frame(rw2, routes, "Uber")
    assert len(a) == len(b) and D.did(b)["b"] < D.did(a)["b"]


def test_calendar_matches_the_written_plan():
    c = C.day_pairs()
    a, b = c[c.period.str.endswith("1")], c[c.period.str.endswith("0")]
    assert [str(x) for x in a[a.period == "pre1"].week.unique()] == ["2024-09-02", "2024-09-09", "2024-10-14", "2024-10-21"]
    assert a[a.period == "pre1"].groupby("week").size().tolist() == [7, 7, 6, 7]
    assert a[a.period == "post1"].week.nunique() == 7 and a[a.period == "post1"].groupby("week").size().tolist() == [6, 7, 7, 7, 7, 7, 7]
    assert all((x - y).days == 364 and x.weekday() == y.weekday() for x, y in zip(a.d, b.d))
    bad = set().union(*C.EVENTS.values())
    assert not bad & set(c.d) and not c.d.duplicated().any()


def test_retry_periods_and_placebo():
    rw, routes = world(-0.06, 5)
    m = {"Dec23": "pre0", "Dec24": "pre1", "Feb24": "post0", "Feb25": "post1"}
    rw = rw.assign(period=rw.period.map(m), week=rw.week.map({1: "w1", 2: "w2", 3: "w3"}))
    d = D.route_frame(rw, routes, "Uber", D.RETRY, {"pre0": 100, "pre1": 100, "post0": 100})
    assert abs(D.did(d)["b"] + 0.06) < 0.01 and len(D.weekly_gap(rw, d, "Uber", D.RETRY)) == 6
    p = D.placebo(rw, d, "Uber", ["w1"], ["w2", "w3"])
    assert abs(p["pct"]) < 1.0
    hit = rw.copy()                                                      # 收费前就有冲击：安慰剂必须报警
    k = (hit.period == "pre1") & (hit.week != "w1") & ((hit.pu < 15) | (hit.dro < 15))
    hit.loc[k, "trips"] = (hit.loc[k, "trips"] * 1.1).round()
    assert D.placebo(hit, d, "Uber", ["w1"], ["w2", "w3"])["pct"] > 8


def test_verdict_rules():
    g = lambda *v: pd.DataFrame({"phase": "收费前", "gap": v})            # noqa: E731
    q = pd.DataFrame({"pct": [-9.0, -5, -3, -1], "ci": [[-12, -6], [0, 0], [0, 0], [-3, 1]]})
    ok = {"pct": -5.0, "ci": [-7.0, -3.0]}
    assert D.verdict(0.92, True, g(1, 2, 3), ok, q)["code"] == "GO"
    assert D.verdict(0.92, True, g(0, 2, 5), ok, q)["code"] == "HOLD"
    for args in ((0.85, True, g(1, 2, 3), ok, q), (0.92, True, g(1, 2, 3), {"pct": -5.0, "ci": [-11.0, 1.0]}, q),
                 (0.92, True, g(1, 2, 3), {"pct": -20.0, "ci": [-25.0, -15.0]}, q), (0.92, True, g(1, 2, 3), ok, q.iloc[::-1])):
        assert D.verdict(*args)["code"] == "STOP"
    v = D.verdict_retry(0.92, True, g(1, 2, 3), ok, q, {"pct": 2.9})
    assert v["code"] == "GO" and D.verdict_retry(0.92, True, g(1, 2, 3), ok, q, {"pct": -3.1})["code"] == "DROP"
    assert D.verdict_retry(0.92, True, g(0, 2, 5), ok, q, {"pct": 0.0})["code"] == "DROP"
