"""线路级双重差分：先取同比变化，再比较收费与不收费线路；加权最小二乘 + 按上车区聚类的标准误（手写，便于核对）。"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

FIRST = ("Dec23", "Dec24", "Feb24", "Feb25")                              # 第一次检查：收费前上一年、本年，收费后上一年、本年
RETRY = ("pre0", "pre1", "post0", "post1")


def route_frame(rw: pd.DataFrame, routes: pd.DataFrame, firm: str, names: tuple[str, str, str, str] = FIRST,
                min_pre: dict[str, float] | float = 100) -> pd.DataFrame:
    """线路 × 时期宽表。只按政策前三个时期（含收费后窗口的上一年）筛选；y = 同比变化之差（对数）。"""
    a0, a1, b0, b1 = names
    pre = [a0, b0, a1]
    need = pd.Series(min_pre if isinstance(min_pre, dict) else {p: min_pre for p in pre})
    w = rw[rw.firm == firm].pivot_table(index=["pu", "dro"], columns="period", values="trips", aggfunc="sum", fill_value=0)
    w = w.reindex(columns=[*pre, b1], fill_value=0)
    w = w[(w[pre] >= need[pre]).all(axis=1)].reset_index()
    d = w.merge(routes[["pu", "dro", "grp"]], on=["pu", "dro"], how="left")
    d = d[d.grp.isin(["charged", "free"])].copy()
    ln = {p: np.log(np.maximum(d[p].to_numpy(float), 0.5)) for p in names}
    d["y"] = (ln[b1] - ln[b0]) - (ln[a1] - ln[a0])
    d["charged"] = (d.grp == "charged").astype(float)
    d["w"] = d[pre].mean(axis=1)
    f = rw[(rw.firm == firm) & (rw.period == a0) & rw.fare_med.notna()]
    f = f.assign(v=f.fare_med * f.trips).groupby(["pu", "dro"])[["v", "trips"]].sum()
    return d.merge((f.v / f.trips).rename("fare").reset_index(), on=["pu", "dro"], how="left")


def wls(y: np.ndarray, x: np.ndarray, w: np.ndarray, cl: np.ndarray, absorb: np.ndarray | None = None) -> dict[str, Any]:
    """y = a + b·x（或 absorb 分组固定效应）的 b；聚类稳健标准误，自由度取聚类数 − 1。"""
    y, x, w = (np.asarray(v, float) for v in (y, x, w))
    g = np.zeros(len(y), int) if absorb is None else pd.factorize(absorb)[0]
    sw = np.bincount(g, w)
    yd, xd = (v - (np.bincount(g, w * v) / sw)[g] for v in (y, x))
    sxx = float((w * xd * xd).sum())
    if sxx <= 0:
        raise ValueError("组内没有收费与不收费的对照")
    b = float((w * xd * yd).sum() / sxx)
    c = pd.factorize(cl)[0]
    G = int(c.max()) + 1
    score = np.bincount(c, w * xd * (yd - b * xd))
    se = float(np.sqrt((score ** 2).sum() * G / (G - 1)) / sxx)
    t = float(stats.t.ppf(0.975, G - 1))
    pct = lambda v: 100 * (np.exp(v) - 1)                                 # noqa: E731
    return {"b": b, "se": se, "pct": float(pct(b)), "ci": [float(pct(b - t * se)), float(pct(b + t * se))], "n": len(y), "clusters": G}


def did(d: pd.DataFrame, fe: bool = False) -> dict[str, Any]:
    r = wls(d.y, d.charged, d.w, d.pu, d.pu if fe else None)
    return r | {"charged_routes": int(d.charged.sum()), "trips_share_charged": float(d.w[d.charged == 1].sum() / d.w.sum())}


def weekly_gap(rw: pd.DataFrame, d: pd.DataFrame, firm: str, names: tuple[str, str, str, str] = FIRST) -> pd.DataFrame:
    """每周：收费线路的同比变化减不收费线路的同比变化（百分点，对数）。"""
    x = rw[rw.firm == firm].merge(d[["pu", "dro", "grp"]], on=["pu", "dro"])
    s = np.log(x.groupby(["period", "week", "grp"]).trips.sum().unstack("grp"))
    out = []
    for new, old, lab in ((names[1], names[0], "收费前"), (names[3], names[2], "收费后")):
        yoy = s.loc[new] - s.loc[old]
        out += [{"phase": lab, "week": k if isinstance(k, str) else int(k), "charged_yoy": 100 * v.charged, "free_yoy": 100 * v.free, "gap": 100 * (v.charged - v.free)}
                for k, v in yoy.iterrows()]
    return pd.DataFrame(out)


def fare_quartiles(d: pd.DataFrame) -> pd.DataFrame:
    """按收费前车费分四档，每档订单量相同；档内分别估计。"""
    s = d.dropna(subset=["fare"]).sort_values("fare")
    q = np.minimum((np.cumsum(s.w) - s.w / 2) / s.w.sum() * 4, 3.999).astype(int)
    return pd.DataFrame([{"quartile": k + 1, "fare_min": float(g.fare.min()), "fare_max": float(g.fare.max()), **did(g)}
                         for k, g in s.groupby(q.to_numpy())])


def verdict(coverage: float, fields_ok: bool, gaps: pd.DataFrame, main: dict[str, Any], quart: pd.DataFrame) -> dict[str, Any]:
    pre = gaps[gaps.phase == "收费前"].gap
    lo, hi = quart.iloc[0], quart.iloc[-1]
    c = {"1 数据": bool(fields_ok and coverage >= 0.90), "2 收费前稳定": bool(pre.max() - pre.min() <= 3.0),
         "3 方向与量级": bool(main["pct"] < 0 and main["ci"][1] < 0 and main["pct"] >= -15),
         "4 低价单更敏感": bool(lo.pct < hi.pct and lo.ci[1] < 0)}
    code = "GO" if all(c.values()) else "HOLD" if [k for k, v in c.items() if not v] == ["2 收费前稳定"] else "STOP"
    return {"checks": c, "code": code, "pre_gap_range": float(pre.max() - pre.min())}


def placebo(rw: pd.DataFrame, d: pd.DataFrame, firm: str, early: list[str], late: list[str]) -> dict[str, Any]:
    """收费前的安慰剂：把 late 各周当作“收费后”、early 当作“收费前”，用同一估计方法；真实效应应为零。"""
    x = rw[(rw.firm == firm) & rw.period.isin(["pre0", "pre1"])]
    x = x.assign(cell=np.where(x.week.isin(late), "late", np.where(x.week.isin(early), "early", None)))
    x = x.dropna(subset=["cell"]).assign(cell=lambda v: v.cell + v.period.str[-1])
    w = x.pivot_table(index=["pu", "dro"], columns="cell", values="trips", aggfunc="sum", fill_value=0)
    m = d[["pu", "dro", "charged", "w"]].merge(w.reset_index(), on=["pu", "dro"], how="left").fillna(0.0)
    ln = lambda c: np.log(np.maximum(m[c].to_numpy(float), 0.5))          # noqa: E731
    return wls((ln("late1") - ln("late0")) - (ln("early1") - ln("early0")), m.charged, m.w, m.pu)


def verdict_retry(coverage: float, fields_ok: bool, gaps: pd.DataFrame, main: dict[str, Any], quart: pd.DataFrame, plc: dict[str, Any]) -> dict[str, Any]:
    """最后一次重试：五条须全部满足，否则放弃。"""
    v = verdict(coverage, fields_ok, gaps, main, quart)
    c = v["checks"] | {"5 安慰剂": bool(abs(plc["pct"]) <= 3.0)}
    return {"checks": c, "code": "GO" if all(c.values()) else "DROP", "pre_gap_range": v["pre_gap_range"]}
