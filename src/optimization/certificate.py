"""单臂离散预算分配的最优性证书、局部替换修复与精确基准。

问题：max Σ x_i (v_i - c_i)  s.t. Σ c_i x_i ≤ B，x_i ∈ {0,1}（v 为预测增量价值，c 为触达成本）。
按 v/c 装入预算只能保证“花完钱”，异质成本下一般不是净收益最优；反例（B = 0.030）：
    A：v = 0.050, c = 0.020（净 0.030，v/c = 2.5）  B：v = 0.069, c = 0.030（净 0.039，v/c = 2.3）
阈值法先选 A，剩余 0.010 装不下 B，净 0.030；枚举最优只选 B，净 0.039。

证书：任意 λ ≥ 0 给出上界 U(λ) = λB + Σ max(0, v_i - (1+λ)c_i) ≥ OPT（拉格朗日弱对偶）；任意可行整数解 x 给出
下界 L = Σ x_i (v_i - c_i)。L ≤ OPT ≤ U(λ)，报告绝对差与相对差 (U - L) / max(|U|, ε)。U 关于 λ 是凸的，
次梯度为 B - spend(λ)，因此最小值落在阈值二分的区间 [λ_lo, λ_hi] 内（预算不紧时 λ = 0）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _check(v, c, x=None) -> tuple[np.ndarray, ...]:
    v, c = np.asarray(v, dtype=np.float64), np.asarray(c, dtype=np.float64)
    if v.ndim != 1 or v.shape != c.shape:
        raise ValueError("Invalid shape")
    if not (np.isfinite(v).all() and np.isfinite(c).all()):
        raise ValueError("Non-finite input")
    if np.any(c <= 0):
        raise ValueError("Invalid cost")
    if x is None:
        return v, c
    x = np.asarray(x, dtype=np.float64)
    if x.shape != v.shape or not np.isin(x, [0, 1]).all():
        raise ValueError("Invalid allocation")
    return v, c, x


def upper_bound(v, c, budget: float, lam: float) -> float:
    v, c = _check(v, c)
    if not np.isfinite([budget, lam]).all() or budget < 0 or lam < 0:
        raise ValueError("Invalid budget or multiplier")
    return float(lam * budget + np.maximum(v - (1 + lam) * c, 0).sum())


def net_certificate(v, c, x, budget: float, lam: float, tol: float = 1e-9) -> dict[str, float]:
    """可行解 x 的净收益下界、λ 处的对偶上界与差距；负差距（上界低于可行解）立即报错。"""
    v, c, x = _check(v, c, x)
    if not np.isfinite([budget, lam]).all() or budget < 0 or lam < 0:
        raise ValueError("Invalid budget or multiplier")
    spend = float(x @ c)
    if spend > budget + tol:
        raise ValueError("Infeasible allocation")
    lower = float(x @ (v - c))
    upper = upper_bound(v, c, budget, lam)
    if upper < lower - tol:
        raise ArithmeticError("Upper bound below feasible objective")
    gap = max(upper - lower, 0.0)
    return {"spend": spend, "remaining_budget": float(budget - spend), "lower": lower, "upper": upper, "lambda": float(lam),
            "abs_gap": gap, "rel_gap": gap / max(abs(upper), 1e-12),
            "no_positive_opportunity": bool(upper <= tol and lower <= tol)}


def best_certificate(v, c, x, budget: float, lambdas) -> dict[str, float]:
    """在若干候选 λ（含 0）中取最紧的上界。"""
    lams = sorted({0.0, *(float(l) for l in lambdas if np.isfinite(l) and l >= 0)})
    certs = [net_certificate(v, c, x, budget, lam) for lam in lams]
    return min(certs, key=lambda r: r["upper"])


@dataclass
class SwapResult:
    x: np.ndarray
    rounds: int
    gain: float
    seconds: float
    moves: list[dict[str, Any]] = field(default_factory=list)


def local_swap_improve(v, c, x, budget: float, pool: int = 256, max_rounds: int = 200, tol: float = 1e-12) -> SwapResult:
    """在阈值附近做单点替换 / 补入：每轮从已选中净收益最低的 pool 人与未选中净收益最高的 pool 人中，
    找“换出 i、换入 j”（或只换入 j）里净收益提升最大且支出可行的一步；没有正提升即停止。只会让解变好。"""
    t0 = time.perf_counter()
    v, c, x = _check(v, c, x)
    x = x.copy()
    net = v - c
    spend = float(x @ c)
    if spend > budget + 1e-9:
        raise ValueError("Infeasible allocation")
    total, moves, r = 0.0, [], 0
    for r in range(max_rounds):
        slack = budget - spend
        sel, uns = np.flatnonzero(x == 1), np.flatnonzero((x == 0) & (net > 0))
        if uns.size == 0:
            break
        uns = uns[np.argsort(-net[uns], kind="stable")[:pool]]
        best_gain, best = tol, None
        add_ok = c[uns] <= slack + 1e-12
        if add_ok.any():
            j = uns[add_ok][np.argmax(net[uns[add_ok]])]
            if net[j] > best_gain:
                best_gain, best = float(net[j]), (None, j)
        if sel.size:
            out = sel[np.argsort(net[sel], kind="stable")[:pool]]
            gain = net[uns][None, :] - net[out][:, None]
            feas = (c[uns][None, :] - c[out][:, None]) <= slack + 1e-12
            gain = np.where(feas, gain, -np.inf)
            k = int(np.argmax(gain))
            g = float(gain.flat[k])
            if g > best_gain:
                best_gain, best = g, (out[k // len(uns)], uns[k % len(uns)])
        if best is None:
            break
        i, j = best
        if i is not None:
            x[i] = 0.0
            spend -= c[i]
        x[j] = 1.0
        spend += c[j]
        total += best_gain
        moves.append({"out": None if i is None else int(i), "in": int(j), "gain": best_gain})
    return SwapResult(x, len(moves), total, time.perf_counter() - t0, moves[:20])


def brute_force_optimum(v, c, budget: float) -> tuple[float, np.ndarray]:
    """小规模枚举（n ≤ 20）的精确最优，供测试。"""
    v, c = _check(v, c)
    n = len(v)
    if n > 20:
        raise ValueError("枚举只用于 n ≤ 20")
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
    feasible = masks @ c <= budget + 1e-12
    obj = np.where(feasible, masks @ (v - c), -np.inf)
    k = int(np.argmax(obj))
    return float(obj[k]), masks[k]


def milp_optimum(v, c, budget: float, time_limit: float = 120.0, mip_rel_gap: float = 1e-9) -> dict[str, Any]:
    """HiGHS 混合整数规划（scipy.optimize.milp）作中等规模基准；只考虑净收益为正的用户。
    HiGHS 默认在相对 MIP gap 1e-4 处停止，其可行解可能比启发式解还差，因此把 gap 收紧并同时返回 MIP 对偶界：
    OPT ≤ mip_dual_bound，启发式可行解 ≤ OPT。"""
    from scipy.optimize import Bounds, LinearConstraint, milp

    v, c = _check(v, c)
    pos = np.flatnonzero(v - c > 0)
    t0 = time.perf_counter()
    if pos.size == 0:
        return {"status": "no_positive_opportunity", "objective": 0.0, "seconds": 0.0, "x": np.zeros(len(v))}
    res = milp(-(v[pos] - c[pos]), constraints=LinearConstraint(c[pos][None, :], -np.inf, budget),
               integrality=np.ones(pos.size), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False, "mip_rel_gap": mip_rel_gap})
    x = np.zeros(len(v))
    if res.x is not None:
        x[pos] = np.round(res.x)
    return {"status": res.message, "success": bool(res.success), "objective": float(x @ (v - c)),
            "mip_dual_bound": float(-getattr(res, "mip_dual_bound", np.nan)) if getattr(res, "mip_dual_bound", None) is not None else None,
            "seconds": time.perf_counter() - t0, "x": x}
