"""同一批用户上两种策略的价值与差值：DM（直接法）、Hájek（自归一化加权）、DR（AIPW 双重稳健）。

符号：T 为随机分组（投放资格），e = P(T=1|X)，m0 / m1 为两种处理状态下的条件结果均值（样本外预测），
π_A / π_B 为两种策略给用户分配投放资格的概率（A = 基线 Response，B = 冻结的 Uplift 策略）。

    A1_i = m1_i + T_i (Y_i - m1_i) / e_i,     A0_i = m0_i + (1-T_i)(Y_i - m0_i) / (1-e_i)
    V_DR(π) = mean[A0 + π (A1 - A0)],          Δ_DR = mean[(π_B - π_A)(A1 - A0)]
    V_DM(π) = mean[m0 + π (m1 - m0)]           （只用结果模型，风险是外推偏差）
    V_Hájek(π)：各臂按策略质量与 1/e 加权后自归一化（src/experiment/ab_design.policy_value_hajek）

DR 在一致性、可交换性、重叠性成立时，倾向模型与结果模型有一个正确即可一致；两者都错、存在未测混杂
或重叠性不足时同样会偏离真值。SE 为独立行近似：差值的逐行贡献直接配对，未计入 nuisance 的估计误差。
两种策略做出相同决策的用户对差值贡献为零。
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from src.experiment.ab_design import policy_value_hajek


class EstimationError(ValueError):
    """输入不合法或策略在某一臂上没有观测支持，估计不可得。"""


def _validate(y, t, e, pi_a, pi_b, m0=None, m1=None) -> list[np.ndarray]:
    arrs = [np.asarray(x, dtype=np.float64) for x in (y, t, e, pi_a, pi_b)]
    if m0 is not None:
        arrs += [np.asarray(m0, dtype=np.float64), np.asarray(m1, dtype=np.float64)]
    if any(a.ndim != 1 for a in arrs):
        raise EstimationError("所有输入必须是一维数组")
    n = len(arrs[0])
    if n < 2 or any(len(a) != n for a in arrs):
        raise EstimationError("样本量不足或数组长度不一致")
    if any(not np.isfinite(a).all() for a in arrs):
        raise EstimationError("输入含缺失或非有限值")
    t = arrs[1]
    if not np.isin(t, [0, 1]).all() or np.unique(t).size != 2:
        raise EstimationError("需要处理组与对照组同时存在的二元分组")
    if np.any((arrs[2] <= 0) | (arrs[2] >= 1)):
        raise EstimationError("倾向得分必须在 (0, 1) 内")
    if any(np.any((p < 0) | (p > 1)) for p in (arrs[3], arrs[4])):
        raise EstimationError("策略概率必须在 [0, 1] 内")
    return arrs


def _pack(va: float, vb: float, contrib: np.ndarray, pi_a: np.ndarray, pi_b: np.ndarray, alpha: float) -> dict[str, Any]:
    n = len(contrib)
    delta = float(vb - va)
    se = float(contrib.std(ddof=1) / np.sqrt(n)) if np.any(contrib != contrib[0]) else 0.0
    z = norm.ppf(1 - alpha / 2)
    return {"value_a": float(va), "value_b": float(vb), "delta": delta, "se": se,
            "ci_low": delta - z * se, "ci_high": delta + z * se,
            "relative_delta": delta / va if abs(va) > 1e-12 else None,
            "incremental_count": n * delta, "n": n,
            "mean_abs_policy_difference": float(np.abs(pi_b - pi_a).mean()), "status": "ok"}


def dr_pair(y, t, e, m0, m1, pi_a, pi_b, alpha: float = 0.05) -> dict[str, Any]:
    y, t, e, pi_a, pi_b, m0, m1 = _validate(y, t, e, pi_a, pi_b, m0, m1)
    a1 = m1 + t * (y - m1) / e
    a0 = m0 + (1 - t) * (y - m0) / (1 - e)
    tau = a1 - a0
    d = (pi_b - pi_a) * tau
    out = _pack(float((a0 + pi_a * tau).mean()), float((a0 + pi_b * tau).mean()), d, pi_a, pi_b, alpha)
    out["delta"] = float(d.mean())                     # 与 value_b − value_a 数学相同，取逐行均值避免舍入差
    return out


def aipw_ate(y, t, e, m0, m1) -> float:
    """AIPW 平均效应 = DR 下“全部投放 − 全部不投放”。"""
    n = len(np.asarray(y))
    return dr_pair(y, t, e, m0, m1, np.zeros(n), np.ones(n))["delta"]


def dm_pair(m0, m1, pi_a, pi_b, alpha: float = 0.05) -> dict[str, Any]:
    m0, m1 = np.asarray(m0, dtype=np.float64), np.asarray(m1, dtype=np.float64)
    pi_a, pi_b = np.asarray(pi_a, dtype=np.float64), np.asarray(pi_b, dtype=np.float64)
    if not (len(m0) == len(m1) == len(pi_a) == len(pi_b)) or len(m0) < 2:
        raise EstimationError("长度不一致")
    tau = m1 - m0
    out = _pack(float((m0 + pi_a * tau).mean()), float((m0 + pi_b * tau).mean()), (pi_b - pi_a) * tau, pi_a, pi_b, alpha)
    out["note"] = "SE 只含协变量抽样波动，不含结果模型误差"
    return out


def hajek_pair(y, t, e, pi_a, pi_b, alpha: float = 0.05) -> dict[str, Any]:
    """Hájek：某一部分（触达 / 未触达）有正的策略质量却没有对应臂的观测时，返回不可估计，绝不静默填 0。"""
    y, t, e, pi_a, pi_b = _validate(y, t, e, pi_a, pi_b)
    for name, pi in (("A", pi_a), ("B", pi_b)):
        if pi.sum() > 0 and (pi * t).sum() == 0:
            raise EstimationError(f"策略 {name} 的触达部分在处理组没有观测支持")
        if (1 - pi).sum() > 0 and ((1 - pi) * (1 - t)).sum() == 0:
            raise EstimationError(f"策略 {name} 的未触达部分在对照组没有观测支持")
    va, vb = policy_value_hajek(y, t, pi_a, e), policy_value_hajek(y, t, pi_b, e)
    out = _pack(va["value"], vb["value"], vb["phi"] - va["phi"], pi_a, pi_b, alpha)
    out["se"] = float(np.sqrt(((vb["phi"] - va["phi"]) ** 2).sum()))   # 线性化影响项配对（与 06 一致）
    z = norm.ppf(1 - alpha / 2)
    out["ci_low"], out["ci_high"] = out["delta"] - z * out["se"], out["delta"] + z * out["se"]
    return out


def safe_pair(fn, *args, **kw) -> dict[str, Any]:
    """把不可估计的情形写成带原因的状态行，而不是抛错中断整张表。"""
    try:
        return fn(*args, **kw)
    except EstimationError as exc:
        return {"status": "not_estimable", "reason": str(exc)}


def ess(w) -> float:
    """有效样本量 (Σw)² / Σw²。"""
    w = np.asarray(w, dtype=np.float64)
    s2 = float((w ** 2).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0
