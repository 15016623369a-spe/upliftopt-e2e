"""公共离线评价器（所有方法共用，固定不调）。

    Γ[i,a] = m[i,a] + 1[A_i=a] (Y_i − m[i,a]) / e[i,a]
    g[i,a] = Γ[i,a] − Γ[i,0]
    V(π)   = mean_i Σ_a π[i,a] Γ[i,a]
    Δ(P,Q) = 1000 × mean_i Σ_a (P[i,a] − Q[i,a]) Γ[i,a]

π 为动作分布或硬名单 one-hot。g 只供训练与评价，不得进入策略输入。Γ 可以超出 [0, 1]。
可行动作缺支持（e=0）时停止因果推断；被掩码的动作 Γ 记 0，不做 0/0。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.v3.errors import AcceptanceError

ROW_TOL = 1e-9


def onehot(actions: np.ndarray, k: int) -> np.ndarray:
    a = np.asarray(actions, dtype=np.int64)
    out = np.zeros((a.size, k))
    out[np.arange(a.size), a] = 1.0
    return out


def _finite(name: str, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise AcceptanceError(f"{name} 含非有限值")
    return x


def gamma(m: np.ndarray, A: np.ndarray, Y: np.ndarray, E: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    m, Y, E = _finite("m", m), _finite("Y", Y), _finite("e", E)
    A = np.asarray(A, dtype=np.int64)
    n, k = m.shape
    if E.shape != (n, k) or Y.shape != (n,) or A.shape != (n,):
        raise AcceptanceError("m、e、A、Y 形状不一致")
    mask = np.ones((n, k), bool) if mask is None else np.asarray(mask, bool)
    if not mask[:, 0].all():
        raise AcceptanceError("参照动作 A0 必须恒可行")
    if (E[mask] <= 0).any() or (E > 1).any() or (E < 0).any():
        raise AcceptanceError("可行动作缺支持（e≤0）或概率越界，停止因果推断")
    rows = np.arange(n)
    if not mask[rows, A].all():
        raise AcceptanceError("日志动作不在可行集中")
    safe = np.where(mask, E, 1.0)
    ind = np.zeros((n, k))
    ind[rows, A] = 1.0
    G = m + ind * (Y[:, None] - m) / safe
    return np.where(mask, G, 0.0)


def g_matrix(G: np.ndarray) -> np.ndarray:
    return G - G[:, [0]]


def check_policy(pi: np.ndarray, k: int, mask: np.ndarray | None = None) -> np.ndarray:
    pi = _finite("π", pi)
    if pi.ndim != 2 or pi.shape[1] != k:
        raise AcceptanceError("策略形状不符")
    if (pi < -ROW_TOL).any() or (np.abs(pi.sum(1) - 1) > ROW_TOL).any():
        raise AcceptanceError("策略每行必须是概率分布（非负、和为 1）")
    if mask is not None and (pi[~np.asarray(mask, bool)] > 0).any():
        raise AcceptanceError("策略在不可行动作上有概率")
    return pi


def policy_value(pi: np.ndarray, G: np.ndarray, mask: np.ndarray | None = None) -> float:
    pi = check_policy(pi, G.shape[1], mask)
    return float((pi * G).sum(1).mean())


def delta_per_1000(P: np.ndarray, Q: np.ndarray, G: np.ndarray, mask: np.ndarray | None = None) -> float:
    P, Q = check_policy(P, G.shape[1], mask), check_policy(Q, G.shape[1], mask)
    return float(1000.0 * ((P - Q) * G).sum(1).mean())


def estimates(pi: np.ndarray, m: np.ndarray, A: np.ndarray, Y: np.ndarray, E: np.ndarray,
              mask: np.ndarray | None = None) -> dict[str, float]:
    G = gamma(m, A, Y, E, mask)
    pi = check_policy(pi, G.shape[1], mask)
    rows = np.arange(len(A))
    A = np.asarray(A, dtype=np.int64)
    w = pi[rows, A] / E[rows, A]
    return {"dr": float((pi * G).sum(1).mean()), "dm": float((pi * m).sum(1).mean()),
            "ipw": float((w * np.asarray(Y, dtype=np.float64)).mean())}


def diagnostics(pi: np.ndarray, A: np.ndarray, Y: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    """每臂样本、策略匹配次数与匹配正例、权重分位、ESS=(Σw)²/Σw²，w=π[i,A_i]/e[i,A_i]。无匹配标不可估。"""
    A = np.asarray(A, dtype=np.int64)
    Y = np.asarray(Y)
    pi = check_policy(pi, E.shape[1])
    rows = np.arange(A.size)
    w = pi[rows, A] / E[rows, A]
    hit = pi[rows, A] > 0
    q = np.quantile(w, [0.5, 0.9, 0.99]) if w.size else [np.nan] * 3
    s2 = float((w ** 2).sum())
    return {"n": int(A.size), "arm_n": np.bincount(A, minlength=E.shape[1]).tolist(), "matches": int(hit.sum()),
            "match_positives": int(Y[hit].sum()), "estimable": bool(hit.any()),
            "ess": float(w.sum() ** 2 / s2) if s2 > 0 else None,
            "w_p50": float(q[0]), "w_p90": float(q[1]), "w_p99": float(q[2]), "w_max": float(w.max()) if w.size else None}
