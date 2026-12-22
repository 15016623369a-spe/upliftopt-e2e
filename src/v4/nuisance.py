"""V4 公共评价：每世界每块一套公共结果模型（复用 V3 交叉拟合）与 DR 评价器。

Γᵢₐ = mᵢₐ + 1[Aᵢ=a](Yᵢ − mᵢₐ)/eᵢₐ（传完整 N×K 设计概率矩阵 E），gᵢₐ = Γᵢₐ − Γᵢ₀。训练只用 OOF g，模型输入只有 X。
硬名单 h 的 DR 水平 = meanᵢ Γᵢ,hᵢ；旁列 DM、IPW、命中数与 ESS=(Σw)²/Σw²，w = 1[A=h]/e；零命中标不可估；不裁剪伪结果。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.v3 import dr
from src.v3.crossfit import assign_folds, crossfit
from src.v3.errors import AcceptanceError


def gamma_g(m: np.ndarray, A: np.ndarray, Y: np.ndarray, E: np.ndarray, mask: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    m, E = np.asarray(m, float), np.asarray(E, float)
    if E.shape != m.shape:
        raise AcceptanceError(f"设计概率必须是完整 N×K 矩阵（得到 {E.shape}，期望 {m.shape}）")
    if not np.allclose(E.sum(1), 1.0, atol=1e-12):
        raise AcceptanceError("设计概率每行之和必须为 1")
    G = dr.gamma(m, A, Y, E, mask)
    return G, dr.g_matrix(G)


def gamma_by_id(ids: np.ndarray, m: np.ndarray, A: np.ndarray, Y: np.ndarray, E: np.ndarray) -> dict[int, np.ndarray]:
    G, _ = gamma_g(m, A, Y, E)
    return {int(i): G[j] for j, i in enumerate(np.asarray(ids, np.int64))}


def evaluate_list(h: np.ndarray, m: np.ndarray, A: np.ndarray, Y: np.ndarray, E: np.ndarray) -> dict[str, Any]:
    h, A = np.asarray(h, np.int64), np.asarray(A, np.int64)
    Y = np.asarray(Y, float)
    G, _ = gamma_g(m, A, Y, E)
    rows = np.arange(h.size)
    hit = A == h
    w = hit / E[rows, A]
    s2 = float((w ** 2).sum())
    return {"dr": float(G[rows, h].mean()), "dm": float(np.asarray(m)[rows, h].mean()), "ipw": float((w * Y).mean()),
            "hits": int(hit.sum()), "hit_positives": int(Y[hit].sum()), "estimable": bool(hit.any()),
            "ess": float(w.sum() ** 2 / s2) if s2 > 0 else None, "n": int(h.size)}


def fit_common(ids: np.ndarray, X: np.ndarray, a: np.ndarray, y: np.ndarray, Xmv: np.ndarray, amv: np.ndarray,
               ymv: np.ndarray, others: dict[str, np.ndarray], *, k: int, params: dict[str, Any], seed: int, folds: int,
               smoothing: float) -> dict[str, Any]:
    """Train 内按动作分层五折（seed 3102），逐臂 LightGBM，Model Valid 早停；空训练臂阻断，单类平滑并告警。"""
    for arm in range(k):
        if not (a == arm).any():
            raise AcceptanceError(f"训练集缺臂 A{arm}：空训练臂阻断")
    f = assign_folds(ids, a, folds, seed)
    res = crossfit(ids, X, a, y, f, Xmv, amv, ymv, others, k=k, params=params, seed=seed, smoothing=smoothing)
    res["folds"] = f
    res["warnings"] = [f"fold{i['fold']}/A{i['arm']} 单类：常数 {i['constant']:.6f}" for i in res["info"] if i["single_class"]]
    return res
