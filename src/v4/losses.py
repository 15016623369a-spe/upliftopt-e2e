"""V4 决策损失的解析性质（供测试与诊断使用）。

S = meanᵢ Σₐ pᵢₐ gᵢₐ（软层价值），H = meanᵢ Σₐ hᵢₐ gᵢₐ（同批同分硬名单价值，h 停梯度）。
MB-Gap 每档的决策项：−S + β·relu(S − H − ε)²。仅对 S 的导数为 α[−1 + 2β·max(0, S − H − ε)]：
该正则只是重加权软梯度，不是离散求解器的精确反传；导数变正时优化会压低 S。
偏差诊断界：|S − H| ≤ meanᵢ[(maxₐ gᵢₐ − minₐ gᵢₐ) × (1 − pᵢ,hᵢ)]（只在合法臂上取极值；单热且同名单时为零）。
"""
from __future__ import annotations

import numpy as np


def gap_term(S: float, H: float, beta: float, epsilon: float) -> float:
    return -S + beta * max(0.0, S - H - epsilon) ** 2


def dS_coefficient(S: float, H: float, alpha: float, beta: float, epsilon: float) -> float:
    """决策项对 S 的导数（h 停梯度）：α[−1 + 2β·max(0, S−H−ε)]。> 0 即“反向”（压低 S）。"""
    return alpha * (-1.0 + 2.0 * beta * max(0.0, S - H - epsilon))


def soft_hard_values(p: np.ndarray, h: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    rows = np.arange(h.size)
    return float((p * g).sum(1).mean()), float(g[rows, h].mean())


def gap_bound(p: np.ndarray, h: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    """|S − H| 的上界：逐行减去已选臂，剩余概率乘合法臂上 g 的极差，再平均。"""
    mask = np.ones_like(g, dtype=bool) if mask is None else mask
    rows = np.arange(h.size)
    gmax = np.where(mask, g, -np.inf).max(1)
    gmin = np.where(mask, g, np.inf).min(1)
    return float(((gmax - gmin) * (1.0 - p[rows, h])).mean())
