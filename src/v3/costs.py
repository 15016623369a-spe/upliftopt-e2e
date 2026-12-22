"""模拟成本（SIMULATED_COST）与预算：N×K 非负整数点数 C 与布尔可行掩码。

- A0 恒可行、成本为 0；ID 只作稳定哈希键，重排输入不改变任何 ID 的成本；
- S1：分区内按加盐哈希序等分三档；S2 / S3：按公共增量代理升序 / 降序分档，哈希破并列；
  余数分给低档；倍率依次作用于基础情景的非零成本，结果必须为整数（配置已校验）；
- Bmax = Σ_i max_{合法 a} C_ia；B = floor(q × Bmax)，用整数分子分母实现。
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from src.v3.config import V3Config
from src.v3.data import salted_hash_order
from src.v3.errors import AcceptanceError


def tiers_from_order(order: np.ndarray, n_tiers: int) -> np.ndarray:
    """order 为按排序键排好的行下标；前若干档多分一个余数（低档优先）。返回每行的档位。"""
    n = order.size
    sizes = np.full(n_tiers, n // n_tiers)
    sizes[:n % n_tiers] += 1
    tier = np.empty(n, dtype=np.int64)
    tier[order] = np.repeat(np.arange(n_tiers), sizes)
    return tier


def cost_matrix(cfg: V3Config, scenario: str, ids: np.ndarray, proxy: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    n, k = ids.size, cfg.n_actions
    costs = cfg.raw["costs"]
    mask = np.ones((n, k), dtype=bool)
    if scenario in costs["base"]:
        return np.tile(np.asarray(costs["base"][scenario], dtype=np.int64), (n, 1)), mask
    if scenario not in costs["tiered"]:
        raise AcceptanceError(f"未知成本情景 {scenario}")
    t = costs["tiered"][scenario]
    base = np.asarray(costs["base"][t["base"]], dtype=np.int64)
    mult = [Fraction(m) for m in t["multipliers"]]
    hash_rank = np.empty(n, dtype=np.int64)
    hash_rank[salted_hash_order(ids, costs["hash_salt"])] = np.arange(n)
    if t["order"] == "hash":
        order = np.argsort(hash_rank, kind="stable")
    else:
        if proxy is None:
            raise AcceptanceError(f"情景 {scenario} 需要公共增量代理（M2 产出）")
        p = np.asarray(proxy, dtype=np.float64)
        if p.shape != (n,) or not np.isfinite(p).all():
            raise AcceptanceError("增量代理形状不符或含非有限值")
        key = p if t["order"] == "proxy_ascending" else -p
        order = np.lexsort((hash_rank, key))
    tier = tiers_from_order(order, len(mult))
    table = np.array([[int(m * c) for c in base] for m in mult], dtype=np.int64)
    for m, row in zip(mult, table):
        if any(Fraction(m) * int(c) != r for c, r in zip(base, row)):
            raise AcceptanceError("倍率后的成本不是整数")
    return table[tier], mask


def bmax(C: np.ndarray, mask: np.ndarray) -> int:
    if not mask[:, 0].all() or (C[:, 0] != 0).any():
        raise AcceptanceError("A0 必须恒可行且成本为 0")
    if (C < 0).any():
        raise AcceptanceError("成本必须非负")
    return int(np.where(mask, C, 0).max(axis=1).sum())


def budget_points(bmax_points: int, q_pct: int) -> int:
    return int(bmax_points) * int(q_pct) // 100


def scenario_max_points(cfg: V3Config, scenario: str) -> int:
    """场景固定最大点数（与数据无关）：基础情景取最大成本；分档情景再乘最大倍率。用于 P1 / D1 的成本归一。"""
    costs = cfg.raw["costs"]
    if scenario in costs["base"]:
        return int(max(costs["base"][scenario]))
    if scenario not in costs["tiered"]:
        raise AcceptanceError(f"未知成本情景 {scenario}")
    t = costs["tiered"][scenario]
    v = max(costs["base"][t["base"]]) * max(Fraction(m) for m in t["multipliers"])
    if v.denominator != 1:
        raise AcceptanceError("最大点数不是整数")
    return int(v)
