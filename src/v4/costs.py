"""V4 模拟成本（SIMULATED_COST）：复用 V3 的分档与破并列规则。

S0 三臂 [0,12,6]、五臂 [0,10,20,30,40]；EQ 付费臂等于最高价；REV 颠倒付费顺序；S1 / S2 / S3 按哈希、公共模型最大非参照增量
升序、降序分三档，倍率 1/2、1、3/2。训练分区用 OOF 代理，其他分区用冻结的训练折集成，跨方法共享；生成一次后冻结，
不因预算变化重分档。Bmax = Σᵢ maxₐ Cᵢₐ（合法动作）；B = (Bmax × q) // 100；单动作限臂前算 B。
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

from src.v3 import costs as K3
from src.v3.data import salted_hash_order
from src.v3.errors import AcceptanceError


def _table(cfg: Any, arms: int) -> dict[str, list[int]]:
    return cfg.raw["costs"]["three_arm" if arms == 3 else "five_arm"]


def scenarios(cfg: Any) -> list[str]:
    return [*cfg.raw["costs"]["five_arm"], *cfg.raw["costs"]["tiered"]]


def is_proxy(cfg: Any, scenario: str) -> bool:
    return cfg.raw["costs"]["tiered"].get(scenario, "").startswith("proxy")


def cost_matrix(cfg: Any, scenario: str, ids: np.ndarray, *, arms: int, proxy: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    n = ids.size
    co = cfg.raw["costs"]
    tab = _table(cfg, arms)
    mask = np.ones((n, arms), dtype=bool)
    if scenario in tab:
        return np.tile(np.asarray(tab[scenario], dtype=np.int64), (n, 1)), mask
    if scenario not in co["tiered"]:
        raise AcceptanceError(f"未知成本情景 {scenario}")
    base = np.asarray(tab["S0"], dtype=np.int64)
    mult = [Fraction(m) for m in co["multipliers"]]
    hash_rank = np.empty(n, dtype=np.int64)
    hash_rank[salted_hash_order(ids, co["hash_salt"])] = np.arange(n)
    kind = co["tiered"][scenario]
    if kind == "hash":
        order = np.argsort(hash_rank, kind="stable")
    else:
        if proxy is None:
            raise AcceptanceError(f"情景 {scenario} 需要公共增量代理（M2 公共模型）")
        p = np.asarray(proxy, dtype=np.float64)
        if p.shape != (n,) or not np.isfinite(p).all():
            raise AcceptanceError("增量代理形状不符或含非有限值")
        order = np.lexsort((hash_rank, p if kind == "proxy_ascending" else -p))
    tier = K3.tiers_from_order(order, len(mult))
    table = np.array([[int(m * c) for c in base] for m in mult], dtype=np.int64)
    if any((m * int(c)).denominator != 1 for m in mult for c in base):
        raise AcceptanceError("倍率后的成本不是整数")
    return table[tier], mask


def budget(C: np.ndarray, mask: np.ndarray, q: int, restrict_to: np.ndarray | None = None) -> int:
    """B 由完整合法动作集计算；restrict_to（单动作限臂）只影响求解，不得缩小 B。"""
    return K3.budget_points(K3.bmax(C, mask), int(q))


def scenario_max(cfg: Any, scenario: str, arms: int) -> int:
    tab = _table(cfg, arms)
    if scenario in tab:
        return int(max(tab[scenario]))
    return int(max(tab["S0"]) * max(Fraction(m) for m in cfg.raw["costs"]["multipliers"]))
