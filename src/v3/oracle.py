"""半合成真值评分：用真实 μ* 代替 Γ 给冻结名单打分。

- 报告策略真值、DR 估计减真值、相对 A0 全不投的真值差；
- 整批：以真值为分数、相同预算求可行下界 L 与对偶上界 U，报告每千人遗憾界 1000×[max(0, L−V), U−V]/N；
  U < V 超容差即失败；
- 小批：用相同人均预算精确重解（MILP），报告最优真值减策略真值；
- G0（零效应）各策略真值差与遗憾应为零。单次仿真不主张区间覆盖率。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.v3 import allocation as AL
from src.v3 import costs as K
from src.v3.errors import AcceptanceError

TOL = 1e-9


def check_bounds(V: float, L: float, U: float) -> None:
    if U < V - TOL * max(1.0, abs(V)):
        raise AcceptanceError(f"真值上界 U<V（U={U:.12g}, V={V:.12g}）：证书或符号错误")


def small_batch_rows(n: int, small_batches: int, batch_rows: int, seed: int) -> list[np.ndarray]:
    """小批行号只由种子决定（与标签、真值无关），评价前即可固定。"""
    rng = np.random.default_rng(np.random.SeedSequence((int(seed), 8001)))
    return [np.sort(rng.choice(n, min(batch_rows, n), replace=False)) for _ in range(small_batches)]


def oracle_unit(mu: np.ndarray, scores: np.ndarray, G: np.ndarray, C: np.ndarray, M: np.ndarray, ids: np.ndarray, *,
                q: int, small_batches: int = 20, batch_rows: int = 40, seed: int = 0,
                actions: np.ndarray | None = None, batches: list[np.ndarray] | None = None,
                batch_scores: list[np.ndarray] | None = None) -> dict[str, Any]:
    """scores 可为 None（只给 actions 与小批评分）；batches / batch_scores 给定时用其做小批精确重解。"""
    n = ids.size
    rows = np.arange(n)
    B = K.budget_points(K.bmax(C, M), q)
    if actions is None:
        r = AL.allocate(scores, C, M, B, ids)
        if r.status != "FEASIBLE":
            raise AcceptanceError("策略名单不可行")
        actions = r.actions
    V = math.fsum(mu[rows, actions].tolist())
    V0 = math.fsum(mu[:, 0].tolist())
    opt = AL.allocate(mu, C, M, B, ids)
    L, U = float(opt.objective), float(opt.upper)
    check_bounds(V, L, U)
    if batches is None:
        batches = small_batch_rows(n, small_batches, batch_rows, seed)
    reg = []
    for j, idx in enumerate(batches):
        Cb, Mb, mub = C[idx], M[idx], mu[idx]
        Bb = K.budget_points(K.bmax(Cb, Mb), q)
        sb = batch_scores[j] if batch_scores is not None else scores[idx]
        pol = AL.allocate(sb, Cb, Mb, Bb, ids[idx])
        best, _ = AL.solve_milp(mub, Cb, Mb, Bb)
        reg.append((best - math.fsum(mub[np.arange(idx.size), pol.actions].tolist())) / idx.size)
    return {"n": int(n), "budget": B, "true_value": V / n, "dr_value": float(G[rows, actions].mean()),
            "dr_minus_truth_per_1000": 1000 * (float(G[rows, actions].mean()) - V / n),
            "true_minus_reference_per_1000": 1000 * (V - V0) / n,
            "regret_low_per_1000": 1000 * max(0.0, L - V) / n, "regret_high_per_1000": 1000 * (U - V) / n,
            "oracle_claim": opt.optimal_claim,
            "exact_small_regret_per_1000": 1000 * float(np.mean(reg)) if reg else None,
            "small_batches": len(batches), "batch_rows": int(batches[0].size) if batches else 0, "_actions": actions}
