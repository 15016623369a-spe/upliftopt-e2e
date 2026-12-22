"""V4 统一分配器：调用提速求解器 `src.v4.fast_allocation.allocate`（与 V3 求解器逐位一致），加独立整数复算、ID 全覆盖、证书分级与小批精确对账。

- 原始分数只交一次，不重复扣价格；流式打分可分块，但预算与价格全批共享（这里总是整批求解）；
- 写名单前以独立整数运算复算动作合法性、费用、ID 全覆盖与唯一；
- L > U 超容差立即失败；仅 U − L ≤ 1e−9×max(1,|U|) 标 CERTIFIED，其余 HEURISTIC；证书只说明该分数的求解质量。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.v3 import allocation as AL
from src.v3 import costs as K3
from src.v3.errors import AcceptanceError
from src.v4 import fast_allocation as FA

TOL = 1e-9


def budget(C: np.ndarray, M: np.ndarray, q: int) -> int:
    return K3.budget_points(K3.bmax(C, M), int(q))


def verify_list(actions: np.ndarray, C: np.ndarray, M: np.ndarray, B: int, row_id: np.ndarray, expected_ids: np.ndarray) -> int:
    """独立整数复算：ID 全覆盖且唯一、动作合法、总费用 ≤ B。返回总费用。"""
    a = np.asarray(actions, dtype=np.int64)
    rid, exp = np.asarray(row_id, np.int64), np.asarray(expected_ids, np.int64)
    rising = bool((rid[1:] > rid[:-1]).all())                          # 已严格递增即唯一，不必排序
    if not (rising or rid.size == np.unique(rid).size) or not (np.array_equal(rid, exp) or np.array_equal(np.sort(rid), np.sort(exp))):
        raise AcceptanceError("名单 ID 未全覆盖或重复")
    if a.shape != rid.shape or (a < 0).any() or (a >= C.shape[1]).any():
        raise AcceptanceError("名单含越界动作")
    rows = np.arange(a.size)
    if not np.asarray(M, bool)[rows, a].all():
        raise AcceptanceError("名单含不合法动作")
    c = np.asarray(C)[rows, a]                                         # 整数累加；可能溢出 int64 时改用任意精度
    top = int(c.max()) if c.size else 0
    spend = int(c.sum()) if top * c.size < 2 ** 63 else sum(c.tolist())
    if spend > int(B):
        raise AcceptanceError(f"名单超支：{spend} > {B}")
    return spend


def solve(scores: np.ndarray, C: np.ndarray, M: np.ndarray, B: int, row_id: np.ndarray) -> dict[str, Any]:
    r = FA.allocate(scores, C, M, int(B), row_id)
    if r.status != "FEASIBLE":
        raise AcceptanceError(f"无可行解：{r.notes}")
    spend = verify_list(r.actions, np.asarray(C), M, B, row_id, row_id)
    L, U = float(r.objective), float(r.upper)
    if L > U + TOL * max(1.0, abs(U)):
        raise AcceptanceError(f"L > U：{L} > {U}（符号、掩码或量纲错误）")
    claim = "CERTIFIED" if U - L <= TOL * max(1.0, abs(U)) else "HEURISTIC"
    return {"actions": r.actions, "objective": L, "upper": U, "gap": U - L, "rel_gap": (U - L) / max(1.0, abs(U)),
            "claim": claim, "spend": spend, "budget": int(B), "method": r.method, "repair_rate": r.repair_rate,
            "lambda_star": r.lambda_star, "elapsed_s": r.elapsed_s}


def small_chain_checks(seed: int, n: int = 48) -> dict[str, Any]:
    """≥40 组小例：可行值 ≤ 穷举 = MILP ≤ LP ≤ U；覆盖零预算、全负、并列、禁用动作、非法输入、行置换与同倍缩放。"""
    rng = np.random.default_rng(seed)
    covered, holds, done = set(), True, 0
    for t in range(n):
        nn_, kk = int(rng.integers(1, 6)), int(rng.integers(2, 5))
        s = rng.integers(-3, 8, (nn_, kk)).astype(float) if t % 2 else rng.normal(size=(nn_, kk))
        if t % 7 == 0:
            s[:, 1:] = -np.abs(s[:, 1:]) - 0.5
            s[:, 0] = 0
            covered.add("all_negative")
        if t % 2:
            covered.add("ties")
        C = rng.integers(0, 5, (nn_, kk))
        C[:, 0] = 0
        M = np.ones((nn_, kk), bool)
        if t % 3 == 0:
            M[:, 1:] = rng.random((nn_, kk - 1)) > 0.3
            covered.add("disabled")
        cap = int(np.where(M, C, 0).max(1).sum())
        B = [0, cap, cap // 2, int(rng.integers(0, cap + 1))][t % 4]
        if B == 0:
            covered.add("zero_budget")
        ids = rng.permutation(1000)[:nn_].astype(np.int64)
        r = solve(s, C, M, B, ids)
        en, mi, lp = AL.solve_enumerate(s, C, M, B)[0], AL.solve_milp(s, C, M, B)[0], AL.solve_lp(s, C, M, B)
        holds &= r["objective"] <= en + 1e-9 and abs(en - mi) <= 1e-7 and mi <= lp + 1e-7 and lp <= r["upper"] + 1e-7
        perm = rng.permutation(nn_)
        rp = solve(s[perm], C[perm], M[perm], B, ids[perm])
        holds &= bool(np.array_equal(rp["actions"], r["actions"][perm]))
        covered.add("permutation")
        rs = solve(s, C * 3, M, B * 3, ids)
        holds &= bool(np.array_equal(rs["actions"], r["actions"]))
        covered.add("scaling")
        done += 1
    try:
        solve(np.zeros((1, 2)), np.array([[0, -1]]), np.ones((1, 2), bool), 1, np.array([1]))
    except AcceptanceError:
        covered.add("illegal_rejected")
    hand = solve(np.array([[0, 6, 7], [0, 5, 9]], float), np.array([[0, 1, 2], [0, 1, 2]]), np.ones((2, 3), bool), 2,
                 np.array([1, 2]))
    return {"n": done, "chain_holds": bool(holds), "covered": sorted(covered),
            "hand": {"actions": hand["actions"].tolist(), "objective": hand["objective"]},
            "chain": "可行值 ≤ 穷举 = MILP ≤ LP ≤ U"}


def reconcile_exact(scores: np.ndarray, C: np.ndarray, M: np.ndarray, q: int, ids: np.ndarray, *, batches: int = 20,
                    rows: int = 40, seed: int = 0) -> dict[str, Any]:
    """预设小批（固定种子）精确重解：启发式目标与 MILP 最优之差，用于判断近似误差是否可能影响排名。"""
    rng = np.random.default_rng(np.random.SeedSequence((seed, 9101)))
    gaps = []
    for _ in range(batches):
        idx = np.sort(rng.choice(ids.size, min(rows, ids.size), replace=False))
        Cb, Mb = C[idx], M[idx]
        Bb = budget(Cb, Mb, q)
        r = solve(scores[idx], Cb, Mb, Bb, ids[idx])
        opt = AL.solve_milp(scores[idx], Cb, Mb, Bb)[0]
        gaps.append((opt - r["objective"]) / idx.size)
    return {"batches": batches, "rows": rows, "max_gap_per_person": float(max(gaps)), "mean_gap_per_person": float(np.mean(gaps))}
