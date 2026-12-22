"""统一离散硬分配器（多选择背包）：每行选一个合法动作，在总消耗 ≤ B 下最大化评分总和。

    max Σ_i s[i, x_i]   s.t.  Σ_i C[i, x_i] ≤ B,  mask[i, x_i] = True

- 输入只接收未扣推理价格的分数；每行减去参照分不改变最优解（内部即按 A0 列归一）；
- 先试 λ=0；超支时倍增上界、二分价格，逐行最大化 s − λC（λ 按最大成本归一，C 与 B 等比例缩放不改变结果）；
- 并列：先低耗，再按稳定 ID 哈希与动作哈希（splitmix64），与输入行序无关；
- 从超支解按“每节约一点损失最少”降档，再用余量做正增量升级；与二分可行端一并比较，保留最佳可行解；
- 证书：U = min_{试过的 λ≥0} {λB + Σ_i max_a (s_ia − λC_ia)}，报告 U−L。U−L≈0 才称 CERTIFIED，否则为 HEURISTIC，
  不得写成最优解。证书只约束对应分数目标；
- 无合法动作或最低消耗 > B → INFEASIBLE；所有非参照收益 ≤ 0 时允许全选 A0。
小例用穷举、SciPy MILP 与 LP 松弛对账。
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.v3.errors import AcceptanceError

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_SALT = np.uint64(0x5633315F414C4C4F)  # "V31_ALLO"


def splitmix64(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x).astype(np.uint64) + _GOLD
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@dataclass
class AllocResult:
    status: str
    actions: np.ndarray | None
    objective: float | None = None
    cost: int | None = None
    budget: int = 0
    upper: float | None = None
    gap: float | None = None
    rel_gap: float | None = None
    method: str = ""
    lambda_star: float | None = None          # 原始单位的临界价格（诊断用，推理时不复用）
    n_lambda: int = 0
    repair_rate: float = 0.0
    elapsed_s: float = 0.0
    optimal_claim: str = "NONE"
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("status", "objective", "cost", "budget", "upper", "gap", "rel_gap",
                                              "method", "lambda_star", "n_lambda", "repair_rate", "elapsed_s",
                                              "optimal_claim")}


def _validate(s: np.ndarray, C: np.ndarray, mask: np.ndarray, B: int, row_id: np.ndarray):
    s = np.asarray(s, dtype=np.float64)
    if s.ndim != 2 or not np.isfinite(s).all():
        raise AcceptanceError("分数必须是有限的 N×K 矩阵")
    C = np.asarray(C)
    if not np.issubdtype(C.dtype, np.integer):
        raise AcceptanceError("成本必须是整数点数")
    C = C.astype(np.int64)
    if C.shape != s.shape or (C < 0).any():
        raise AcceptanceError("成本形状不符或含负值")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != s.shape:
        raise AcceptanceError("掩码形状不符")
    if isinstance(B, bool) or int(B) != B or B < 0:
        raise AcceptanceError("预算必须是非负整数")
    rid = np.asarray(row_id, dtype=np.int64)
    if rid.shape != (s.shape[0],) or np.unique(rid).size != rid.size:
        raise AcceptanceError("row_id 必须与行数一致且唯一")
    return s, C, mask, int(B), rid


def recompute(actions: np.ndarray, s: np.ndarray, C: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """独立重算：校验合法性后返回 (分数总和, 总消耗)。"""
    a = np.asarray(actions, dtype=np.int64)
    rows = np.arange(a.size)
    if not np.asarray(mask, bool)[rows, a].all():
        raise AcceptanceError("名单含不合法动作")
    return math.fsum(np.asarray(s, np.float64)[rows, a].tolist()), int(np.asarray(C, np.int64)[rows, a].sum())


class _Problem:
    def __init__(self, s, C, mask, B, rid):
        self.s = s - s[:, [0]]                       # 减参照分：最优解不变
        self.C, self.mask, self.B = C, mask, B
        self.n, self.k = s.shape
        self.cmax = int(C.max()) if C.size else 0
        self.Cn = C / self.cmax if self.cmax > 0 else C.astype(np.float64)
        self.Bn = B / self.cmax if self.cmax > 0 else float(B)
        self.rowkey = splitmix64(rid.astype(np.uint64) ^ _SALT)
        h = splitmix64(self.rowkey[:, None] + np.arange(self.k, dtype=np.uint64)[None, :] * _GOLD)
        # 行内并列：先低耗，再动作哈希
        order = np.lexsort((h, C), axis=1) if self.k else np.zeros((self.n, 0), int)
        self.T = np.empty_like(order)
        np.put_along_axis(self.T, order, np.arange(self.k)[None, :].repeat(self.n, 0), axis=1)
        self.rows = np.arange(self.n)
        self.best_U = math.inf
        self.n_eval = 0

    def choose(self, lam: float) -> np.ndarray:
        v = np.where(self.mask, self.s - lam * self.Cn, -np.inf)
        vmax = v.max(1)
        self.n_eval += 1
        self.best_U = min(self.best_U, lam * self.Bn + math.fsum(vmax.tolist()))
        cand = v == vmax[:, None]
        return np.argmin(np.where(cand, self.T, self.k + 1), axis=1)

    def cost(self, x: np.ndarray) -> int:
        return int(self.C[self.rows, x].sum())

    def obj(self, x: np.ndarray) -> float:
        return math.fsum(self.s[self.rows, x].tolist())

    def _pick(self, valid: np.ndarray, primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
        """每行在 valid 中取 primary 最小者，并列取 secondary 最小者，再按行内并列秩。"""
        p = np.where(valid, primary, np.inf)
        pm = p.min(1)
        c1 = valid & (p == pm[:, None])
        q = np.where(c1, secondary, np.inf)
        c2 = c1 & (q == q.min(1)[:, None])
        return np.argmin(np.where(c2, self.T, self.k + 1), axis=1)

    def downgrade(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        for _ in range(10 * self.k + 10):
            over = self.cost(x) - self.B
            if over <= 0:
                return x
            cs, cc = self.s[self.rows, x], self.C[self.rows, x]
            save = cc[:, None] - self.C
            valid = self.mask & (save > 0)
            ratio = np.where(valid, (cs[:, None] - self.s) / np.where(save > 0, save, 1), np.inf)
            b = self._pick(valid, ratio, -save.astype(np.float64))
            has = valid.any(1)
            r = np.flatnonzero(has)
            rr = ratio[r, b[r]]
            order = r[np.lexsort((self.rowkey[r], rr))]
            sv = save[order, b[order]]
            cut = int(np.searchsorted(np.cumsum(sv), over)) + 1
            take = order[:cut]
            x[take] = b[take]
        if self.cost(x) > self.B:
            raise AcceptanceError("降档修复未能回到预算内")
        return x

    def upgrade(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        for _ in range(500):
            R = self.B - self.cost(x)
            cs, cc = self.s[self.rows, x], self.C[self.rows, x]
            gain = self.s - cs[:, None]
            extra = self.C - cc[:, None]
            valid = self.mask & (gain > 0) & (extra <= R)
            if not valid.any():
                break
            prio = np.where(extra <= 0, np.inf, gain / np.where(extra > 0, extra, 1))
            b = self._pick(valid, -prio, -gain)
            r = np.flatnonzero(valid.any(1))
            order = r[np.lexsort((self.rowkey[r], -gain[r, b[r]], -prio[r, b[r]]))]
            ex = extra[order, b[order]]
            ok = np.cumsum(ex) <= R
            n_ok = int(np.argmin(ok)) if not ok.all() else ok.size
            if n_ok == 0:
                break
            take = order[:n_ok]
            x[take] = b[take]
        return x


def allocate(scores: np.ndarray, C: np.ndarray, mask: np.ndarray, B: int, row_id: np.ndarray,
             max_doublings: int = 60, max_bisections: int = 100) -> AllocResult:
    t0 = time.perf_counter()
    s, C, mask, B, rid = _validate(scores, C, mask, B, row_id)
    n = s.shape[0]
    if (~mask).all(1).any():
        return AllocResult("INFEASIBLE", None, budget=B, notes=["存在没有合法动作的行"], elapsed_s=time.perf_counter() - t0)
    min_cost = int(np.where(mask, C, np.iinfo(np.int64).max).min(1).sum()) if n else 0
    if min_cost > B:
        return AllocResult("INFEASIBLE", None, budget=B, notes=[f"最低总消耗 {min_cost} > B={B}"],
                           elapsed_s=time.perf_counter() - t0)
    P = _Problem(s, C, mask, B, rid)
    x0 = P.choose(0.0)
    if P.cost(x0) <= B:
        x, method, lam, start = x0, "lambda0", 0.0, x0
    else:
        lo, hi, x_lo = 0.0, 1.0, x0
        x_hi = P.choose(hi)
        for _ in range(max_doublings):
            if P.cost(x_hi) <= B:
                break
            lo, x_lo, hi = hi, x_hi, hi * 2
            x_hi = P.choose(hi)
        if P.cost(x_hi) > B:
            raise AcceptanceError("倍增价格仍未回到预算内")
        for _ in range(max_bisections):
            if hi - lo <= 1e-13 * hi:
                break
            mid = (lo + hi) / 2
            xm = P.choose(mid)
            if P.cost(xm) <= B:
                hi, x_hi = mid, xm
            else:
                lo, x_lo = mid, xm
        a = P.upgrade(x_hi)
        b = P.upgrade(P.downgrade(x_lo))
        oa, ob = P.obj(a), P.obj(b)
        if ob > oa or (ob == oa and P.cost(b) < P.cost(a)):
            x, start = b, x_lo
        else:
            x, start = a, x_hi
        method, lam = "bisection+repair", hi
    L = P.obj(x)
    cost = P.cost(x)
    if cost > B or not mask[np.arange(n), x].all():  # 独立复核
        raise AcceptanceError("分配结果超支或含不合法动作")
    U = P.best_U
    gap = U - L
    rel = gap / max(1.0, abs(U))
    claim = "CERTIFIED" if gap <= 1e-9 * max(1.0, abs(U)) else "HEURISTIC"
    ref = math.fsum(s[:, 0].tolist())                 # 还原到输入分数的尺度
    return AllocResult("FEASIBLE", x.astype(np.int64), objective=L + ref, cost=cost, budget=B, upper=U + ref,
                       gap=gap, rel_gap=rel, method=method,
                       lambda_star=(lam / P.cmax if P.cmax else 0.0), n_lambda=P.n_eval,
                       repair_rate=float((x != start).mean()) if n else 0.0,
                       elapsed_s=time.perf_counter() - t0, optimal_claim=claim)


# ---------------------------------------------------------------- 小例精确对账
def solve_enumerate(s: np.ndarray, C: np.ndarray, mask: np.ndarray, B: int) -> tuple[float, np.ndarray | None]:
    s, C, mask = np.asarray(s, float), np.asarray(C, np.int64), np.asarray(mask, bool)
    legal = [np.flatnonzero(mask[i]) for i in range(s.shape[0])]
    if np.prod([len(x) for x in legal], dtype=float) > 2e6:
        raise ValueError("实例过大，不适合穷举")
    best, arg = -math.inf, None
    for combo in itertools.product(*legal):
        c = sum(int(C[i, a]) for i, a in enumerate(combo))
        if c <= B:
            v = math.fsum(s[i, a] for i, a in enumerate(combo))
            if v > best:
                best, arg = v, np.array(combo)
    return best, arg


def _milp(s, C, mask, B, integral: bool):
    from scipy.optimize import Bounds, LinearConstraint, milp

    s, C, mask = np.asarray(s, float), np.asarray(C, float), np.asarray(mask, bool)
    n, k = s.shape
    A_eq = np.zeros((n, n * k))
    for i in range(n):
        A_eq[i, i * k:(i + 1) * k] = 1
    cons = [LinearConstraint(A_eq, 1, 1), LinearConstraint(C.reshape(1, -1), -np.inf, B)]
    res = milp(-s.ravel(), constraints=cons, integrality=np.full(n * k, int(integral)),
               bounds=Bounds(np.zeros(n * k), mask.ravel().astype(float)))
    if res.status != 0:
        return -math.inf, None
    return float(-res.fun), res.x.reshape(n, k)


def solve_milp(s, C, mask, B) -> tuple[float, np.ndarray | None]:
    v, x = _milp(s, C, mask, B, True)
    return v, (None if x is None else x.argmax(1))


def solve_lp(s, C, mask, B) -> float:
    return _milp(s, C, mask, B, False)[0]


def repair_overspend(scores: np.ndarray, C: np.ndarray, mask: np.ndarray, B: int, row_id: np.ndarray,
                     start: np.ndarray) -> np.ndarray:
    """只修复超支：从给定名单按“每节约一点损失最少”降档直到不超支；不做升级。已在预算内则原样返回。"""
    s, C, mask, B, rid = _validate(scores, C, mask, B, row_id)
    x = np.asarray(start, dtype=np.int64)
    if x.shape != (s.shape[0],) or not mask[np.arange(x.size), x].all():
        raise AcceptanceError("起始名单形状不符或含不合法动作")
    if int(np.where(mask, C, np.iinfo(np.int64).max).min(1).sum()) > B:
        raise AcceptanceError("最低总消耗超过预算，无法修复")
    return _Problem(s, C, mask, B, rid).downgrade(x)
