"""V4 硬分配器的提速实现：与 `src.v3.allocation.allocate` 逐位一致（名单、目标、上界、证书、价格、修复率），只是更快。

V3 二分价格时每轮都对全部行重算。这里利用三个事实：

1. **冻结**：某行在区间两端选同一动作 a，且 a 对其他每个合法动作的优势在两端都大于舍入余量，则 a 在整个区间内都是浮点意义上的
   严格最优（优势是价格的线性函数，内点不小于两端较小者）。之后只重算未冻结的行，行数大致逐轮减半。
2. **修复只看临界行**：冻结行的换档临界价在区间之外，因此降档（按每点损失升序）与升级（按每点收益降序）时，未冻结行总排在
   它们前面；在未冻结行里已能定下前缀时，结果与全量排序相同，否则逐级放大到全体。
3. **精确求和**：分块做无误差提取后再 `math.fsum`，与逐项 `math.fsum` 同为精确和的正确舍入，数值相同。

并列规则不变：先低耗，再按稳定 ID 哈希与动作哈希；只对真正并列的行计算哈希。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.v3.allocation import _GOLD, _SALT, AllocResult, splitmix64
from src.v3.errors import AcceptanceError

CHUNK = 1 << 16
MARGIN = 1e-13            # 冻结余量（相对 max|s| + 价格）；单次比较的舍入误差约 1e-15 量级
SUM_ERR = 5e-14           # 近似求和的相对误差上界（两两求和约 30 个末位），只用来筛选需要精确计算的价格


# ---------------------------------------------------------------- 精确求和
def _partials(p: np.ndarray, out: list[float]) -> None:
    """无误差提取（Rump）：每次把高位部分精确加总，余下部分继续；最后的零头逐项交给 fsum。"""
    bits = (p.size + 2).bit_length()
    for _ in range(3):
        m = max(float(p.max()), -float(p.min()))
        e = math.frexp(m)[1] + bits
        if m == 0.0:
            return
        if e > 1000:
            break
        sig = math.ldexp(1.0, e)
        q = p + sig
        q -= sig
        out.append(float(q.sum()))
        p = p - q
    out.extend(p[p != 0].tolist())


def exact_sum(x: np.ndarray) -> float:
    """与 `math.fsum(x.tolist())` 相同的正确舍入和。"""
    out: list[float] = []
    for i in range(0, x.size, CHUNK):
        _partials(x[i:i + CHUNK], out)
    return math.fsum(out)


# ---------------------------------------------------------------- 列式视图
@dataclass
class _View:
    """一组行（idx=None 表示全体）的列式数组；lo / hi 是建立该视图时的价格区间。"""
    idx: np.ndarray | None
    S: np.ndarray
    N: np.ndarray
    C: np.ndarray
    M: np.ndarray | None
    ids: np.ndarray
    lo: float = 0.0
    hi: float = math.inf

    @property
    def m(self) -> int:
        return self.S.shape[1]

    def sub(self, keep: np.ndarray, lo: float, hi: float) -> "_View":
        return _View(keep if self.idx is None else self.idx[keep], self.S[:, keep], self.N[:, keep], self.C[:, keep],
                     None if self.M is None else self.M[:, keep], self.ids[keep], lo, hi)

    def tie_wins(self, a: int, b: np.ndarray, r: np.ndarray) -> np.ndarray:
        """行 r 上动作 a 与已选动作 b（下标更小）并列时 a 是否优先：低耗 → 哈希 → 下标。"""
        ca, cb = self.C[a, r], self.C[b, r]
        key = splitmix64(self.ids[r].astype(np.uint64) ^ _SALT)
        ha = splitmix64(key + np.full(1, a, np.uint64) * _GOLD)
        hb = splitmix64(key + b.astype(np.uint64) * _GOLD)
        return (ca < cb) | ((ca == cb) & (ha < hb))

    def choose(self, lam: float) -> tuple[np.ndarray, np.ndarray]:
        """逐行最大化 s − λC，返回 (动作, 最大值)。"""
        x = np.zeros(self.m, dtype=np.int64)
        best = None
        for a in range(self.S.shape[0]):
            v = self.S[a] - lam * self.N[a]
            if self.M is not None:
                v[~self.M[a]] = -np.inf
            if best is None:
                best = v
                continue
            x[v > best] = a
            eq = v == best
            if eq.any():
                r = np.flatnonzero(eq)
                r = r[v[r] > -np.inf]
                if r.size:
                    x[r[self.tie_wins(a, x[r], r)]] = a
            np.maximum(best, v, out=best)
        return x, best

    def unsettled(self, xl: np.ndarray, xh: np.ndarray, lo: float, hi: float, tol: float) -> np.ndarray:
        """仍可能在 [lo, hi] 内改变选择的行。"""
        rows = np.arange(self.m)
        sa, na, ca = self.S[xl, rows], self.N[xl, rows], self.C[xl, rows]
        vl, vh = sa - lo * na, sa - hi * na
        safe = xl == xh
        for b in range(self.S.shape[0]):
            ok = (vl - (self.S[b] - lo * self.N[b]) > tol) & (vh - (self.S[b] - hi * self.N[b]) > tol)
            ok |= (self.S[b] == sa) & (self.C[b] == ca)                 # 完全相同的动作：并列结果与价格无关
            if self.M is not None:
                ok |= ~self.M[b]
            safe &= ok
        return np.flatnonzero(~safe)


class _Fast:
    def __init__(self, s: np.ndarray, C: np.ndarray, mask: np.ndarray, B: int, rid: np.ndarray):
        n, k = s.shape
        self.n, self.k, self.B = n, k, B
        self.cmax = int(C.max()) if C.size else 0
        S = np.empty((k, n))
        N = np.empty((k, n))
        ref = s[:, 0].copy()
        for a in range(k):
            np.subtract(s[:, a], ref, out=S[a])
            if self.cmax > 0:
                np.divide(C[:, a], self.cmax, out=N[a])
            else:
                N[a] = C[:, a]
        self.Bn = B / self.cmax if self.cmax > 0 else float(B)
        self.all = _View(None, S, N, np.ascontiguousarray(C.T), None if mask.all() else np.ascontiguousarray(mask.T), rid)
        self.levels = [self.all]
        self.rows = np.arange(n)

    def cost(self, x: np.ndarray) -> int:
        return int(self.all.C[x, self.rows].sum())

    def obj(self, x: np.ndarray) -> float:
        return exact_sum(self.all.S[x, self.rows])

    def _ladder(self) -> list[_View]:
        """由小到大的若干视图，末位必是全体。"""
        out: list[_View] = []
        for v in reversed(self.levels):
            if v.idx is None or (v.m >= 256 and (not out or v.m >= 8 * out[-1].m)):
                out.append(v)
        return out

    # ---------- 价格二分
    def bisect(self, x0: np.ndarray, best0: np.ndarray, doublings: int, bisections: int) -> tuple[np.ndarray, np.ndarray, float]:
        full = self.all
        absS = np.abs(full.S[0])
        for a in range(1, self.k):
            np.maximum(absS, np.abs(full.S[a]), out=absS)
        sumS, maxS = float(absS.sum()), float(absS.max())
        # 每次求值：(λ, 近似上界, 当时视图序号)
        evals = [(0.0, float(best0.sum()), 0)]
        self.n_eval = 1

        def full_eval(lam: float) -> np.ndarray:
            x, best = full.choose(lam)
            evals.append((lam, lam * self.Bn + float(best.sum()), 0))
            self.n_eval += 1
            return x

        lo, hi, xl = 0.0, 1.0, x0
        xh = full_eval(hi)
        for _ in range(doublings):
            if self.cost(xh) <= self.B:
                break
            lo, xl, hi = hi, xh, hi * 2
            xh = full_eval(hi)
        if self.cost(xh) > self.B:
            raise AcceptanceError("倍增价格仍未回到预算内")
        full.lo, full.hi = lo, hi
        view, fixed = full, xh.copy()                                   # fixed：已冻结行的动作（未冻结处稍后覆盖）
        cost_f, sum_f, price_f = 0, 0.0, 0.0                            # 已冻结行的成本、分数和、归一成本和
        for _ in range(bisections):
            if hi - lo <= 1e-13 * hi:
                break
            if np.count_nonzero(xl == xh) * 4 >= view.m > 0:            # 至少四分之一的行可能冻结才值得压缩
                keep = view.unsettled(xl, xh, lo, hi, MARGIN * (maxS + hi))
                if keep.size * 8 <= view.m * 7:
                    gone = np.ones(view.m, bool)
                    gone[keep] = False
                    g = np.flatnonzero(gone)
                    a = xh[g]
                    cost_f += int(view.C[a, g].sum())
                    sum_f += float(view.S[a, g].sum())
                    price_f += float(view.N[a, g].sum())
                    fixed[g if view.idx is None else view.idx[g]] = a
                    view = view.sub(keep, lo, hi)
                    self.levels.append(view)
                    xl, xh = xl[keep], xh[keep]
            mid = (lo + hi) / 2
            xm, best = view.choose(mid)
            evals.append((mid, mid * self.Bn + (sum_f - mid * price_f) + float(best.sum()), len(self.levels) - 1))
            self.n_eval += 1
            if cost_f + int(view.C[xm, np.arange(view.m)].sum()) <= self.B:
                hi, xh = mid, xm
            else:
                lo, xl = mid, xm
        x_lo, x_hi = fixed, fixed.copy()
        x_lo[slice(None) if view.idx is None else view.idx] = xl
        x_hi[slice(None) if view.idx is None else view.idx] = xh
        self.best_U = self._upper(evals, x_hi, sumS)
        return x_lo, x_hi, hi

    def _upper(self, evals: list[tuple[float, float, int]], x: np.ndarray, sumS: float) -> float:
        """min_λ {λB + Σ max_a}：先用近似值排除不可能最小的价格，其余精确计算。"""
        err = [SUM_ERR * (sumS + lam * (self.n + self.Bn)) for lam, _, _ in evals]
        cut = min(u + e for (_, u, _), e in zip(evals, err))
        cand = [ev for ev, e in zip(evals, err) if ev[1] - e <= cut]
        view = self.levels[min(lv for _, _, lv in cand)]                # 此后冻结的行在这些价格上的最优动作就是最终动作
        if view.idx is None:
            sf = nf = np.zeros(0)
        else:
            rest = np.ones(self.n, bool)
            rest[view.idx] = False
            r = np.flatnonzero(rest)
            sf, nf = self.all.S[x[r], r], self.all.N[x[r], r]
        parts: list[list[float]] = [[] for _ in cand]
        for i in range(0, sf.size, CHUNK):
            sc, nc = sf[i:i + CHUNK], nf[i:i + CHUNK]
            for (lam, _, _), p in zip(cand, parts):
                _partials(sc - lam * nc, p)
        out = math.inf
        for (lam, _, _), p in zip(cand, parts):
            best = view.choose(lam)[1]
            for i in range(0, best.size, CHUNK):
                _partials(best[i:i + CHUNK], p)
            out = min(out, lam * self.Bn + math.fsum(p))
        return out

    # ---------- 修复
    def _best_moves(self, v: _View, x: np.ndarray, R: int | None) -> tuple[np.ndarray, ...]:
        """视图内每行的最佳换档：R 给定为升级（每点收益最大），否则为降档（每点损失最小）。返回 (行, 动作, 主键, 次键, 点数)。"""
        rows = np.arange(v.m)
        xs = x if v.idx is None else x[v.idx]
        cs, cc = v.S[xs, rows], v.C[xs, rows]
        pri, sec = np.full(v.m, np.inf), np.full(v.m, np.inf)           # 两个键都取最小
        act = np.full(v.m, -1, dtype=np.int64)
        pts = np.zeros(v.m, dtype=np.int64)
        for a in range(self.k):
            if R is None:
                d = cc - v.C[a]
                ok = d > 0
            else:
                d = v.C[a] - cc
                ok = (v.S[a] - cs > 0) & (d <= R)
            if v.M is not None:
                ok &= v.M[a]
            r = np.flatnonzero(ok)
            if not r.size:
                continue
            dr = d[r]
            if R is None:
                p, q = (cs[r] - v.S[a, r]) / dr, -dr.astype(np.float64)
            else:
                g = v.S[a, r] - cs[r]
                p, q = -np.where(dr <= 0, np.inf, g / np.where(dr > 0, dr, 1)), -g
            old = act[r] < 0
            win = old | (p < pri[r]) | ((p == pri[r]) & (q < sec[r]))
            tie = ~old & (p == pri[r]) & (q == sec[r])
            if tie.any():
                t = np.flatnonzero(tie)
                win[t] = v.tie_wins(a, act[r[t]], r[t])
            w = r[win]
            act[w], pri[w], sec[w], pts[w] = a, p[win], q[win], dr[win]
        r = np.flatnonzero(act >= 0)
        return r, act[r], pri[r], sec[r], pts[r]

    @staticmethod
    def _head(keys: tuple[np.ndarray, ...], need: int) -> np.ndarray:
        """按 keys（末位为主键）字典序的前 need 个（并列全收），返回有序下标。"""
        pri = keys[-1]
        if need < pri.size:
            t = np.partition(pri, need - 1)[need - 1]
            c = np.flatnonzero(pri <= t)
            return c[np.lexsort(tuple(key[c] for key in keys))]
        return np.lexsort(keys)

    def _apply(self, v: _View, x: np.ndarray, r: np.ndarray, act: np.ndarray) -> None:
        x[r if v.idx is None else v.idx[r]] = act

    def downgrade(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        cost = self.cost(x)
        for _ in range(10 * self.k + 10):
            over = cost - self.B
            if over <= 0:
                return x
            for v in self._ladder():
                r, act, ratio, _, save = self._best_moves(v, x, None)
                if v.idx is not None:                                   # 视图外的行每点损失都更大
                    t = ratio <= v.hi / self.cmax
                    if int(save[t].sum()) < over:
                        continue
                    r, act, ratio, save = r[t], act[t], ratio[t], save[t]
                if r.size:
                    o = self._head((splitmix64(v.ids[r].astype(np.uint64) ^ _SALT), ratio), over)
                    o = o[:int(np.searchsorted(np.cumsum(save[o]), over)) + 1]
                    self._apply(v, x, r[o], act[o])
                    cost -= int(save[o].sum())
                break
        if cost > self.B:
            raise AcceptanceError("降档修复未能回到预算内")
        return x

    def upgrade(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        cost = self.cost(x)
        for _ in range(500):
            R = self.B - cost
            moved = False
            for v in self._ladder():
                r, act, npri, ngain, extra = self._best_moves(v, x, R)
                if v.idx is not None:                                   # 视图外的行每点收益都更小
                    t = -npri >= v.lo / self.cmax
                    r, act, npri, ngain, extra = r[t], act[t], npri[t], ngain[t], extra[t]
                if not r.size:
                    continue
                free = extra <= 0
                need = int(free.sum()) + R - int(extra[free].sum()) + 1
                o = self._head((splitmix64(v.ids[r].astype(np.uint64) ^ _SALT), ngain, npri), need)
                ok = np.cumsum(extra[o]) <= R
                if ok.all() and v.idx is not None:
                    continue                                            # 前缀没有在视图内截止：放大视图
                n_ok = ok.size if ok.all() else int(np.argmin(ok))
                if n_ok:
                    o = o[:n_ok]
                    self._apply(v, x, r[o], act[o])
                    cost += int(extra[o].sum())
                    moved = True
                break
            if not moved:
                break
        return x


def _validate(scores: Any, C: Any, mask: Any, B: Any, row_id: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """与 V3 相同的输入规则；ID 已严格递增时不再排序查重。"""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or not np.isfinite(s).all():
        raise AcceptanceError("分数必须是有限的 N×K 矩阵")
    C = np.asarray(C)
    if not np.issubdtype(C.dtype, np.integer):
        raise AcceptanceError("成本必须是整数点数")
    C = C.astype(np.int64, copy=False)
    if C.shape != s.shape or (C.size and int(C.min()) < 0):
        raise AcceptanceError("成本形状不符或含负值")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != s.shape:
        raise AcceptanceError("掩码形状不符")
    if isinstance(B, bool) or int(B) != B or B < 0:
        raise AcceptanceError("预算必须是非负整数")
    rid = np.asarray(row_id, dtype=np.int64)
    if rid.shape != (s.shape[0],) or not ((rid[1:] > rid[:-1]).all() or np.unique(rid).size == rid.size):
        raise AcceptanceError("row_id 必须与行数一致且唯一")
    return s, C, mask, int(B), rid


def allocate(scores: np.ndarray, C: np.ndarray, mask: np.ndarray, B: int, row_id: np.ndarray, max_doublings: int = 60,
             max_bisections: int = 100) -> AllocResult:
    """接口与返回值同 `src.v3.allocation.allocate`；除 elapsed_s 外逐位一致。"""
    t0 = time.perf_counter()
    s, C, mask, B, rid = _validate(scores, C, mask, B, row_id)
    n = s.shape[0]
    P = _Fast(s, C, mask, B, rid)
    V = P.all
    if V.M is not None and not V.M.any(0).all():
        return AllocResult("INFEASIBLE", None, budget=B, notes=["存在没有合法动作的行"], elapsed_s=time.perf_counter() - t0)
    big = np.iinfo(np.int64).max
    min_cost = int((V.C.min(0) if V.M is None else np.where(V.M, V.C, big).min(0)).sum()) if n else 0
    if min_cost > B:
        return AllocResult("INFEASIBLE", None, budget=B, notes=[f"最低总消耗 {min_cost} > B={B}"], elapsed_s=time.perf_counter() - t0)
    x0, best0 = V.choose(0.0)
    if P.cost(x0) <= B:
        x, method, lam, start = x0, "lambda0", 0.0, x0
        U, n_eval = 0.0 * P.Bn + exact_sum(best0), 1
    else:
        x_lo, x_hi, lam = P.bisect(x0, best0, max_doublings, max_bisections)
        a = P.upgrade(x_hi)
        b = P.upgrade(P.downgrade(x_lo))
        oa, ob = P.obj(a), P.obj(b)
        x, start = (b, x_lo) if ob > oa or (ob == oa and P.cost(b) < P.cost(a)) else (a, x_hi)
        method, U, n_eval = "bisection+repair", P.best_U, P.n_eval
    L, cost = P.obj(x), P.cost(x)
    if cost > B or not (V.M is None or V.M[x, P.rows].all()):           # 复核；调用方另有独立整数复算
        raise AcceptanceError("分配结果超支或含不合法动作")
    gap = U - L
    ref = exact_sum(s[:, 0])
    return AllocResult("FEASIBLE", x, objective=L + ref, cost=cost, budget=B, upper=U + ref, gap=gap, rel_gap=gap / max(1.0, abs(U)),
                       method=method, lambda_star=(lam / P.cmax if P.cmax else 0.0), n_lambda=n_eval,
                       repair_rate=float((x != start).mean()) if n else 0.0, elapsed_s=time.perf_counter() - t0,
                       optimal_claim="CERTIFIED" if gap <= 1e-9 * max(1.0, abs(U)) else "HEURISTIC")
