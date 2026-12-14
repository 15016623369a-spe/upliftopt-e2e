"""百万级单臂预算分配的拉格朗日对偶求解，以及 24 时段在线预算 Pacing 仿真。

静态对偶：max Σ x_i (v_i - c_i)  s.t. Σ c_i x_i ≤ B，x_i ∈ {0,1}。拉格朗日松弛后每个用户独立决策：
    触达 ⇔ v_i - (1+λ) c_i > 0 ⇔ v_i / c_i > 1 + λ
对 λ ≥ 0 二分，使支出不超过 B 且尽量贴近 B（离散用户导致的剩余 ≤ 一个用户的成本）。v_i = V·τ̂_i（校准后）。

在线 Pacing：一天 24 个时段依次到来，每个时段用当时的 λ_h 做同样的阈值决策，日预算是硬约束（耗尽即停）。
目标消耗曲线 p_h 取参考日（Valid，“前一日”）在 λ0 下的逐时段花费占比——它已经包含日内流量潮汐与人群质量波动；
若按流量占比配速，控制器会在低质量的清晨降低 λ 多投、在高质量的晚高峰反而收紧（实测比静态阈值更差）。
    静态 λ0：参考日上离线求出的对偶阈值，整天不变；
    在线对偶梯度（ODG）：λ_{h+1} = max(0, λ_h + η·(spend_h - target_h)/target_h)，target_h = 剩余预算 × p_h / Σ_{k≥h} p_k；
    PID：e_h = (累计支出 - B·Σ_{k≤h} p_k)/B，λ_{h+1} = max(0, λ0 + Kp·e_h + Ki·Σe + Kd·(e_h - e_{h-1}))；
    事后离线基准：看到当日全部候选后运行同一个静态对偶阈值法得到的可行解（不是理论最优；
    净收益最优性由 src/optimization/certificate.py 的对偶上界另行证明）。

补齐语义（V2）：按优先顺序逐个考虑候选，放不下的用户跳过、后面更便宜的用户仍会被考虑（旧版遇到第一个放不下的就停）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- 静态对偶
@dataclass
class DualResult:
    x: np.ndarray
    lam: float
    spend: float
    budget: float
    iterations: int
    seconds: float
    lam_lo: float = 0.0                     # 二分区间下端（spend(λ_lo) > B）；U(λ) 的最小值在 [λ_lo, λ] 内
    fill_passes: int = 0

    @property
    def fit_error(self) -> float:
        """预算贴合误差 (B - 支出)/B。"""
        return (self.budget - self.spend) / self.budget if self.budget > 0 else 0.0


def fill_in_order(order: np.ndarray, costs: np.ndarray, remaining: float, max_passes: int = 64) -> tuple[np.ndarray, float, int]:
    """按 order 的优先顺序逐个装入：放不下的跳过，后面更便宜的仍可装入（等价于逐个判断，向量化实现）。
    每一轮取能连续装下的最长前缀，再剔除装不下的候选；成本只有少数几档时只需几轮。返回 (选中下标, 剩余预算, 轮数)。"""
    c = np.asarray(costs, dtype=np.float64)
    cand = np.asarray(order)
    tol = 1e-12 * max(1.0, abs(remaining))
    taken, passes = [], 0
    while cand.size and remaining > tol and passes < max_passes:
        cand = cand[c[cand] <= remaining + tol]
        if not cand.size:
            break
        k = int(np.searchsorted(np.cumsum(c[cand]), remaining + tol, side="right"))
        taken.append(cand[:k])
        remaining -= float(c[cand[:k]].sum())
        cand = cand[k:]
        passes += 1
    if cand.size and passes >= max_passes:                 # 成本连续分布的极端情形：退回逐个判断
        rest = []
        for i in cand:
            if c[i] <= remaining + tol:
                rest.append(i)
                remaining -= c[i]
        taken.append(np.asarray(rest, dtype=np.int64))
    sel = np.concatenate(taken) if taken else np.empty(0, dtype=np.int64)
    return sel.astype(np.int64), remaining, passes


def dual_threshold_allocation(values: np.ndarray, costs: np.ndarray, budget: float, rel_tol: float = 1e-10,
                              max_iter: int = 200, tiebreak: np.ndarray | None = None) -> DualResult:
    """二分搜索 λ*：x_i = 1{v_i > (1+λ)c_i}，支出 ≤ budget。

    v/c 存在大面积并列时（如分箱校准后的 τ̂），阈值只能整组纳入或排除，预算会剩下一大截；
    因此二分后再按 (v/c 降序, tiebreak 降序) 把剩余预算补给尚未触达的正收益用户——相当于在边际并列组内
    按原始模型得分择优，支出仍 ≤ budget，剩余不超过一个用户的成本。
    """
    t0 = time.perf_counter()
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    if (c <= 0).any():
        raise ValueError("成本必须为正")
    ratio = v / c                                       # 触达 ⇔ ratio > 1 + λ

    def spend(lam: float) -> float:
        return float(c[ratio > 1 + lam].sum())

    it = 0
    lo = 0.0
    if spend(0.0) <= budget:
        lam = 0.0
    else:
        lo, hi = 0.0, max(float(ratio.max()), 1.0)
        while it < max_iter and hi - lo > rel_tol * (1 + hi):
            mid = (lo + hi) / 2
            if spend(mid) > budget:
                lo = mid
            else:
                hi = mid
            it += 1
        lam = hi
    x = (ratio > 1 + lam).astype(np.float64)
    rem = budget - float((c * x).sum())
    cand = np.flatnonzero((x == 0) & (ratio > 1))
    passes = 0
    if cand.size and rem > 0:
        tb = np.zeros(len(v)) if tiebreak is None else np.asarray(tiebreak, dtype=np.float64)
        order = cand[np.lexsort((-tb[cand], -ratio[cand]))]
        sel, _, passes = fill_in_order(order, c, rem)
        x[sel] = 1.0
    return DualResult(x, lam, float((c * x).sum()), float(budget), it, time.perf_counter() - t0, lam_lo=lo, fill_passes=passes)


def equal_cost_ranking(values: np.ndarray, costs: np.ndarray, budget: float) -> np.ndarray:
    """对照：忽略成本差异，按 v_i 从高到低装入预算（只取 v_i > c_i 的人），装不下即停。"""
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    order = np.argsort(-v, kind="stable")
    order = order[v[order] > c[order]]
    cum = np.cumsum(c[order])
    x = np.zeros(len(v))
    x[order[cum <= budget]] = 1.0
    return x


# ---------------------------------------------------------------- 时段与流量构造
def assign_hours(quality: np.ndarray, traffic_weights: np.ndarray, quality_profile: np.ndarray, tilt: float,
                 seed: int, n_bins: int = 50) -> np.ndarray:
    """把用户分配到 24 个时段：P(h | i) ∝ w_h · exp(tilt · u_i · s_h)，u_i 为质量分位 - 0.5。

    同一质量分箱内的用户共用分配概率（向量化）。tilt > 0 时质量分 s_h 高的时段集中更多高价值用户。
    """
    rng = np.random.default_rng(seed)
    w = np.asarray(traffic_weights, dtype=np.float64)
    s = np.asarray(quality_profile, dtype=np.float64)
    n = len(quality)
    rank = np.empty(n)
    rank[np.argsort(quality, kind="stable")] = (np.arange(n) + 0.5) / n
    b = np.minimum((rank * n_bins).astype(int), n_bins - 1)
    hours = np.empty(n, dtype=np.int64)
    for k in range(n_bins):
        m = np.flatnonzero(b == k)
        u = (k + 0.5) / n_bins - 0.5
        p = w * np.exp(tilt * u * s)
        hours[m] = rng.choice(len(w), size=len(m), p=p / p.sum())
    return hours


# ---------------------------------------------------------------- 在线 Pacing
@dataclass
class PacingResult:
    name: str
    x: np.ndarray                  # 是否触达
    lam_path: np.ndarray           # 每个时段使用的 λ_h
    spend_by_hour: np.ndarray
    budget: float

    @property
    def spend(self) -> float:
        return float(self.spend_by_hour.sum())

    @property
    def exhausted_hour(self) -> int | None:
        """累计支出首次达到预算 99.9% 的时段（之后的流量全部错过）；未耗尽为 None。"""
        cum = np.cumsum(self.spend_by_hour)
        hit = np.flatnonzero(cum >= 0.999 * self.budget)
        return int(hit[0]) if hit.size else None


def reference_spend_profile(values: np.ndarray, costs: np.ndarray, hours: np.ndarray, lam: float,
                            n_hours: int = 24) -> np.ndarray:
    """参考日在阈值 λ 下（不设预算上限）的逐时段花费占比，作为在线配速的目标曲线。"""
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    sel = v > (1 + lam) * c
    spend = np.bincount(hours[sel], weights=c[sel], minlength=n_hours)
    if not spend.sum() > 0:                                  # 参考日没有任何正收益花费：回退为均匀曲线
        return np.full(n_hours, 1.0 / n_hours)
    return spend / spend.sum()


def simulate_pacing(values: np.ndarray, costs: np.ndarray, hours: np.ndarray, budget: float,
                    target_profile: np.ndarray, strategy: str, lam0: float, seed: int,
                    eta: float = 0.5, kp: float = 2.0, ki: float = 0.5, kd: float = 0.5) -> PacingResult:
    """逐时段决策；时段内按随机到达顺序逐个处理，放不下的用户跳过（硬约束，永不超预算）。
    target_profile 为目标消耗曲线；全零或非有限时回退为均匀曲线。某时段之后目标全为 0 时，剩余预算不再按曲线约束。"""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    H = len(target_profile)
    fw = np.asarray(target_profile, dtype=np.float64)
    if not (np.isfinite(fw).all() and fw.sum() > 0 and (fw >= 0).all()):
        fw = np.ones(H)
    fw = fw / fw.sum()
    x = np.zeros(len(v))
    spend_h = np.zeros(H)
    lam_path = np.zeros(H)
    lam, remaining, cum_err, prev_err, cum_spend = lam0, budget, 0.0, 0.0, 0.0
    for h in range(H):
        lam_path[h] = lam
        idx = rng.permutation(np.flatnonzero(hours == h))
        take, _, _ = fill_in_order(idx[v[idx] > (1 + lam) * c[idx]], c, max(remaining, 0.0))
        x[take] = 1.0
        spend_h[h] = float(c[take].sum())
        remaining -= spend_h[h]
        cum_spend += spend_h[h]
        if strategy == "static":
            continue
        if strategy == "odg":
            denom = fw[h:].sum()
            target_h = (remaining + spend_h[h]) * fw[h] / denom if denom > 0 else remaining + spend_h[h]
            if target_h > 0:
                lam = max(0.0, lam + eta * (spend_h[h] - target_h) / target_h)
        elif strategy == "pid":
            err = (cum_spend - budget * fw[:h + 1].sum()) / budget if budget > 0 else 0.0
            cum_err += err
            lam = max(0.0, lam0 + kp * err + ki * cum_err + kd * (err - prev_err))
            prev_err = err
        else:
            raise ValueError(f"未知策略 {strategy}")
    return PacingResult(strategy, x, lam_path, spend_h, float(budget))
