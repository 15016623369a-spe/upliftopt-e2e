"""预算约束下的营销资源分配。

单臂（Criteo 广告触达）：按得分排序取前 B%，用 RCT 测试集上该人群的组间真实差值估计增量，
    增量转化数 = (Ȳ_T - Ȳ_C)·n_B，增量 ROI = (V·增量 - C·n_B)/(C·n_B)，iCAC = C·n_B / 增量。
多臂（Hillstrom 邮件）：x_{i,a} ∈ [0,1] 为给用户 i 发策略 a 的概率，求解线性规划
    max Σ_{i,a} v_{i,a}·x_{i,a}
    s.t. Σ_{i,a} c_a·x_{i,a} ≤ B_total          （总预算）
         Σ_a x_{i,a} ≤ 1            ∀i          （单客至多一种策略）
         0 ≤ x_{i,a} ≤ 1
其中 v_{i,a} = margin·τ̂_{i,a} - c_a 为预测的增量净收益。scipy.optimize.linprog(HiGHS) 精确求解；
贪心基线（每人取净收益最高的策略、按净收益/成本排序装填）作为对照，LP 最优值必然 ≥ 贪心。
大规模时用拉格朗日对偶二分（与 LP 的最优值差距不超过一个用户的价值），在小样本上与 LP 交叉验证。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from src.experiment.ab_design import topk_policy, weighted_group_diff
from src.metrics.uplift_metrics import compute_uplift_at_k


# ---------------------------------------------------------------- 单臂预算前沿
def single_arm_frontier(y: np.ndarray, t: np.ndarray, scores: dict[str, np.ndarray], budgets: list[float],
                        value: float, cost: float, alpha: float = 0.05, e: np.ndarray | None = None) -> pd.DataFrame:
    """各策略在不同触达比例下的净增量、增量 ROI、iCAC（含增量的 95% CI）。

    e 为 None：圈中人群内的未加权组间差（处理比例恒定的 RCT 适用）。
    给定 e(X)：圈中人群内 e(X) 加权、各臂自归一化的组间差（处理比例随 X 变化时必须如此，如 Criteo 的子实验拼接），
    触达人群由 topk_policy 给出（并列得分按比例分摊，触达人数精确等于 B·N）。
    增量 = 组间差 × 触达人数，CI 由组间差的 SE 线性放大。
    """
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    rows = []
    for name, s in scores.items():
        if e is None:
            tab = compute_uplift_at_k(y, t, s, k_list=budgets, alpha=alpha)
            est = [(r["k"], r["n"], r["uplift"], r["ci_low"], r["ci_high"]) for _, r in tab.iterrows()]
        else:
            est = []
            for b in budgets:
                pi = topk_policy(s, b)
                tau, se = weighted_group_diff(y, t, pi, e)
                est.append((b, float(pi.sum()), tau, tau - z * se, tau + z * se))
        for k, n_b, up, lo, hi in est:
            inc, inc_lo, inc_hi = up * n_b, lo * n_b, hi * n_b
            spend = cost * n_b
            rows.append({"policy": name, "budget_frac": k, "n_targeted": n_b, "uplift_rate": up,
                         "incremental": inc, "incremental_ci_low": inc_lo, "incremental_ci_high": inc_hi,
                         "cost": spend, "net_value": value * inc - spend,
                         "roi": (value * inc - spend) / spend if spend > 0 else np.nan,
                         "icac": spend / inc if inc > 0 else np.inf})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 多臂 LP
@dataclass
class Allocation:
    x: np.ndarray            # (n, A) 每人每策略的分配概率
    objective: float         # Σ v·x
    spend: float             # Σ c·x
    status: str
    method: str

    @property
    def treated_share(self) -> float:
        return float(self.x.sum() / len(self.x))


def solve_lp_allocation(values: np.ndarray, costs: np.ndarray, budget: float) -> Allocation:
    """HiGHS 精确求解上面的 LP（变量按 i 主序展平为 n·A 维）。"""
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    n, A = v.shape
    if (c <= 0).any():
        raise ValueError("策略成本必须为正")
    rows_budget = sparse.csr_matrix(np.tile(c, n)[None, :])
    rows_user = sparse.kron(sparse.eye(n, format="csr"), sparse.csr_matrix(np.ones((1, A))), format="csr")
    A_ub = sparse.vstack([rows_budget, rows_user], format="csr")
    b_ub = np.r_[budget, np.ones(n)]
    res = linprog(-v.ravel(), A_ub=A_ub, b_ub=b_ub, bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP 求解失败：{res.message}")
    x = np.clip(res.x.reshape(n, A), 0.0, 1.0)
    return Allocation(x, float((v * x).sum()), float((c[None, :] * x).sum()), res.message, "lp_highs")


def greedy_allocation(values: np.ndarray, costs: np.ndarray, budget: float) -> Allocation:
    """贪心基线：每人选净收益最高的策略，按 净收益/成本 降序装入预算（只取正收益，整数解）。"""
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    n, A = v.shape
    best = v.argmax(axis=1)
    gain = v[np.arange(n), best]
    ratio = gain / c[best]
    x = np.zeros_like(v)
    spent = 0.0
    for i in np.argsort(-ratio, kind="stable"):
        if gain[i] <= 0:
            break
        if spent + c[best[i]] <= budget + 1e-12:
            x[i, best[i]] = 1.0
            spent += c[best[i]]
    return Allocation(x, float((v * x).sum()), spent, "ok", "greedy")


def lagrangian_allocation(values: np.ndarray, costs: np.ndarray, budget: float, tol: float = 1e-10,
                          max_iter: int = 200) -> Allocation:
    """拉格朗日对偶：给定 λ，每人选 argmax_a (v_a - λ c_a)（若为正）；二分 λ 使支出不超预算。
    这是 LP 的对偶解，原始解与 LP 最优值的差距至多为一个用户的价值，适合百万级用户。"""
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    n = len(v)

    def assign(lam: float) -> np.ndarray:
        adj = v - lam * c[None, :]
        a = adj.argmax(axis=1)
        x = np.zeros_like(v)
        pos = adj[np.arange(n), a] > 0
        x[np.flatnonzero(pos), a[pos]] = 1.0
        return x

    x0 = assign(0.0)
    if (x0 * c).sum() <= budget:
        return Allocation(x0, float((v * x0).sum()), float((x0 * c).sum()), "budget_not_binding", "lagrangian")
    lo, hi = 0.0, float(np.max(v / c[None, :])) + 1.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        if (assign(mid) * c).sum() > budget:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    x = assign(hi)
    return Allocation(x, float((v * x).sum()), float((x * c).sum()), f"lambda={hi:.6g}", "lagrangian")


# ---------------------------------------------------------------- 离线策略价值（RCT 上的 IPW）
def ipw_policy_value(policy_probs: np.ndarray, arm: np.ndarray, reward: np.ndarray,
                     arm_probs: np.ndarray) -> dict[str, float]:
    """随机化实验中任意（随机化）策略的无偏价值估计：
        V̂(π) = (1/n) Σ_i π(T_i|x_i) / p(T_i) · R_i
    policy_probs: (n, K) 含 “不处理” 在内的各臂概率（每行和为 1）；arm_probs: 设计分配概率 (K,)。"""
    pi = np.asarray(policy_probs, dtype=np.float64)
    a = np.asarray(arm, dtype=np.int64)
    r = np.asarray(reward, dtype=np.float64)
    contrib = pi[np.arange(len(a)), a] / np.asarray(arm_probs)[a] * r
    return {"value": float(contrib.mean()), "se": float(contrib.std(ddof=1) / np.sqrt(len(a)))}


def ipw_policy_uplift(policy_probs: np.ndarray, baseline_probs: np.ndarray, arm: np.ndarray, reward: np.ndarray,
                      arm_probs: np.ndarray) -> dict[str, float]:
    """策略 π 相对基线策略 π0 的增量价值 V̂(π) - V̂(π0)，逐行差分后求均值，因此标准误已计入两者的相关性。"""
    a = np.asarray(arm, dtype=np.int64)
    idx = np.arange(len(a))
    diff = (np.asarray(policy_probs)[idx, a] - np.asarray(baseline_probs)[idx, a]) / np.asarray(arm_probs)[a] * reward
    return {"value": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(a)))}


def policy_matrix(x: np.ndarray) -> np.ndarray:
    """(n, A) 的处理分配 → (n, A+1) 的策略概率，第 0 列为“不处理”。"""
    return np.column_stack([np.clip(1.0 - x.sum(axis=1), 0.0, 1.0), x])


def pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """加权保序回归（Pool Adjacent Violators），输出单调不减序列。"""
    blocks: list[list[float]] = []            # [加权均值, 权重, 覆盖个数]
    for v, w in zip(np.asarray(values, float), np.asarray(weights, float)):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([np.full(int(c), v) for v, _, c in blocks])


def calibrate_by_bins(score_valid: np.ndarray, y_valid: np.ndarray, t_valid: np.ndarray,
                      n_bins: int = 10, e_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """在 Valid 上把预测增益按等频分箱映射为真实组间 uplift，并用 PAVA（按 1/SE² 加权）保序，返回 (切点, 校准值)。
    给定 e_valid 时每箱用 e(X) 加权组间差。只用 Valid，Test 上直接查表，保证决策阈值不偷看测试集。"""
    qs = np.quantile(score_valid, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.searchsorted(qs, score_valid, side="right")
    raw, w = np.empty(n_bins), np.empty(n_bins)
    for k in range(n_bins):
        if e_valid is None:
            tk, ck = (b == k) & (t_valid == 1), (b == k) & (t_valid == 0)
            raw[k] = y_valid[tk].mean() - y_valid[ck].mean()
            w[k] = 1.0 / (y_valid[tk].var(ddof=1) / tk.sum() + y_valid[ck].var(ddof=1) / ck.sum() + 1e-12)
        else:
            raw[k], se = weighted_group_diff(y_valid, t_valid, (b == k).astype(float), e_valid)
            w[k] = 1.0 / (se ** 2 + 1e-12) if np.isfinite(se) else 1e-12   # 空箱（大面积并列时可能出现）几乎不占权重
    return qs, pava(raw, w)


def bin_centers(score_valid: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """每个校准分箱内 Valid 预测分的中位数（供分段线性插值）。"""
    b = np.searchsorted(cuts, score_valid, side="right")
    return np.array([np.median(score_valid[b == k]) if (b == k).any() else np.nan for k in range(len(cuts) + 1)])


def apply_calibration_smooth(score: np.ndarray, centers: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """分段线性插值版校准：在相邻分箱中位数之间线性过渡（两端外推取端值），单调不减且基本连续，
    避免分箱查表带来的大面积并列（对偶阈值与在线配速需要细粒度的价值排序）。"""
    return np.interp(score, centers, vals)


def apply_calibration(score: np.ndarray, cuts: np.ndarray, vals: np.ndarray) -> np.ndarray:
    return vals[np.searchsorted(cuts, score, side="right")]
