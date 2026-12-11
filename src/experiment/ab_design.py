"""线上灰度 A/B：样本量 / MDE 功效计算与 CUPED 方差缩减仿真。

两比例检验（双侧 α，功效 1-β）的每组样本量：
    n = [ z_{1-α/2}·sqrt(2·p̄(1-p̄)) + z_{1-β}·sqrt(p0(1-p0) + p1(1-p1)) ]² / (p1 - p0)²
CUPED（Deng et al. 2013）：Y_cv = Y - θ(X - E[X])，θ* = Cov(Y, X)/Var(X)，
    Var(Y_cv) = Var(Y)(1 - ρ²)，等功效下样本量按同一比例缩减。X 必须是实验前（不受处理影响）的协变量。
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def sample_size_two_proportions(p0: float, p1: float, alpha: float = 0.05, power: float = 0.80) -> int:
    if not (0 < p0 < 1 and 0 < p1 < 1) or p0 == p1:
        raise ValueError("需要 0<p0,p1<1 且 p0≠p1")
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p0 + p1) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / (p1 - p0) ** 2))


def sample_size_means(sigma: float, delta: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """连续指标（方差 σ²，两组等方差）每组样本量 n = 2σ²(z_{1-α/2}+z_{1-β})²/δ²。"""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil(2 * sigma ** 2 * (za + zb) ** 2 / delta ** 2))


def mde_for_n(p0: float, n_per_group: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """给定每组样本量的最小可检测绝对差（正态近似，按 p0 的方差）。"""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return float((za + zb) * np.sqrt(2 * p0 * (1 - p0) / n_per_group))


def experiment_days(n_per_group: int, n_groups: int, daily_users: float, traffic_share_per_group: float) -> float:
    return float(n_per_group / (daily_users * traffic_share_per_group)) if daily_users > 0 else float("inf")


def topk_policy(score: np.ndarray, frac: float) -> np.ndarray:
    """“触达得分前 frac 比例”的策略概率 π_i ∈ [0, 1]。

    跨越切点的并列得分组按比例分摊（组内每人 π = 该组落在切点以内的比例），因此 Σπ = frac·N 精确成立，
    与 Uplift@K / 5.1 节预算前沿的并列口径一致；`s >= quantile(s, 1-frac)` 会把整组并列都纳入、触达比例略超预算。
    """
    s = np.asarray(score, dtype=np.float64)
    n = len(s)
    target = frac * n
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    starts = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    share = np.clip((target - starts) / (ends - starts), 0.0, 1.0)
    pi = np.empty(n)
    pi[order] = np.repeat(share, ends - starts)
    return pi


def policy_value_hajek(y: np.ndarray, t: np.ndarray, pi: np.ndarray, e: np.ndarray) -> dict:
    """随机化策略 π 下人群结果率的自归一化（Hájek）逆概率加权估计：

        V(π) = P(π)·Ȳ_w(T=1; π) + (1 - P(π))·Ȳ_w(T=0; 1-π)
        Ȳ_w(T=1; π) = Σ π_i T_i Y_i / e_i  ÷  Σ π_i T_i / e_i
        Ȳ_w(T=0; 1-π) = Σ (1-π_i)(1-T_i) Y_i / (1-e_i)  ÷  Σ (1-π_i)(1-T_i) / (1-e_i)

    P(π) = mean(π) 由策略本身决定（已知量）。e 用交叉拟合的 e(X)：Criteo 由多个处理比例不同的子实验拼接，
    处理比例随 X 变化，常数 P(T=1) 的未归一化 Horvitz-Thompson 会同时高估触达组与未触达组。
    e 取常数时退化为按策略分组的分层均值估计。
    标准误由线性化影响项 φ_i 给出（SE = sqrt(Σφ²)，未计入 e 的估计误差）；两策略之差用 φ 之差，自动计入配对相关。
    """
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    pi = np.asarray(pi, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    p1 = float(pi.mean())
    a = pi * t / e
    b = (1.0 - pi) * (1.0 - t) / (1.0 - e)
    sa, sb = a.sum(), b.sum()
    m1 = float((a * y).sum() / sa) if sa > 0 else 0.0
    m0 = float((b * y).sum() / sb) if sb > 0 else 0.0
    phi = (p1 * a * (y - m1) / sa if sa > 0 else 0.0) + ((1 - p1) * b * (y - m0) / sb if sb > 0 else 0.0)
    phi = np.broadcast_to(phi, y.shape).astype(np.float64)
    return {"value": p1 * m1 + (1 - p1) * m0, "se": float(np.sqrt((phi ** 2).sum())), "phi": phi,
            "p_policy": p1, "mean_treated_part": m1, "mean_untreated_part": m0}


def weighted_group_diff(y: np.ndarray, t: np.ndarray, w: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    """在权重 w（策略概率 π 或 0/1 选择）圈定的人群内，e(X) 加权、各臂自归一化的组间差及线性化 SE：

        τ_w = Σ a_i Y_i / Σ a_i - Σ b_i Y_i / Σ b_i，  a_i = w_i T_i / e_i，b_i = w_i (1-T_i) / (1-e_i)
        φ_i = a_i (Y_i - m1) / Σa - b_i (Y_i - m0) / Σb，SE = sqrt(Σφ²)（未计入 e 的估计误差）
    """
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    a, b = w * t / e, w * (1 - t) / (1 - e)
    sa, sb = a.sum(), b.sum()
    if sa <= 0 or sb <= 0:
        return 0.0, float("nan")
    m1, m0 = (a * y).sum() / sa, (b * y).sum() / sb
    phi = a * (y - m1) / sa - b * (y - m0) / sb
    return float(m1 - m0), float(np.sqrt((phi ** 2).sum()))


def weighted_uplift(y: np.ndarray, t: np.ndarray, w: np.ndarray, e: np.ndarray) -> float:
    """在权重 w（如策略概率 π）圈定的人群内，e(X) 加权的组间差 Ȳ_w(T=1) - Ȳ_w(T=0)。"""
    return weighted_group_diff(y, t, w, e)[0]


def ht_constant_policy_value(y: np.ndarray, t: np.ndarray, pi: np.ndarray, p_treat: float) -> float:
    """旧口径（仅作对照）：常数 P(T=1) 的未归一化 Horvitz-Thompson，(1/N) Σ π(T_i)/P(T_i)·Y_i。"""
    prob = np.where(t == 1, p_treat, 1 - p_treat)
    return float(np.mean(np.where(t == 1, pi, 1 - pi) / prob * y))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    """二项比例的 Wilson 置信区间（用于仿真得到的假阳性率 / 功效）。"""
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(center - half), float(center + half)]


def cuped_theta(y: np.ndarray, x: np.ndarray) -> float:
    xc = x - x.mean()
    return float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: float | None = None, x_mean: float | None = None) -> np.ndarray:
    theta = cuped_theta(y, x) if theta is None else theta
    return y - theta * (x - (x.mean() if x_mean is None else x_mean))


def cuped_summary(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    theta = cuped_theta(y, x)
    adj = cuped_adjust(y, x, theta)
    rho = float(np.corrcoef(y, x)[0, 1])
    v0, v1 = float(y.var(ddof=1)), float(adj.var(ddof=1))
    return {"theta": theta, "rho": rho, "var_raw": v0, "var_cuped": v1, "variance_reduction": 1 - v1 / v0,
            "sample_size_saving": 1 - v1 / v0, "theoretical_reduction_rho2": rho ** 2}


def cuped_simulation(y: np.ndarray, x: np.ndarray, n_sims: int, n_per_group: int, effect_abs: float,
                     seed: int, alpha: float = 0.05) -> dict[str, float]:
    """蒙特卡洛：反复从总体无放回抽两组（各 n_per_group），B 组注入绝对效应 effect_abs（以概率翻转 0→1），
    对比原始差值估计与 CUPED 调整估计的方差、检出率（功效）与 A/A 假阳性率。θ 在合并样本上估计。"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    z = stats.norm.ppf(1 - alpha / 2)
    est = {"raw": [], "cuped": []}
    rej = {"raw": 0, "cuped": 0}
    aa = {"raw": 0, "cuped": 0}
    base0 = y.mean()
    flip_p = effect_abs / max(1 - base0, 1e-12)
    for _ in range(n_sims):
        idx = rng.choice(len(y), 2 * n_per_group, replace=False)
        ya, yb = y[idx[:n_per_group]].copy(), y[idx[n_per_group:]].copy()
        xa, xb = x[idx[:n_per_group]], x[idx[n_per_group:]]
        yb_eff = np.where((yb == 0) & (rng.random(n_per_group) < flip_p), 1.0, yb)
        for label, yb_use, store in (("effect", yb_eff, True), ("aa", yb, False)):
            yy, xx = np.r_[ya, yb_use], np.r_[xa, xb]
            theta = cuped_theta(yy, xx)
            for kind in ("raw", "cuped"):
                ua = ya if kind == "raw" else cuped_adjust(ya, xa, theta, xx.mean())
                ub = yb_use if kind == "raw" else cuped_adjust(yb_use, xb, theta, xx.mean())
                d = ub.mean() - ua.mean()
                se = np.sqrt(ua.var(ddof=1) / len(ua) + ub.var(ddof=1) / len(ub))
                sig = abs(d / se) > z
                if store:
                    est[kind].append(d)
                    rej[kind] += sig
                else:
                    aa[kind] += sig
    var_raw, var_cuped = float(np.var(est["raw"], ddof=1)), float(np.var(est["cuped"], ddof=1))
    ci = {f"aa_false_positive_{k}_ci": wilson_ci(aa[k], n_sims) for k in aa}
    return {"n_sims": n_sims, "n_per_group": n_per_group, "effect_abs": float(effect_abs), **ci,
            "estimator_var_raw": var_raw, "estimator_var_cuped": var_cuped,
            "empirical_variance_reduction": 1 - var_cuped / var_raw,
            "mean_estimate_raw": float(np.mean(est["raw"])), "mean_estimate_cuped": float(np.mean(est["cuped"])),
            "power_raw": rej["raw"] / n_sims, "power_cuped": rej["cuped"] / n_sims,
            "aa_false_positive_raw": aa["raw"] / n_sims, "aa_false_positive_cuped": aa["cuped"] / n_sims}
