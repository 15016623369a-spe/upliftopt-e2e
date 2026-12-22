"""简单策略与“只需一种邮件”对照。

- A0 全不投；统一组合：Train 各臂平均增量作为每人相同评分，交同一硬分配器；
- Hillstrom 历史购买画像（仅女装 / 仅男装 / 两类都买）组内各臂均值差，空格回退全局臂均值（只作可解释对照）；
- 单动作限制：只保留 A0 + Aj 的掩码，用同一分数、相同绝对 B 重解（严禁按新掩码缩小 B）；
- 动作结构：各臂人数与消耗、旧→新动作切换表（对角线贡献为 0，各格加总等于总体差）；
- 历史回放（只作排错，分数解）：按臂分层打乱五折，训练折算组 × 臂访问均值，留出折按组占比分别解分群与统一 LP。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

GROUP_NAMES = {0: "womens_only", 1: "mens_only", 2: "both", 3: "neither"}


def arm_means(a: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    return np.array([y[a == j].mean() if (a == j).any() else np.nan for j in range(k)])


def uniform_scores(a: np.ndarray, y: np.ndarray, *, k: int, n: int) -> np.ndarray:
    mu = arm_means(np.asarray(a), np.asarray(y, float), k)
    return np.tile(mu - mu[0], (n, 1))


def segment_groups(mens: np.ndarray, womens: np.ndarray) -> np.ndarray:
    m, w = np.asarray(mens) > 0, np.asarray(womens) > 0
    return np.select([w & ~m, m & ~w, m & w], [0, 1, 2], default=3).astype(np.int64)


def segment_scores(grp_train: np.ndarray, a: np.ndarray, y: np.ndarray, grp_target: np.ndarray, *, k: int) -> np.ndarray:
    y = np.asarray(y, float)
    glob = arm_means(a, y, k)
    out = np.empty((len(grp_target), k))
    for g in np.unique(grp_target):
        sel = grp_train == g
        mu = np.array([y[sel & (a == j)].mean() if (sel & (a == j)).any() else glob[j] for j in range(k)])
        out[grp_target == g] = mu - mu[0]
    return out


def restrict(mask: np.ndarray, keep: list[int]) -> np.ndarray:
    m = np.zeros_like(mask, dtype=bool)
    m[:, keep] = mask[:, keep]
    return m


def single_paid_arm(actions: np.ndarray) -> bool:
    used = set(np.unique(actions).tolist()) - {0}
    return len(used) == 1


def arm_usage(actions: np.ndarray, C: np.ndarray, k: int) -> dict[str, Any]:
    rows = np.arange(actions.size)
    spend = C[rows, actions]
    return {"n": np.bincount(actions, minlength=k).tolist(), "share": (np.bincount(actions, minlength=k) / actions.size).tolist(),
            "spend_by_arm": [int(spend[actions == j].sum()) for j in range(k)], "spend": int(spend.sum()),
            "single_paid_arm": single_paid_arm(actions)}


def switch_table(old: np.ndarray, new: np.ndarray, C: np.ndarray, G: np.ndarray, *, k: int) -> pd.DataFrame:
    rows = np.arange(old.size)
    dv = G[rows, new] - G[rows, old]
    dc = C[rows, new] - C[rows, old]
    out = []
    for i in range(k):
        for j in range(k):
            sel = (old == i) & (new == j)
            out.append({"from": f"A{i}", "to": f"A{j}", "n": int(sel.sum()), "cost_diff": int(dc[sel].sum()),
                        "value_per_1000": 0.0 if i == j else float(1000 * dv[sel].sum() / old.size)})
    return pd.DataFrame(out)


def _lp_group(mu: np.ndarray, n_g: np.ndarray, costs: np.ndarray, cap_total: float) -> np.ndarray:
    """max Σ_g n_g Σ_a p_ga μ_ga  s.t.  Σ_g n_g Σ_a p_ga c_a ≤ cap_total，Σ_a p_ga = 1。"""
    from scipy.optimize import linprog

    G, K = mu.shape
    c = -(n_g[:, None] * mu).ravel()
    A_ub = (n_g[:, None] * costs[None, :]).reshape(1, -1)
    A_eq = np.zeros((G, G * K))
    for g in range(G):
        A_eq[g, g * K:(g + 1) * K] = 1
    res = linprog(c, A_ub=A_ub, b_ub=[cap_total], A_eq=A_eq, b_eq=np.ones(G), bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"历史回放 LP 求解失败：{res.message}")
    return res.x.reshape(G, K)


def pilot_replay(grp: np.ndarray, a: np.ndarray, y: np.ndarray, *, costs: list[float], cap: float,
                 seeds: list[int], n_folds: int = 5) -> dict[str, Any]:
    """返回分群 − 统一（每千人）的逐种子差与人数加权均值；分数解，只作排错，不作正式硬策略或调参依据。"""
    from src.v3.crossfit import assign_folds

    grp, a, y = np.asarray(grp), np.asarray(a), np.asarray(y, float)
    k, groups = int(a.max()) + 1, np.unique(grp)
    cvec = np.asarray(costs, float)
    ids = np.arange(a.size, dtype=np.int64)
    per_seed, viol, used = {}, 0.0, {}
    for seed in seeds:
        folds = assign_folds(ids, a, n_folds, seed)
        num, den = 0.0, 0
        for f in range(n_folds):
            tr, ho = folds != f, folds == f
            glob = arm_means(a[tr], y[tr], k)
            mu = np.array([[y[tr & (grp == g) & (a == j)].mean() if (tr & (grp == g) & (a == j)).any() else glob[j]
                            for j in range(k)] for g in groups])
            n_g = np.array([(ho & (grp == g)).sum() for g in groups], float)
            N = n_g.sum()
            P_seg = _lp_group(mu, n_g, cvec, cap * N)
            P_uni = _lp_group(glob[None, :], np.array([N]), cvec, cap * N)[0]
            viol = max(viol, float((n_g[:, None] * P_seg * cvec).sum() - cap * N), float(N * P_uni @ cvec - cap * N))
            gi = np.searchsorted(groups, grp[ho])
            m = mu[gi]
            e_hat = np.bincount(a[ho], minlength=k) / ho.sum()          # 留出折经验臂频率
            ind = np.zeros((ho.sum(), k))
            ind[np.arange(ho.sum()), a[ho]] = 1
            G = m + ind * (y[ho][:, None] - m) / e_hat
            d = ((P_seg[gi] - P_uni[None, :]) * G).sum(1)
            num += d.sum()
            den += ho.sum()
            used[seed] = {"segment_policy": P_seg.round(4).tolist(), "uniform_policy": P_uni.round(4).tolist()}
        per_seed[seed] = 1000 * num / den
    return {"per_seed": per_seed, "mean_diff_per_1000": float(np.mean(list(per_seed.values()))),
            "max_cap_violation": viol, "groups": [GROUP_NAMES.get(int(g), str(g)) for g in groups],
            "policies_last_fold": used}
