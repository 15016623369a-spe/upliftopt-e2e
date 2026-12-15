"""两种同人数策略的决策分歧分解：差值来自谁被换入、谁被换出。

ψ_i 为 AIPW 伪结果（逐用户的 DR 增益），d_i = π_B,i − π_A,i。每个用户的投放概率质量拆成四组（每行权重和为 1）：
    共同选中 min(π_A, π_B)    B 新增 w+ = max(d, 0)    B 放弃 w− = max(−d, 0)    共同未选 1 − max(π_A, π_B)
共同选中与共同未选在配对差中相消，于是 N·Δ_DR = Σ w+ ψ − Σ w− ψ。同人数时 Σ w+ = Σ w−（交换量相等）。
组内均值是概率质量加权的平均 DR 增益，是观察到的组间平均，不是每个用户的真实反事实。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.causal.policy_value import _tie_structure, ess, weighted_topk_shares

GROUPS = ("common", "switch_in", "switch_out", "neither")


def aipw_psi(y, t, e, m0, m1) -> np.ndarray:
    y, t, e, m0, m1 = (np.asarray(v, dtype=np.float64) for v in (y, t, e, m0, m1))
    return m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)


def group_weights(pa: np.ndarray, pb: np.ndarray) -> dict[str, np.ndarray]:
    d = pb - pa
    w = {"common": np.minimum(pa, pb), "switch_in": np.maximum(d, 0.0), "switch_out": np.maximum(-d, 0.0),
         "neither": 1.0 - np.maximum(pa, pb)}
    if not np.allclose(sum(w.values()), 1.0, atol=1e-12):
        raise ArithmeticError("四组权重之和不为 1")
    return w


def decompose(psi: np.ndarray, pa: np.ndarray, pb: np.ndarray, t: np.ndarray, e: np.ndarray,
              extras: dict[str, np.ndarray], min_arm_n: int = 30) -> tuple[list[dict], dict]:
    """返回 (逐组统计, 汇总)。extras 为需要加权平均的附加列（如响应得分、预测增益）。"""
    n = len(psi)
    W = group_weights(pa, pb)
    rows, warnings = [], []
    for g in GROUPS:
        w = W[g]
        nz = w > 0
        mass = float(w.sum())
        r: dict[str, Any] = {"group": g, "mass": mass, "mass_share": mass / n, "n_nonzero": int(nz.sum()),
                             "n_treated": int((nz & (t == 1)).sum()), "n_control": int((nz & (t == 0)).sum()),
                             "ess": ess(w[nz]) if nz.any() else 0.0,
                             "ess_treated_ipw": ess((w * t / e)[nz & (t == 1)]) if (nz & (t == 1)).any() else 0.0,
                             "ess_control_ipw": ess((w * (1 - t) / (1 - e))[nz & (t == 0)]) if (nz & (t == 0)).any() else 0.0}
        if mass > 0:
            m = float((w * psi).sum() / mass)
            r |= {"psi_mean": m, "psi_mean_se": float(np.sqrt((w ** 2 * (psi - m) ** 2).sum()) / mass),
                  **{f"{k}_mean": float((w * v).sum() / mass) for k, v in extras.items()}, "status": "ok"}
        else:
            r |= {"psi_mean": None, "psi_mean_se": None, **{f"{k}_mean": None for k in extras}, "status": "not_estimable"}
        sign = {"switch_in": 1.0, "switch_out": -1.0}.get(g, 0.0)
        r["contribution"] = sign * float((w * psi).sum()) / n       # 共同选中 / 共同未选在配对差中相消
        if g in ("switch_in", "switch_out") and mass > 0 and min(r["n_treated"], r["n_control"]) < min_arm_n:
            warnings.append(f"{g} 组某一臂只有 {min(r['n_treated'], r['n_control'])} 人，支持不足")
        rows.append(r)
    by = {r["group"]: r for r in rows}
    total = by["switch_in"]["contribution"] + by["switch_out"]["contribution"]
    d = pb - pa
    summ = {"n": n, "total_dr_diff": total, "total_dr_count": total * n,
            "contrib_in": by["switch_in"]["contribution"], "contrib_out": by["switch_out"]["contribution"],
            "swap_mass_in": by["switch_in"]["mass"], "swap_mass_out": by["switch_out"]["mass"],
            "mean_abs_policy_difference": float(np.abs(d).mean()),
            "common_share_of_b_selected": by["common"]["mass"] / float(pb.sum()) if pb.sum() > 0 else None,
            "gap_mean_in_minus_out": (by["switch_in"]["psi_mean"] - by["switch_out"]["psi_mean"])
            if by["switch_in"]["psi_mean"] is not None and by["switch_out"]["psi_mean"] is not None else None,
            "warnings": warnings}
    return rows, summ


def bootstrap_gap(psi, score_a, score_b, budgets, n_boot: int, seed: int, alpha: float = 0.05) -> dict[str, Any]:
    """换入贡献、换出机会成本及两组平均 DR 增益之差的配对 Bootstrap：同一组重抽样用户上，按重抽样权重为两个模型
    分别重算前 B% 的切点与并列份额（等价于把每个用户复制相应次数后取前 B%）。nuisance 预测视为固定。"""
    from src.metrics.uplift_metrics import bootstrap_p_value, mc_error, percentile_ci

    psi = np.asarray(psi, dtype=np.float64)
    n = len(psi)
    st = {k: _tie_structure(s) for k, s in (("a", score_a), ("b", score_b))}
    keys = ("contrib_in", "contrib_out", "total", "mean_in", "mean_out", "gap_mean")
    smp = {b: {k: np.empty(n_boot) for k in keys} for b in budgets}
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        W = w.sum()
        gw = {k: np.bincount(gid, weights=w[o], minlength=ng) for k, (o, gid, ng) in st.items()}
        for b in budgets:
            pi = {}
            for k, (o, gid, _) in st.items():
                p = np.empty(n)
                p[o] = weighted_topk_shares(gw[k], b)[gid]
                pi[k] = p
            d = pi["b"] - pi["a"]
            wi, wo = w * np.maximum(d, 0), w * np.maximum(-d, 0)
            si, so = wi @ psi, wo @ psi
            mi, mo = si / wi.sum() if wi.sum() > 0 else np.nan, so / wo.sum() if wo.sum() > 0 else np.nan
            for k, v in zip(keys, (si / W, -so / W, (si - so) / W, mi, mo, mi - mo)):
                smp[b][k][i] = v
    out = {"n_boot": n_boot, "seconds": round(time.perf_counter() - t0, 1), "budgets": {}}
    for b in budgets:
        out["budgets"][b] = {}
        for k in keys:
            s = smp[b][k]
            lo, hi = percentile_ci(s, alpha)
            p = bootstrap_p_value(s)
            out["budgets"][b][k] = {"ci_low": lo, "ci_high": hi, "sd": float(np.nanstd(s, ddof=1)), "p_value": p,
                                    "ci_mc_halfwidth": mc_error(s, p, alpha)["ci_endpoint_mc_halfwidth"]}
    return out
