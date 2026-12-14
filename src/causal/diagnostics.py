"""识别诊断：协变量平衡、重叠性、有效样本量、决策不一致人群与 LATE 的一阶段检查。

所有倾向模型只用处理前特征；常数 P(T=1) 作参照。固定一套投放规则再比较估计器，
从而把“换了投放对象”和“换了估计方法”分开；裁剪阈值不按 Test 上最有利的结果挑选。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.causal.policy_value import ess


def ipw_arm_weights(t: np.ndarray, e: np.ndarray) -> np.ndarray:
    return np.where(t == 1, 1.0 / e, 1.0 / (1.0 - e))


def weighted_smd(X: np.ndarray, t: np.ndarray, w: np.ndarray | None, names: list[str]) -> pd.DataFrame:
    """每列加权前后的 SMD；标准化分母固定为未加权两组方差均值的平方根，前后可直接比较。"""
    t = np.asarray(t)
    sd = np.sqrt((X[t == 1].var(axis=0) + X[t == 0].var(axis=0)) / 2)
    out = pd.DataFrame({"feature": names, "smd_raw": (X[t == 1].mean(axis=0) - X[t == 0].mean(axis=0)) / sd})
    if w is not None:
        w1, w0 = w * (t == 1), w * (t == 0)
        m1 = (w1[:, None] * X).sum(axis=0) / w1.sum()
        m0 = (w0[:, None] * X).sum(axis=0) / w0.sum()
        out["smd_weighted"] = (m1 - m0) / sd
    return out


def overlap_summary(e_raw: np.ndarray, t: np.ndarray, clip: tuple[float, float]) -> dict[str, Any]:
    """分臂的原始 e 分位数、裁剪比例、权重尾部与有效样本量。"""
    qs = [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0]
    w = ipw_arm_weights(t, np.clip(e_raw, *clip))
    out: dict[str, Any] = {"clip": list(clip), "clipped_share": float(np.mean((e_raw < clip[0]) | (e_raw > clip[1])))}
    for g, name in ((1, "treated"), (0, "control")):
        m = t == g
        wg = np.sort(w[m])[::-1]
        out[name] = {"n": int(m.sum()), "e_quantiles": dict(zip([str(q) for q in qs], np.quantile(e_raw[m], qs).tolist())),
                     "max_weight": float(wg[0]), "top1pct_weight_share": float(wg[: max(1, len(wg) // 100)].sum() / wg.sum()),
                     "ess": ess(w[m]), "ess_ratio": ess(w[m]) / m.sum()}
    return out


def ess_by_policy(t: np.ndarray, e: np.ndarray, pi: np.ndarray) -> dict[str, float]:
    """策略价值估计实际用到的两部分（触达 × 处理组、未触达 × 对照组）的有效样本量。"""
    a, b = pi * t / e, (1 - pi) * (1 - t) / (1 - e)
    return {"ess_treated_part": ess(a[a > 0]), "n_treated_part": float((a > 0).sum()),
            "ess_untreated_part": ess(b[b > 0]), "n_untreated_part": float((b > 0).sum())}


def disagreement_summary(t: np.ndarray, e: np.ndarray, pi_a: np.ndarray, pi_b: np.ndarray) -> dict[str, Any]:
    """两种策略决策不同的人群：比例、两臂样本量与权重分布。策略差只来自这部分用户。"""
    d = np.abs(pi_b - pi_a)
    m = d > 1e-12
    w = ipw_arm_weights(t, e)
    out: dict[str, Any] = {"share_users": float(m.mean()), "policy_mass_share": float(d.mean()), "n_users": int(m.sum()),
                           "n_treated": int((m & (t == 1)).sum()), "n_control": int((m & (t == 0)).sum())}
    for g, name in ((1, "treated"), (0, "control")):
        mm = m & (t == g)
        if mm.any():
            out[f"ess_{name}"] = ess(d[mm] * w[mm])
            out[f"max_weight_{name}"] = float(w[mm].max())
    return out


def wald_with_weights(y: np.ndarray, d: np.ndarray, t: np.ndarray, e: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """同一组 e(X) 权重、同一目标人群：资格对结果的 ITT、对实际曝光的一阶段，以及两者之比（Wald）。
    比值的 SE 用影响函数（delta 法）；一阶段与 0 无显著差异时不报告点值。"""
    a, b = t / e, (1 - t) / (1 - e)
    sa, sb = a.sum(), b.sum()

    def diff(v):
        m1, m0 = (a * v).sum() / sa, (b * v).sum() / sb
        return float(m1 - m0), a * (v - m1) / sa - b * (v - m0) / sb

    itt, phi_y = diff(y)
    fs, phi_d = diff(d)
    z = norm.ppf(1 - alpha / 2)
    se_itt, se_fs = float(np.sqrt((phi_y ** 2).sum())), float(np.sqrt((phi_d ** 2).sum()))
    out: dict[str, Any] = {"itt": itt, "itt_se": se_itt, "first_stage": fs, "first_stage_se": se_fs,
                           "first_stage_z": fs / se_fs if se_fs > 0 else None}
    if se_fs > 0 and abs(fs) > 3 * se_fs:
        late = itt / fs
        se = float(np.sqrt(((phi_y - late * phi_d) ** 2).sum()) / abs(fs))
        out |= {"late": late, "late_se": se, "late_ci": [late - z * se, late + z * se]}
    else:
        out |= {"late": None, "note": "一阶段与 0 无显著差异，不报告 Wald 点值"}
    return out
