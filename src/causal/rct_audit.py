"""RCT 随机化质量审计：SRM、逐特征 SMD / KS 平衡性、ITT 与 IV-LATE（Wald）估计。

LATE 的识别前提（Criteo 单边不依从：对照组不可能曝光）
1. 随机分配 T 独立于潜在结果与潜在曝光（RCT 保证）；
2. 排他性：T 只通过曝光 D 影响结果（广告只有展示了才可能起作用）；
3. 单调性：不存在“分到处理组反而不曝光、分到对照组反而曝光”的人（对照组曝光率为 0，天然满足）；
4. 第一阶段非零：依从率 P(D=1|T=1) - P(D=1|T=0) > 0。
在此前提下 LATE = ITT / 依从率 = 被实际曝光的依从者（Compliers）的平均处理效应。
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def srm_test(counts: Sequence[float], expected_ratio: Sequence[float]) -> dict[str, float]:
    """样本比例失衡（Sample Ratio Mismatch）卡方拟合优度检验。"""
    obs = np.asarray(counts, dtype=float)
    exp_ratio = np.asarray(expected_ratio, dtype=float)
    exp = obs.sum() * exp_ratio / exp_ratio.sum()
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=len(obs) - 1))
    return {"observed": obs.tolist(), "observed_ratio": (obs / obs.sum()).tolist(),
            "expected_ratio": (exp_ratio / exp_ratio.sum()).tolist(), "chi2": chi2, "p_value": p}


def smd(x_t: np.ndarray, x_c: np.ndarray) -> float:
    """标准化均值差 SMD = (μ_T - μ_C) / sqrt((σ²_T + σ²_C)/2)。"""
    x_t = np.asarray(x_t, dtype=np.float64)
    x_c = np.asarray(x_c, dtype=np.float64)
    pooled = np.sqrt((x_t.var(ddof=1) + x_c.var(ddof=1)) / 2)
    return float((x_t.mean() - x_c.mean()) / pooled) if pooled > 0 else 0.0


def covariate_balance(df: pd.DataFrame, features: Sequence[str], t_col: str, threshold: float = 0.05,
                      t_value: int = 1, c_value: int = 0) -> pd.DataFrame:
    """逐特征 SMD 与两样本 KS 统计量。"""
    tm, cm = df[t_col].to_numpy() == t_value, df[t_col].to_numpy() == c_value
    se = float(np.sqrt(1 / tm.sum() + 1 / cm.sum()))          # 零假设下 SMD 的近似标准误
    rows = []
    for f in features:
        x = df[f].to_numpy(dtype=np.float64)
        ks = stats.ks_2samp(x[tm], x[cm], method="asymp")
        d = smd(x[tm], x[cm])
        rows.append({"feature": f, "mean_t": x[tm].mean(), "mean_c": x[cm].mean(), "smd": d, "smd_se": se,
                     "smd_z": d / se, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)})
    out = pd.DataFrame(rows)
    out["balanced"] = out["smd"].abs() < threshold
    return out


def diff_in_means(y: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """ITT = Ȳ_{T=1} - Ȳ_{T=0}，Welch 标准误与正态近似 CI。"""
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t)
    y1, y0 = y[t == 1], y[t == 0]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"estimate": float(est), "se": float(se), "ci_low": float(est - z * se), "ci_high": float(est + z * se),
            "mean_t": float(y1.mean()), "mean_c": float(y0.mean()), "relative_lift": float(est / y0.mean()) if y0.mean() > 0 else None,
            "p_value": float(2 * stats.norm.sf(abs(est / se))) if se > 0 else None}


def wald_late(y: np.ndarray, t: np.ndarray, d: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """IV-LATE（Wald 估计量）= ITT_Y / ITT_D，标准误用影响函数（delta 法）：

        SE(β) = sqrt( Var_T(Y - βD)/n_T + Var_C(Y - βD)/n_C ) / ITT_D
    """
    y = np.asarray(y, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    t = np.asarray(t)
    itt_y = diff_in_means(y, t, alpha)
    itt_d = diff_in_means(d, t, alpha)
    compliance = itt_d["estimate"]
    if compliance <= 0:
        raise ValueError("依从率 ≤ 0，第一阶段无效，LATE 不可识别")
    beta = itt_y["estimate"] / compliance
    resid = y - beta * d
    se = np.sqrt(resid[t == 1].var(ddof=1) / (t == 1).sum() + resid[t == 0].var(ddof=1) / (t == 0).sum()) / compliance
    z = stats.norm.ppf(1 - alpha / 2)
    return {"late": float(beta), "se": float(se), "ci_low": float(beta - z * se), "ci_high": float(beta + z * se),
            "itt": itt_y["estimate"], "compliance_rate": float(compliance),
            "exposure_rate_t": itt_d["mean_t"], "exposure_rate_c": itt_d["mean_c"],
            "late_over_itt": float(beta / itt_y["estimate"]) if itt_y["estimate"] != 0 else None}


def crossfit_propensity(X: np.ndarray, t: np.ndarray, params: dict, seed: int, n_jobs: int,
                        clip: tuple[float, float] = (0.05, 0.95)) -> tuple[np.ndarray, dict]:
    """审计用 K 折交叉拟合倾向得分：每行的 e(X) 来自没见过该行的 LightGBM 模型（固定迭代数，不用该行所在折早停）。

    只用于第 1 节的加权 ITT / LATE 校正，不参与任何 uplift 模型的拟合或选择。
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    p = dict(params)
    k = int(p.pop("n_folds"))
    rng = np.random.default_rng(seed)
    fold = np.empty(len(t), dtype=np.int64)
    for g in (0, 1):                                   # 按 T 分层分折
        idx = rng.permutation(np.flatnonzero(t == g))
        fold[idx] = np.arange(len(idx)) % k
    e = np.empty(len(t))
    for f in range(k):
        tr = fold != f
        m = lgb.LGBMClassifier(**p, random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True, force_col_wise=True)
        m.fit(X[tr], t[tr])
        e[~tr] = m.predict_proba(X[~tr])[:, 1]
    info = {"n_folds": k, "oof_auc": float(roc_auc_score(t, e)), "e_mean": float(e.mean()), "e_min": float(e.min()),
            "e_max": float(e.max()), "clip": list(clip), "clipped_share": float(np.mean((e < clip[0]) | (e > clip[1]))),
            **{f"lgbm_{kk}": v for kk, v in p.items()}}
    return np.clip(e, *clip), info


def hajek_diff_with_phi(y: np.ndarray, t: np.ndarray, e: np.ndarray) -> tuple[float, np.ndarray]:
    """e(X) 加权、各臂自归一化的组间差 Σ(T/e)Y/Σ(T/e) - Σ((1-T)/(1-e))Y/Σ((1-T)/(1-e)) 及其线性化影响项 φ。"""
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    a, b = t / e, (1 - t) / (1 - e)
    m1, m0 = (a * y).sum() / a.sum(), (b * y).sum() / b.sum()
    return float(m1 - m0), a * (y - m1) / a.sum() - b * (y - m0) / b.sum()


def weighted_itt_late(y: np.ndarray, t: np.ndarray, d: np.ndarray, e: np.ndarray, alpha: float = 0.05) -> dict:
    """倾向得分校正版 ITT 与 LATE（Wald）：分子分母都用 e(X) 加权组间差，比值的 SE 用影响函数（delta 法）：

        φ_β = (φ_Y - β·φ_D) / ITT_D，SE(β) = sqrt(Σ φ_β²)
    适用于“随机化只在子实验内部成立、子实验处理比例随 X 不同”的拼接数据；e(X) 估计误差未计入 SE。
    """
    z = stats.norm.ppf(1 - alpha / 2)
    itt_y, phi_y = hajek_diff_with_phi(y, t, e)
    itt_d, phi_d = hajek_diff_with_phi(d, t, e)
    se_y = float(np.sqrt((phi_y ** 2).sum()))
    if itt_d <= 0:
        raise ValueError("加权依从率 ≤ 0，LATE 不可识别")
    beta = itt_y / itt_d
    se_b = float(np.sqrt((((phi_y - beta * phi_d) / itt_d) ** 2).sum()))
    return {"itt": {"estimate": itt_y, "se": se_y, "ci_low": itt_y - z * se_y, "ci_high": itt_y + z * se_y},
            "compliance_rate": itt_d,
            "late": {"estimate": beta, "se": se_b, "ci_low": beta - z * se_b, "ci_high": beta + z * se_b}}


def naive_as_treated(y: np.ndarray, d: np.ndarray) -> dict[str, float]:
    """错误示范：直接比较曝光 vs 未曝光人群（以处理后变量分组），混入了“谁会被曝光”的选择偏差。"""
    y = np.asarray(y, dtype=np.float64)
    d = np.asarray(d)
    return {"rate_exposed": float(y[d == 1].mean()), "rate_unexposed": float(y[d == 0].mean()),
            "naive_diff": float(y[d == 1].mean() - y[d == 0].mean())}


def complier_baseline(y: np.ndarray, t: np.ndarray, d: np.ndarray) -> dict[str, float]:
    """单边不依从下依从者在未处理状态的平均结果 E[Y(0)|Complier]，与曝光者的观测率对比可量化选择偏差。

    E[Y·(1-D) | T=1] = E[Y(0)|Never-taker]·P(NT)，E[Y|T=0] = E[Y(0)]，因此
    E[Y(0)|C] = (E[Y|T=0] - E[Y(1-D)|T=1]) / P(C)。
    """
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t)
    d = np.asarray(d, dtype=np.float64)
    p_c = d[t == 1].mean() - d[t == 0].mean()
    y0_c = (y[t == 0].mean() - (y[t == 1] * (1 - d[t == 1])).mean()) / p_c
    y1_c = (y[t == 1] * d[t == 1]).mean() / p_c
    return {"complier_share": float(p_c), "complier_y0": float(y0_c), "complier_y1": float(y1_c),
            "never_taker_y0": float((y[t == 1] * (1 - d[t == 1])).sum() / max((1 - d[t == 1]).sum(), 1))}
