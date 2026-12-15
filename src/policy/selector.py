"""验证集上的全部策略决策。所有函数只接收验证集数组，不接收运行目录，也就无从读取 Test。

- 冠军模型：Model Valid 上 Qini 最高的候选（候选名单来自配置）；
- 预算：fixed 模式取 ab.policy_budget_frac；select_on_validation 模式在 Policy Valid 上按
  V·增量 − C·触达 的净收益从扫描列表（含不投放）中选；
- CUPAC 协变量：Policy Valid 上方差缩减最大的处理前协变量（响应模型得分或单特征）；
- Hillstrom 参照邮件臂：Policy Valid 上实测净收益（相对不发邮件）最高的臂；
- 校准（分箱 + PAVA）、成本档切点、画像阈值：全部在 Policy Valid 上确定。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.experiment.ab_design import cuped_summary, policy_value_hajek, topk_policy
from src.metrics.uplift_metrics import compute_qini_coefficient
from src.optimization.budget_allocator import bin_centers, calibrate_by_bins


@dataclass
class SelectionInputs:
    target: str
    secondary_target: str
    mv: dict[str, pd.DataFrame]          # 目标 → Model Valid（预测分 + nuisance + 标签）
    pv: dict[str, pd.DataFrame]          # 目标 → Policy Valid
    pv_features: pd.DataFrame            # Policy Valid 的处理前特征（与 pv[target] 按 row_id 对齐）
    hill_pv: pd.DataFrame                # Hillstrom Policy Valid（τ̂ + 标签）


def _arrays(df: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    return df[target].to_numpy(dtype=float), df["treatment"].to_numpy(dtype=float)


def select_champion(df: pd.DataFrame, target: str, candidates: list[str]) -> tuple[str, dict[str, float]]:
    y, t = _arrays(df, target)
    avail = [m for m in candidates if m in df.columns]
    if not avail:
        raise ValueError(f"候选模型 {candidates} 都不在预测文件中")
    q = {m: compute_qini_coefficient(y, t, df[m].to_numpy()) for m in avail}
    if "response" in df.columns:
        q["response"] = compute_qini_coefficient(y, t, df["response"].to_numpy())
    return max(avail, key=lambda m: q[m]), q


def budget_table(df: pd.DataFrame, target: str, champ: str, baseline: str, budgets: list[float],
                 value: float, cost: float) -> list[dict[str, Any]]:
    """Policy Valid 上各预算的策略价值（Hájek）、相对同预算基线的差与相对不投放的净收益。"""
    y, t = _arrays(df, target)
    e = df["e_hat"].to_numpy()
    n = len(y)
    v_none = policy_value_hajek(y, t, np.zeros(n), e)["value"]
    rows = []
    for b in budgets:
        vu = policy_value_hajek(y, t, topk_policy(df[champ].to_numpy(), b), e)
        vb = policy_value_hajek(y, t, topk_policy(df[baseline].to_numpy(), b), e)
        d = vu["value"] - vb["value"]
        se = float(np.sqrt(((vu["phi"] - vb["phi"]) ** 2).sum()))
        rows.append({"budget_frac": b, "value_policy": vu["value"], "value_baseline": vb["value"], "diff": d, "se": se,
                     "net_value_vs_none": value * n * (vu["value"] - v_none) - cost * n * b})
    return rows


def select_budget(mode: str, fixed_frac: float, table: list[dict[str, Any]]) -> dict[str, Any]:
    if mode == "fixed":
        return {"budget_fraction": float(fixed_frac), "budget_source": "ab.policy_budget_frac"}
    if mode == "select_on_validation":
        best = max([{"budget_frac": 0.0, "net_value_vs_none": 0.0}] + table, key=lambda r: r["net_value_vs_none"])
        return {"budget_fraction": float(best["budget_frac"]), "budget_source": "policy_valid:max_net_value_incl_no_treatment"}
    raise ValueError(f"未知策略模式 {mode}")


def select_cupac(y: np.ndarray, covariates: dict[str, np.ndarray]) -> dict[str, Any]:
    summ = {k: cuped_summary(y, x) for k, x in covariates.items() if np.std(x) > 0}
    best = max(summ, key=lambda k: summ[k]["variance_reduction"])
    return {"covariate": best, "planned_variance_reduction": summ[best]["variance_reduction"],
            "candidates": {k: v["variance_reduction"] for k, v in summ.items()}}


def select_reference_arm(arm: np.ndarray, spend: np.ndarray, costs: np.ndarray, margin: float,
                         arm_names: list[str]) -> dict[str, Any]:
    """Hillstrom：Policy Valid 上各邮件臂相对不发邮件的实测单客净收益，取最高者作“同预算随机投放”的参照臂。"""
    reward = margin * spend - np.r_[0.0, costs][arm]
    net = {arm_names[j]: float(reward[arm == j + 1].mean() - reward[arm == 0].mean()) for j in range(len(costs))}
    return {"reference_arm": max(net, key=net.get), "arm_net_policy_valid": net}


def select_policy(inp: SelectionInputs, cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    P, ab, tgt = cfg["policy"], cfg["ab"], inp.target
    if P["target"] != tgt:
        raise ValueError(f"policy.target={P['target']} 与 target={tgt} 不一致")
    log: list[dict[str, Any]] = []
    champ, q = select_champion(inp.mv[tgt], tgt, P["candidates"])
    log += [{"stage": "model", "split": "model_valid", "candidate": m, "metric": "qini", "value": v,
             "selected": m == champ, "reason": P["model_rule"] if m == champ else ("baseline" if m == "response" else "lower qini")}
            for m, v in q.items()]
    champ2, q2 = select_champion(inp.mv[inp.secondary_target], inp.secondary_target, P["candidates"])
    log += [{"stage": "model_secondary", "split": "model_valid", "candidate": m, "metric": "qini", "value": v,
             "selected": m == champ2, "reason": P["model_rule"] if m == champ2 else ""} for m, v in q2.items()]

    pv = inp.pv[tgt]
    if not np.array_equal(pv["row_id"].to_numpy(), inp.pv_features["row_id"].to_numpy()):
        raise ValueError("Policy Valid 特征与预测文件行标识不一致")
    Bc = cfg["budget"]["criteo"]
    budgets = sorted(set(map(float, ab["scan_budget_fracs"])) | {float(ab["policy_budget_frac"])})
    tab = budget_table(pv, tgt, champ, P["baseline"], budgets, float(Bc["value_per_visit"]), float(Bc["cost_per_user"]))
    budget = select_budget(P["mode"], ab["policy_budget_frac"], tab)
    log += [{"stage": "budget", "split": "policy_valid", "candidate": r["budget_frac"], "metric": "diff_vs_baseline",
             "value": r["diff"], "selected": r["budget_frac"] == budget["budget_fraction"],
             "reason": budget["budget_source"]} for r in tab]

    y, t = _arrays(pv, tgt)
    feats = [c for c in inp.pv_features.columns if c != "row_id"]
    covs = {"cupac_response_score": pv[P["baseline"]].to_numpy(dtype=float)}
    covs |= {f"single_feature_{f}": inp.pv_features[f].to_numpy(dtype=float) for f in feats}
    cup = select_cupac(y, covs)
    log += [{"stage": "cupac", "split": "policy_valid", "candidate": k, "metric": "variance_reduction", "value": v,
             "selected": k == cup["covariate"], "reason": "max variance reduction" if k == cup["covariate"] else ""}
            for k, v in cup["candidates"].items()]

    H, HB = cfg["data"]["hillstrom"], cfg["budget"]["hillstrom"]
    arm_names = [k for k, v in sorted(H["arms"].items(), key=lambda kv: kv[1]) if v > 0]
    costs = np.array([HB["arm_costs"][a] for a in arm_names])
    hp = inp.hill_pv
    ref = select_reference_arm(hp["arm"].to_numpy(), hp[HB["outcome"]].to_numpy(dtype=float), costs, float(HB["margin"]), arm_names)
    log += [{"stage": "hillstrom_reference_arm", "split": "policy_valid", "candidate": a, "metric": "net_uplift_per_customer",
             "value": v, "selected": a == ref["reference_arm"], "reason": "max observed net uplift" if a == ref["reference_arm"] else ""}
            for a, v in ref["arm_net_policy_valid"].items()]

    e = pv["e_hat"].to_numpy()
    tau = pv[champ].to_numpy()
    cuts, vals = calibrate_by_bins(tau, y, t, e_valid=e)
    centers = bin_centers(tau, cuts)
    ok = np.isfinite(centers)                          # 空箱没有中位数，插值时跳过
    pos = tau >= 0
    seg_cuts = np.quantile(tau[pos], [1 / 3, 2 / 3]) if pos.any() else np.zeros(2)
    decisions = {
        "target": tgt, "mode": P["mode"], "model": champ, "model_rule": P["model_rule"], "model_selection_split": "model_valid",
        "candidates": [m for m in P["candidates"] if m in q], "secondary": {"target": inp.secondary_target, "model": champ2},
        **budget, "baseline": P["baseline"], "tie_rule": P["tie_rule"], "primary_estimator": P["primary_estimator"],
        "selection_split": P["selection_split"], "evaluation_split": P["evaluation_split"],
        "exploratory_budgets": [float(b) for b in ab["scan_budget_fracs"]],
        "cupac": {"covariate": cup["covariate"], "planned_variance_reduction": cup["planned_variance_reduction"],
                  "candidates": cup["candidates"],
                  "definition": ("Train 上拟合的响应模型得分（只依赖处理前 f0–f11）" if cup["covariate"] == "cupac_response_score"
                                 else f"处理前特征 {cup['covariate'].removeprefix('single_feature_')}")},
        "hillstrom": {"reference_arm": ref["reference_arm"]},
        "calibration": {"fit_on": "policy_valid", "bin_cuts": cuts.tolist(), "values": vals.tolist(),
                        "centers": centers[ok].tolist(), "center_values": vals[ok].tolist()},
        "cost_tier_cuts_response_score": np.quantile(pv[P["baseline"]].to_numpy(), [1 / 3, 2 / 3]).tolist(),
        "segments": {"positive_tertile_cuts": [float(c) for c in seg_cuts],
                     "natural_response_median_mu0": float(np.median(pv["mu0_hat"].to_numpy())),
                     "response_score_median": float(np.median(pv[P["baseline"]].to_numpy()))},
        "seed": int(cfg["seed"]),
    }
    return decisions, pd.DataFrame(log)
