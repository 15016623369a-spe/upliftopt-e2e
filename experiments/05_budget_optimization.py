"""阶段 5：预算约束下的投放决策。

A. Criteo 单臂效率前沿：触达比例 B ∈ {10%…100%}，Random vs Response vs 冠军 Uplift 模型的
   净增量访问、增量 ROI、iCAC（Test RCT 实测，含 95% CI）。Criteo 由处理比例不同的子实验拼接，处理比例随 X 变化，
   因此触达人群内的增量用交叉拟合 e(X) 加权的组间差（未加权组间差会把全量 ATE 从约 0.77 pp 抬高到约 1.03 pp）。
B. Criteo 单位经济敏感性 V×C：冠军 τ̂ 在 Policy Valid 上分箱 + PAVA 校准为真实 uplift（同样 e(X) 加权，02b 冻结），决策规则 “V·τ̂ > C 才触达”，
   在 Test 上实测净收益相对最优“一刀切”（全投 / 全不投）的提升。
C. Hillstrom 多臂线性规划：v_{i,a} = margin·τ̂_{i,a} - c_a，总预算 + 单客至多一封邮件，HiGHS 精确求解；
   与贪心、拉格朗日对偶、同预算随机投放（参照臂在 Policy Valid 上冻结）和同预算均匀随机投放对比；
   离线价值用 RCT 上的 IPW 无偏估计（相对“不发邮件”）。随机策略的预算只在期望意义上满足。
D. Hillstrom LP 的 毛利率（客单价口径）× 邮件成本 二维敏感性热力图。
E. Criteo 全量 Test（约 280 万用户）+ 三档差异化触达成本（整数最小货币单位）：拉格朗日对偶二分求 λ*，
   报告可行解的净收益下界、对偶上界与差距（最优性证书）、局部替换修复、与“等成本排序”的对比；
   子样本上给出 LP 松弛上界与 HiGHS 混合整数规划的精确最优作基准。
F. 24 时段在线 Pacing 仿真：Policy Valid 作“前一日”校准静态 λ0 与目标消耗曲线，Test 作当日（流量比预测多 25%），
   对比静态 λ0 / 在线对偶梯度 / PID / 事后离线基准（静态可行解，非理论最优）的预算达成率、耗尽时段、预测价值、
   预测净收益与离线增量；另做 12 个场景 × reps 次的压力测试矩阵（流量 ±、质量峰值移动、成本突增、预测噪声、空时段、并列、无正收益）。
所有成本、客单价与仿真构造假设都来自 configs/config.yaml。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.experiment.ab_design import weighted_group_diff
from src.optimization.certificate import best_certificate, local_swap_improve, milp_optimum
from src.optimization.pacing import (assign_hours, dual_threshold_allocation, equal_cost_ranking,
                                     reference_spend_profile, simulate_pacing)
from src.optimization.budget_allocator import (apply_calibration, apply_calibration_smooth, greedy_allocation,
                                               ipw_policy_uplift, lagrangian_allocation, policy_matrix,
                                               single_arm_frontier, solve_lp_allocation)
from src.policy.evaluation import load_hillstrom_scored, load_scored
from src.policy.registry import require_frozen
from src.utils.config import context_from_cli
from src.utils.plotting import ARM_COLORS, DIV_CMAP, INK, MUTED, RANDOM_GRAY, color, label, plt, save
from src.utils.reproducibility import Timer, track_stage


# ---------------------------------------------------------------- A / B：Criteo
def criteo_sensitivity(y, t, tau_cal, values, costs, e) -> pd.DataFrame:
    """决策规则 V·τ̂_cal > C 的实测净收益；增量与“全部触达”的 ATE 都用 e(X) 加权组间差。"""
    N = len(y)
    ate = weighted_group_diff(y, t, np.ones(N), e)[0]
    rows = []
    for V in values:
        for C in costs:
            sel = V * tau_cal > C
            n_sel = int(sel.sum())
            if n_sel and (t[sel] == 1).sum() > 1 and (t[sel] == 0).sum() > 1:
                inc = weighted_group_diff(y, t, sel.astype(float), e)[0] * n_sel
            else:
                inc = 0.0
            net = V * inc - C * n_sel
            blanket_all = V * ate * N - C * N
            best_blanket = max(0.0, blanket_all)
            rows.append({"value": V, "cost": C, "share_targeted": n_sel / N, "net_value": net,
                         "net_per_1k": net / N * 1000, "best_blanket_per_1k": best_blanket / N * 1000,
                         "gain_vs_best_blanket_per_1k": (net - best_blanket) / N * 1000,
                         "blanket_choice": "treat_all" if blanket_all > 0 else "treat_none"})
    return pd.DataFrame(rows)


def plot_frontier(fr: pd.DataFrame, order: list[str], path: Path, V: float, C: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for p in order:
        d = fr[fr["policy"] == p].sort_values("budget_frac")
        x = d["budget_frac"] * 100
        c = color(p)
        ls = "--" if p == "random" else "-"
        axes[0].plot(x, d["incremental"], color=c, ls=ls, marker="o", ms=5, label=label(p))
        axes[0].fill_between(x, d["incremental_ci_low"], d["incremental_ci_high"], color=c, alpha=0.10, lw=0)
        axes[1].plot(x, d["roi"] * 100, color=c, ls=ls, marker="o", ms=5, label=label(p))
        axes[2].plot(x, d["icac"].replace(np.inf, np.nan), color=c, ls=ls, marker="o", ms=5, label=label(p))
    axes[0].set(title="Incremental visits (test, e(X)-weighted, 95% CI)", xlabel="Budget: % of users targeted", ylabel="Incremental visits")
    axes[1].set(title=f"Incremental ROI (V={V}, C={C})", xlabel="Budget: % of users targeted", ylabel="ROI (%)")
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[2].set(title="iCAC: cost per incremental visit", xlabel="Budget: % of users targeted", ylabel="Cost / incremental visit")
    axes[0].legend(loc="lower right")
    save(fig, path)


def plot_heat(mat: pd.DataFrame, annot: pd.DataFrame | None, path: Path, title: str, xlabel: str, ylabel: str,
              cbar: str, fmt: str = "{:+.1f}", annot_fmt: str = "{:.0%}") -> None:
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    arr = mat.to_numpy(dtype=float)
    lim = float(np.nanmax(np.abs(arr))) or 1.0
    im = ax.imshow(arr, cmap=DIV_CMAP, vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    ax.set_xticks(range(mat.shape[1]), [str(c) for c in mat.columns])
    ax.set_yticks(range(mat.shape[0]), [str(i) for i in mat.index])
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            txt = fmt.format(arr[i, j]) + ("\n" + annot_fmt.format(annot.iat[i, j]) if annot is not None else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="white" if abs(arr[i, j]) > 0.6 * lim else INK)
    ax.grid(False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=cbar)
    save(fig, path)


# ---------------------------------------------------------------- C / D：Hillstrom LP
def hillstrom_inputs(ctx, split: str):
    H, B = ctx.cfg["data"]["hillstrom"], ctx.cfg["budget"]["hillstrom"]
    hp = load_hillstrom_scored(ctx, split)
    arm_names = [k for k, v in sorted(H["arms"].items(), key=lambda kv: kv[1]) if v > 0]
    arm_ids = [H["arms"][a] for a in arm_names]
    tau = hp[[f"tau_{a}" for a in arm_ids]].to_numpy()
    costs = np.array([B["arm_costs"][a] for a in arm_names])
    return hp, arm_names, tau, costs, np.asarray(H["design_arm_ratio"], dtype=float)


def evaluate_alloc(x: np.ndarray, hp: pd.DataFrame, costs: np.ndarray, margin: float, arm_probs: np.ndarray) -> dict:
    arm = hp["arm"].to_numpy()
    cost_by_arm = np.r_[0.0, costs]
    reward = margin * hp[ctx_outcome].to_numpy() - cost_by_arm[arm]
    base = np.zeros((len(arm), len(costs) + 1))
    base[:, 0] = 1.0
    up = ipw_policy_uplift(policy_matrix(x), base, arm, reward, arm_probs)
    return {"ipw_incremental_profit_per_customer": up["value"], "se": up["se"],
            "ipw_incremental_profit_total": up["value"] * len(arm), "spend": float((x * costs[None, :]).sum()),
            "emailed_share": float(x.sum() / len(arm)),
            "arm_mix": {str(a): float(x[:, j].sum() / len(arm)) for j, a in enumerate(range(1, len(costs) + 1))}}


ctx_outcome = "spend"


def run_hillstrom_lp(ctx, ref_arm: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    global ctx_outcome
    B = ctx.cfg["budget"]["hillstrom"]
    ctx_outcome = B["outcome"]
    hp, arm_names, tau, costs, arm_probs = hillstrom_inputs(ctx, "test")
    m = float(B["margin"])
    values = m * tau - costs[None, :]
    N = len(hp)
    rows = []
    arm = hp["arm"].to_numpy()
    reward_all = m * hp[ctx_outcome].to_numpy() - np.r_[0.0, costs][arm]
    # Test 上各臂的实测净收益只作报告；“同预算随机投放”的参照臂已在 Policy Valid 上冻结
    arm_net = {j: float(reward_all[arm == j + 1].mean() - reward_all[arm == 0].mean()) for j in range(len(costs))}
    best_arm = arm_names.index(ref_arm)
    from src.metrics.uplift_metrics import compute_qini_coefficient
    qini_test = {}
    for j, a in enumerate(arm_names):
        sel = np.isin(arm, [0, j + 1])                    # 不能复用 m：m 是毛利率
        qini_test[a] = compute_qini_coefficient(hp[ctx_outcome].to_numpy()[sel], (arm[sel] == j + 1).astype(float), tau[sel, j])
    for frac in B["budget_fracs"]:
        budget = frac * N * costs.max()
        with Timer() as tl:
            lp = solve_lp_allocation(values, costs, budget)
        gr = greedy_allocation(values, costs, budget)
        lg = lagrangian_allocation(values, costs, budget)
        xr = np.zeros_like(values)
        xr[:, best_arm] = min(1.0, budget / (N * costs[best_arm]))
        xu = np.full_like(values, min(1.0, budget / (N * costs.mean())) / len(costs))   # 每人以相同概率收到任一邮件
        for name, x, obj in (("lp", lp.x, lp.objective), ("greedy", gr.x, gr.objective),
                             ("lagrangian", lg.x, lg.objective), ("random_same_budget", xr, float((values * xr).sum())),
                             ("uniform_random_same_budget", xu, float((values * xu).sum()))):
            ev = evaluate_alloc(x, hp, costs, m, arm_probs)
            rows.append({"budget_frac": frac, "budget": budget, "policy": name, "predicted_objective": obj,
                         **{k: v for k, v in ev.items() if k != "arm_mix"},
                         **{f"share_{arm_names[j]}": ev["arm_mix"][str(j + 1)] for j in range(len(costs))},
                         "lp_seconds": tl.seconds if name == "lp" else None,
                         "n_fractional": int(((x > 1e-6) & (x < 1 - 1e-6)).sum()) if name == "lp" else None})
    tab = pd.DataFrame(rows)
    blankets = {}
    for j, a in enumerate(arm_names):
        x = np.zeros_like(values)
        x[:, j] = 1.0
        blankets[f"all_{a}"] = evaluate_alloc(x, hp, costs, m, arm_probs)
    # D. 敏感性：毛利率 × 成本倍数
    sens = []
    frac = B["sensitivity_budget_frac"]
    for mg in B["margin_grid"]:
        for mult in B["cost_multiplier_grid"]:
            c2 = costs * mult
            v2 = mg * tau - c2[None, :]
            x = solve_lp_allocation(v2, c2, frac * N * c2.max()).x
            ev = evaluate_alloc(x, hp, c2, mg, arm_probs)
            sens.append({"margin": mg, "cost_multiplier": mult, "profit_per_1k": ev["ipw_incremental_profit_per_customer"] * 1000,
                         "se_per_1k": ev["se"] * 1000, "emailed_share": ev["emailed_share"]})
    lp_vs = tab.pivot(index="budget_frac", columns="policy", values="predicted_objective")
    summary = {"margin": m, "arm_costs": dict(zip(arm_names, costs.tolist())), "n_test_customers": N,
               "arm_probs": arm_probs.tolist(), "outcome": ctx_outcome, "arm_observed_net_uplift_per_customer": {arm_names[j]: v for j, v in arm_net.items()},
               "random_policy_arm": arm_names[best_arm], "random_policy_arm_rule": "02b 冻结：Policy Valid 上实测净收益最高的臂",
               "random_policies_budget": "随机策略的支出按期望满足预算（逐人随机，实际支出有抽样波动）",
               "test_qini_spend": qini_test, "blanket_policies": blankets,
               "lp_ge_greedy_all_budgets": bool((lp_vs["lp"] >= lp_vs["greedy"] - 1e-9).all()),
               "lp_minus_greedy_objective": (lp_vs["lp"] - lp_vs["greedy"]).to_dict(),
               "lp_minus_lagrangian_objective": (lp_vs["lp"] - lp_vs["lagrangian"]).to_dict()}
    return summary, tab, pd.DataFrame(sens), hp


def plot_lp(tab: pd.DataFrame, arm_names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    styles = {"lp": ("#00b894", "-", "LP (HiGHS)"), "greedy": ("#f2a600", "-", "Greedy"),
              "random_same_budget": (RANDOM_GRAY, "--", "Random, same budget")}
    off = {"lp": -0.6, "greedy": 0.0, "random_same_budget": 0.6}
    for p, (c, ls, lab) in styles.items():
        d = tab[tab["policy"] == p].sort_values("budget_frac")
        x = d["budget_frac"] * 100 + off[p]
        axes[0].errorbar(x, d["ipw_incremental_profit_per_customer"] * 1000, yerr=1.96 * d["se"] * 1000, color=c,
                         ls=ls, marker="o", ms=5, capsize=3, lw=1.8, label=lab)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[0].set(title="Hillstrom: IPW incremental net profit vs no e-mail (95% CI)", xlabel="Budget (% of cost to e-mail everyone with the dearest arm)",
                ylabel="Net profit per 1,000 customers")
    axes[0].legend(loc="upper left")
    d = tab[tab["policy"] == "lp"].sort_values("budget_frac")
    xs = np.arange(len(d))
    bottom = np.zeros(len(d))
    for a in arm_names:
        v = d[f"share_{a}"].to_numpy() * 100
        axes[1].bar(xs, v, bottom=bottom, color=ARM_COLORS.get(a, INK), width=0.7, label=a, edgecolor="white", linewidth=1)
        bottom += v
    axes[1].set_xticks(xs, [f"{b:.0%}" for b in d["budget_frac"]])
    axes[1].set(title="LP allocation mix by budget", xlabel="Budget", ylabel="% of customers e-mailed")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper left")
    save(fig, path)


# ---------------------------------------------------------------- E / F：百万级对偶与在线 Pacing
def realized(y, t, x, e, cost, V) -> dict:
    """被触达人群的实测增量（e(X) 加权组间差 × 人数）、CI 与净收益。"""
    n_sel = float(x.sum())
    if n_sel == 0 or (t[x > 0] == 1).sum() < 2 or (t[x > 0] == 0).sum() < 2:
        return {"n_treated": n_sel, "incremental": 0.0, "incremental_ci_low": 0.0, "incremental_ci_high": 0.0,
                "spend": float((cost * x).sum()), "net_value": -float((cost * x).sum())}
    tau, se = weighted_group_diff(y, t, x, e)
    spend = float((cost * x).sum())
    return {"n_treated": n_sel, "incremental": tau * n_sel, "incremental_ci_low": (tau - 1.96 * se) * n_sel,
            "incremental_ci_high": (tau + 1.96 * se) * n_sel, "spend": spend, "net_value": V * tau * n_sel - spend}


def lp_single_arm(values: np.ndarray, costs: np.ndarray, budget: float) -> tuple[float, float]:
    """HiGHS 精确求解单臂 LP：max Σ(v-c)x，Σcx ≤ B，0≤x≤1。返回 (目标值, 秒数)。"""
    from scipy import sparse
    from scipy.optimize import linprog

    with Timer() as tm:
        res = linprog(-(values - costs), A_ub=sparse.csr_matrix(costs[None, :]), b_ub=[budget], bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(-res.fun), tm.seconds


def run_dual_and_pacing(ctx, pt: pd.DataFrame, pv: pd.DataFrame, champ: str, e_te: np.ndarray, D: dict) -> tuple[dict, dict, dict]:
    P, tgt = ctx.cfg["pacing"], ctx.cfg["target"]
    V, unit = float(P["value_per_visit"]), float(P["cost_unit"])
    y, t = pt[tgt].to_numpy().astype(float), pt["treatment"].to_numpy().astype(float)
    # 校准（02b 在 Policy Valid 上冻结）：分箱 + PAVA 的加权实测 uplift，分段线性插值得到细粒度价值；成本档切点同样冻结
    cal = D["calibration"]
    centers, vals = np.asarray(cal["centers"], dtype=float), np.asarray(cal["center_values"], dtype=float)
    v_te = V * apply_calibration_smooth(pt[champ].to_numpy(), centers, vals)
    v_va = V * apply_calibration_smooth(pv[champ].to_numpy(), centers, vals)
    tq = np.asarray(D["cost_tier_cuts_response_score"])
    tiers = np.asarray(P["cost_tiers"], dtype=float)
    # 成本按整数最小货币单位计：c_u、B_u 为整数，支出求和精确；价值同比例换算，报告时再换回货币单位
    tiers_u = np.rint(tiers / unit)
    c_te_u = tiers_u[np.searchsorted(tq, pt["response"].to_numpy(), side="right")]
    c_va_u = tiers_u[np.searchsorted(tq, pv["response"].to_numpy(), side="right")]
    v_te_u, v_va_u = v_te / unit, v_va / unit
    c_te, c_va = c_te_u * unit, c_va_u * unit
    frac = float(P["budget_frac"])
    score = pt[champ].to_numpy()

    # E. 静态对偶（全量 Test）+ 最优性证书 + 局部替换修复；等成本排序对照；子样本上的 LP 松弛与 MILP 精确最优
    B_u = float(np.floor(frac * c_te_u.sum()))
    B = B_u * unit
    d = dual_threshold_allocation(v_te_u, c_te_u, B_u, tiebreak=score)
    with Timer() as tc:
        cert = best_certificate(v_te_u, c_te_u, d.x, B_u, [d.lam, d.lam_lo])
    sw = local_swap_improve(v_te_u, c_te_u, d.x, B_u)
    cert_sw = best_certificate(v_te_u, c_te_u, sw.x, B_u, [d.lam, d.lam_lo])
    eq = equal_cost_ranking(v_te, c_te, B)
    n_lp = min(int(P["lp_check_rows"]), len(v_te))
    sub = np.random.default_rng(ctx.seed).choice(len(v_te), n_lp, replace=False)
    b_sub = float(np.floor(frac * c_te_u[sub].sum()))
    lp_obj, lp_sec = lp_single_arm(v_te_u[sub], c_te_u[sub], b_sub)
    d_sub = dual_threshold_allocation(v_te_u[sub], c_te_u[sub], b_sub, tiebreak=score[sub])
    n_mip = min(int(P["milp_check_rows"]), len(v_te))
    sub2 = np.random.default_rng(ctx.seed + 1).choice(len(v_te), n_mip, replace=False)
    b2 = float(np.floor(frac * c_te_u[sub2].sum()))
    d2 = dual_threshold_allocation(v_te_u[sub2], c_te_u[sub2], b2, tiebreak=score[sub2])
    sw2 = local_swap_improve(v_te_u[sub2], c_te_u[sub2], d2.x, b2)
    mip = milp_optimum(v_te_u[sub2], c_te_u[sub2], b2)
    c2 = best_certificate(v_te_u[sub2], c_te_u[sub2], d2.x, b2, [d2.lam, d2.lam_lo])
    money = lambda z: float(z) * unit                     # noqa: E731
    static = {"n_users": len(v_te), "budget": B, "cost_unit": unit, "lambda": d.lam, "lambda_lo": d.lam_lo, "iterations": d.iterations,
              "seconds": round(d.seconds, 4), "spend": d.spend * unit, "fit_error": d.fit_error, "fill_passes": d.fill_passes,
              "cost_tiers": tiers.tolist(), "tier_cuts_response_score": tq.tolist(),
              "timing_note": "只计分配函数本身（二分 + 补齐），不含训练、预测与数据加载",
              "certificate": {"lower_net": money(cert["lower"]), "upper_net": money(cert["upper"]), "abs_gap": money(cert["abs_gap"]),
                              "rel_gap": cert["rel_gap"], "lambda_used": cert["lambda"], "seconds": round(tc.seconds, 4),
                              "remaining_budget": money(cert["remaining_budget"])},
              "local_swap": {"rounds": sw.rounds, "gain_net": money(sw.gain), "seconds": round(sw.seconds, 3),
                             "lower_net": money(cert_sw["lower"]), "rel_gap": cert_sw["rel_gap"]},
              "dual": {"predicted_value": float((d.x * v_te).sum()), "predicted_net": float((d.x * (v_te - c_te)).sum()),
                       **realized(y, t, d.x, e_te, c_te, V)},
              "dual_swap": {"predicted_value": float((sw.x * v_te).sum()), "predicted_net": float((sw.x * (v_te - c_te)).sum()),
                            **realized(y, t, sw.x, e_te, c_te, V)},
              "equal_cost_ranking": {"predicted_value": float((eq * v_te).sum()), "predicted_net": float((eq * (v_te - c_te)).sum()),
                                     **realized(y, t, eq, e_te, c_te, V)},
              "lp_check": {"n_users": n_lp, "lp_relaxation": money(lp_obj), "lp_seconds": round(lp_sec, 3),
                           "dual_objective": money((d_sub.x * (v_te_u[sub] - c_te_u[sub])).sum()), "dual_seconds": round(d_sub.seconds, 4),
                           "note": "linprog 允许分数分配，只给出 LP 松弛上界"},
              "milp_check": {"n_users": n_mip, "milp_objective": money(mip["objective"]), "milp_status": mip["status"],
                             "milp_seconds": round(mip["seconds"], 2), "dual_lower": money(c2["lower"]),
                             "dual_swap_lower": money(sw2.x @ (v_te_u[sub2] - c_te_u[sub2])), "dual_upper": money(c2["upper"]),
                             "milp_dual_bound": money(mip["mip_dual_bound"]) if mip.get("mip_dual_bound") is not None else None,
                             "dual_gap_to_milp": money(mip["objective"] - c2["lower"]),
                             "dual_gap_to_milp_bound": money(mip["mip_dual_bound"] - c2["lower"]) if mip.get("mip_dual_bound") is not None else None}}
    mb = mip.get("mip_dual_bound")
    tol = 1e-6 * max(1.0, abs(c2["upper"]))
    static["milp_check"]["bounds_hold"] = bool(mip["objective"] <= c2["upper"] + tol and (mb is None or c2["lower"] <= mb + tol))
    if not static["milp_check"]["bounds_hold"]:
        raise AssertionError("证书不一致：MILP 可行解高于对偶上界，或启发式可行解高于 MILP 对偶界")

    # F. 24 时段在线 Pacing：Policy Valid 为“前一日”（校准静态 λ0 与目标消耗曲线），Test 为当日（流量比预测多 surge 倍）
    w, q = np.asarray(P["traffic_weights"], float), np.asarray(P["quality_profile"], float)
    h_va = assign_hours(v_va, w, q, float(P["quality_tilt"]), int(P["seed_reference_day"]))
    h_te = assign_hours(v_te, w, q, float(P["quality_tilt"]), int(P["seed_test_day"]))
    lam0 = dual_threshold_allocation(v_va_u, c_va_u, float(np.floor(frac * c_va_u.sum()))).lam
    profile = reference_spend_profile(v_va, c_va, h_va, lam0, len(w))
    B_day_u = float(np.floor(frac * c_te_u.sum() / float(P["traffic_surge"])))
    B_day = B_day_u * unit
    pid = P["pid"]
    runs = {s: simulate_pacing(v_te_u, c_te_u, h_te, B_day_u, profile, s, lam0, ctx.seed, eta=float(P["odg_eta"]),
                               kp=float(pid["kp"]), ki=float(pid["ki"]), kd=float(pid["kd"])) for s in ("static", "odg", "pid")}
    hs = dual_threshold_allocation(v_te_u, c_te_u, B_day_u, tiebreak=score)
    ub_day = money(best_certificate(v_te_u, c_te_u, hs.x, B_day_u, [hs.lam, hs.lam_lo])["upper"])
    pacing = {"budget_day": B_day, "lambda0_reference_day": lam0, "lambda_hindsight": hs.lam, "net_upper_bound": ub_day,
              "surge_mechanism": "预算按预测流量制定（= 当日成本总额 / traffic_surge），当日用户集合不变——即以“相对缩小预算”模拟流量超预期",
              "target_profile": profile.tolist(), "strategies": {}}
    for s, r in list(runs.items()) + [("hindsight", None)]:
        if r is None:
            x, ex, lam_path = hs.x, None, [hs.lam] * len(w)
            spend_h = np.bincount(h_te[hs.x > 0], weights=c_te_u[hs.x > 0], minlength=len(w))
        else:
            x, ex, lam_path, spend_h = r.x, r.exhausted_hour, r.lam_path.tolist(), r.spend_by_hour
        pacing["strategies"][s] = {"attainment": float(spend_h.sum()) / B_day_u, "exhausted_hour": ex,
                                   "hours_without_budget": (len(w) - 1 - ex) if ex is not None else 0,
                                   "predicted_value": float((x * v_te).sum()), "predicted_net": float((x * (v_te - c_te)).sum()),
                                   "lambda_path": lam_path, "cum_spend_share": (np.cumsum(spend_h) / B_day_u).tolist(),
                                   **realized(y, t, x, e_te, c_te, V)}
    stress = run_pacing_stress(ctx, v_te, c_te_u, h_va, v_va_u, c_va_u, lam0, profile)
    return static, pacing, stress


def run_pacing_stress(ctx, v_te: np.ndarray, c_te_u: np.ndarray, h_va, v_va_u, c_va_u, lam0: float, profile: np.ndarray) -> dict:
    """压力测试矩阵：从 Test 用户池有放回抽样生成到达流（真实扩充 / 缩减人数），每个场景重复 reps 次；
    静态 / ODG / PID / 事后离线基准共享同一轮到达流、成本与价值，控制器参数只用参考日确定。只评价预测价值与预算行为。"""
    P = ctx.cfg["pacing"]
    S, unit = P["stress"], float(P["cost_unit"])
    w0, q0 = np.asarray(P["traffic_weights"], float), np.asarray(P["quality_profile"], float)
    rng0 = np.random.default_rng(ctx.seed + 7)
    pool = rng0.choice(len(v_te), min(int(S["pool_rows"]), len(v_te)), replace=False)
    vp, cp = v_te[pool] / unit, c_te_u[pool]
    sd_v = float(vp.std())
    frac, early = float(P["budget_frac"]), int(S["early_exhaust_hour"])
    B_u = float(np.floor(frac * cp.sum()))                  # 预算按“正常流量”的预期制定
    scen = {"normal": {}} | {f"traffic_{k}": {"level": float(v)} for k, v in S["traffic_levels"].items()}
    scen |= {"quality_peak_morning": {"q": np.roll(q0, 9 - int(np.argmax(q0)))},
             "cost_surge_evening": {"cost_surge": S["cost_surge"]},
             **{f"score_noise_{k}": {"noise": float(k)} for k in S["score_noise_sd"]},
             "empty_night_hours": {"empty": S["empty_hours"]}, "all_tied_values": {"tied": True},
             "no_positive_value": {"no_positive": True}}
    pid = P["pid"]
    rows = []
    for name, sc in scen.items():
        for rep in range(int(S["reps"])):
            rng = np.random.default_rng([ctx.seed, rep, len(rows)])
            n_arr = int(round(len(pool) * sc.get("level", 1.0)))
            idx = rng.choice(len(pool), n_arr, replace=True)
            v, c = vp[idx].copy(), cp[idx].copy()
            w = w0.copy()
            if "empty" in sc:
                w[sc["empty"]] = 0.0
            h = assign_hours(v, w, sc.get("q", q0), float(P["quality_tilt"]), int(rng.integers(1 << 31)))
            if "cost_surge" in sc:
                m = np.isin(h, sc["cost_surge"]["hours"])
                c[m] = np.rint(c[m] * float(sc["cost_surge"]["multiplier"]))
            if sc.get("tied"):
                v = np.full(n_arr, 1.5 * float(cp.max()))
            if sc.get("no_positive"):
                v = 0.5 * c
            seen = v + rng.normal(0, sc["noise"] * sd_v, n_arr) if "noise" in sc else v
            hs = dual_threshold_allocation(seen, c, B_u)
            ub = best_certificate(v, c, hs.x, B_u, [hs.lam, hs.lam_lo])["upper"] if "noise" not in sc else np.nan
            base = {"scenario": name, "rep": rep, "n_arrivals": n_arr, "budget": B_u * unit}
            res = {"hindsight": (hs.x, None, hs.spend)}
            for s in ("static", "odg", "pid"):
                r = simulate_pacing(seen, c, h, B_u, profile, s, lam0, int(rng.integers(1 << 31)), eta=float(P["odg_eta"]),
                                    kp=float(pid["kp"]), ki=float(pid["ki"]), kd=float(pid["kd"]))
                res[s] = (r.x, r.exhausted_hour, r.spend)
            hv = float((hs.x * v).sum())
            for s, (x, ex, sp) in res.items():
                val, net = float((x * v).sum()), float((x * (v - c)).sum())
                rows.append(base | {"strategy": s, "spend": sp * unit, "attainment": sp / B_u if B_u > 0 else 0.0,
                                    "budget_violation": bool(sp > B_u + 1e-6), "exhausted_hour": ex,
                                    "early_exhaustion": bool(ex is not None and ex < early),
                                    "predicted_value": val * unit, "predicted_net": net * unit,
                                    "value_ratio_vs_hindsight": val / hv if hv > 0 else np.nan,
                                    "net_over_upper_bound": net / ub if ub and np.isfinite(ub) and ub > 0 else np.nan})
    trials = pd.DataFrame(rows)
    trials.to_csv(ctx.artifacts / "pacing_trials.csv", index=False)
    summ = []
    for (name, s), g in trials.groupby(["scenario", "strategy"], sort=False):
        r = g["value_ratio_vs_hindsight"].dropna()
        st = trials[(trials["scenario"] == name) & (trials["strategy"] == "static")].set_index("rep")["predicted_value"]
        diff = (g.set_index("rep")["predicted_value"] - st).dropna()
        se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else np.nan
        summ.append({"scenario": name, "strategy": s, "reps": len(g),
                     "value_ratio_mean": float(r.mean()) if len(r) else None, "value_ratio_median": float(r.median()) if len(r) else None,
                     "value_ratio_p5": float(r.quantile(0.05)) if len(r) else None, "value_ratio_p95": float(r.quantile(0.95)) if len(r) else None,
                     "early_exhaustion_prob": float(g["early_exhaustion"].mean()), "budget_violations": int(g["budget_violation"].sum()),
                     "attainment_mean": float(g["attainment"].mean()),
                     "net_over_upper_mean": float(g["net_over_upper_bound"].mean()) if g["net_over_upper_bound"].notna().any() else None,
                     "value_diff_vs_static_mean": float(diff.mean()), "value_diff_vs_static_ci": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)] if np.isfinite(se) else None})
    if trials["budget_violation"].any():
        raise AssertionError("压力测试中出现超预算")
    plot_stress(pd.DataFrame(summ), ctx.artifacts / "pacing_stress.png")
    return {"reps": int(S["reps"]), "pool_rows": len(pool), "budget": B_u * unit, "scenarios": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in scen.items()},
            "surge_mechanism": "按有放回抽样真实扩充 / 缩减当日到达人数，预算按正常流量的预期制定",
            "evaluation": "预测价值 Σv·x（v 为校准后的预测增量价值；噪声场景下控制器看到带噪价值、评价用无噪价值），不含实测增量",
            "summary": summ, "total_runs": len(trials), "budget_violations": int(trials["budget_violation"].sum())}


def plot_stress(summ: pd.DataFrame, path: Path) -> None:
    order = list(dict.fromkeys(summ["scenario"]))
    fig, ax = plt.subplots(figsize=(13, 4.6))
    cols = {"static": "#9c9c9c", "odg": "#257de0", "pid": "#f47230"}
    for k, s in enumerate(("static", "odg", "pid")):
        d = summ[summ["strategy"] == s].set_index("scenario").reindex(order)
        x = np.arange(len(order)) + (k - 1) * 0.22
        m = d["value_ratio_mean"].astype(float).to_numpy()
        lo, hi = d["value_ratio_p5"].astype(float).to_numpy(), d["value_ratio_p95"].astype(float).to_numpy()
        ax.errorbar(x, m * 100, yerr=[(m - lo) * 100, (hi - m) * 100], fmt="o", color=cols[s], capsize=3, ms=4,
                    label={"static": "Static λ0", "odg": "Online dual gradient", "pid": "PID"}[s])
    ax.axhline(100, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(order)), [o.replace("_", "\n") for o in order], fontsize=7.5)
    ax.set(title="Pacing stress tests: predicted value vs hindsight offline baseline (mean, P5–P95 over reps)",
           ylabel="% of hindsight baseline")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, path)


PACING_STYLE = {"static": ("#9c9c9c", "--", "Static λ0 (reference day)"), "odg": ("#257de0", "-", "Online dual gradient"),
                "pid": ("#f47230", "-", "PID pacing"), "hindsight": ("#00b894", ":", "Hindsight offline baseline")}


def plot_pacing(pacing: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    hrs = np.arange(len(pacing["target_profile"]))
    axes[0].plot(hrs, np.cumsum(pacing["target_profile"]), color=INK, lw=1.2, ls=(0, (1, 1)), label="Target (reference-day spend profile)")
    for s, (c, ls, lab) in PACING_STYLE.items():
        st = pacing["strategies"][s]
        axes[0].plot(hrs, st["cum_spend_share"], color=c, ls=ls, label=lab)
        if s != "hindsight":
            axes[1].plot(hrs, st["lambda_path"], color=c, ls=ls, marker="o", ms=3, label=lab)
    axes[1].axhline(pacing["lambda_hindsight"], color=PACING_STYLE["hindsight"][0], ls=":", lw=2, label="Hindsight λ")
    axes[0].axhline(1.0, color="#ec4647", lw=1, ls="--")
    axes[0].set(title="Cumulative spend / daily budget", xlabel="Hour of day", ylabel="Share of budget spent", ylim=(0, 1.08))
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set(title="Dual price λ_h (treat if V·τ̂ > (1+λ)·c)", xlabel="Hour of day", ylabel="λ_h")
    axes[1].legend(loc="upper left", fontsize=8)
    names = list(PACING_STYLE)
    inc = [pacing["strategies"][s]["incremental"] for s in names]
    lo = [pacing["strategies"][s]["incremental_ci_low"] for s in names]
    hi = [pacing["strategies"][s]["incremental_ci_high"] for s in names]
    x = np.arange(len(names))
    axes[2].bar(x, inc, color=[PACING_STYLE[s][0] for s in names], width=0.6)
    axes[2].errorbar(x, inc, yerr=[np.subtract(inc, lo), np.subtract(hi, inc)], fmt="none", ecolor=INK, capsize=4)
    for xi, s in zip(x, names):
        ex = pacing["strategies"][s]["exhausted_hour"]
        axes[2].text(xi, 0, f"budget out\n@ hour {ex}" if ex is not None and ex < len(hrs) - 1 else "", ha="center", va="bottom",
                     fontsize=7.5, color="white")
    axes[2].set_xticks(x, ["Static λ0", "Online dual", "PID", "Hindsight"])
    axes[2].set(title="Offline incremental visits (e(X)-weighted, 95% CI)", ylabel="Incremental visits")
    axes[2].grid(axis="x", visible=False)
    save(fig, path)


def main() -> None:
    ctx = context_from_cli("05_budget_optimization")
    cfg = ctx.cfg
    tgt = cfg["target"]
    Bc = cfg["budget"]["criteo"]
    with track_stage("05_budget_optimization", ctx.run_meta) as info:
        D = require_frozen(ctx)["decisions"]
        champ = D["model"]
        pt = load_scored(ctx, tgt, "test")
        pv = pd.read_parquet(ctx.processed / f"preds_{tgt}_policy_valid.parquet", columns=["row_id", champ, "response"])  # 只用得分，不读标签
        y, t = pt[tgt].to_numpy().astype(float), pt["treatment"].to_numpy().astype(float)
        e_te = pt["e_hat"].to_numpy()                                     # 02 中交叉拟合的 e(X)（Train 拟合）
        rnd = np.random.default_rng(ctx.seed).random(len(y))
        order = ["random", "response", champ]
        scores = {"random": rnd, "response": pt["response"].to_numpy(), champ: pt[champ].to_numpy()}
        fr = single_arm_frontier(y, t, scores, cfg["budget"]["fractions"], Bc["value_per_visit"], Bc["cost_per_user"], e=e_te)
        fr.to_csv(ctx.artifacts / "budget_frontier_criteo.csv", index=False)
        best = {p: fr[fr["policy"] == p].sort_values("net_value").iloc[-1][["budget_frac", "net_value", "roi", "incremental"]].to_dict()
                for p in order}
        frontier_json = {p: fr[fr["policy"] == p].drop(columns="policy").to_dict(orient="records") for p in order}
        fr_u = single_arm_frontier(y, t, scores, cfg["budget"]["fractions"], Bc["value_per_visit"], Bc["cost_per_user"])
        frontier_unweighted = {p: fr_u[fr_u["policy"] == p][["budget_frac", "incremental", "roi", "icac", "net_value"]]
                               .to_dict(orient="records") for p in order}
        plot_frontier(fr, order, ctx.artifacts / "budget_frontier_criteo.png", Bc["value_per_visit"], Bc["cost_per_user"])
        with Timer() as tm_pace:
            dual_static, pacing, stress = run_dual_and_pacing(ctx, pt, pv, champ, e_te, D)
        plot_pacing(pacing, ctx.artifacts / "online_pacing_simulation.png")

        cuts, vals = np.asarray(D["calibration"]["bin_cuts"]), np.asarray(D["calibration"]["values"])
        tau_cal = apply_calibration(pt[champ].to_numpy(), cuts, vals)
        sens = criteo_sensitivity(y, t, tau_cal, Bc["value_grid"], Bc["cost_grid"], e_te)
        sens.to_csv(ctx.artifacts / "sensitivity_criteo_value_cost.csv", index=False)
        plot_heat(sens.pivot(index="value", columns="cost", values="gain_vs_best_blanket_per_1k"),
                  sens.pivot(index="value", columns="cost", values="share_targeted"),
                  ctx.artifacts / "sensitivity_criteo_value_cost.png",
                  f"Criteo: net gain of 'treat if V·τ̂ > C' vs best blanket ({label(champ)})",
                  "Cost per targeted user C", "Value per incremental visit V", "Net gain per 1,000 users (test)")

        lp_sum, lp_tab, lp_sens, _ = run_hillstrom_lp(ctx, D["hillstrom"]["reference_arm"])
        lp_tab.to_csv(ctx.artifacts / "lp_allocation_hillstrom.csv", index=False)
        lp_sens.to_csv(ctx.artifacts / "sensitivity_hillstrom_lp.csv", index=False)
        arm_names = list(lp_sum["arm_costs"])
        plot_lp(lp_tab, arm_names, ctx.artifacts / "lp_allocation_hillstrom.png")
        plot_heat(lp_sens.pivot(index="margin", columns="cost_multiplier", values="profit_per_1k"),
                  lp_sens.pivot(index="margin", columns="cost_multiplier", values="emailed_share"),
                  ctx.artifacts / "sensitivity_hillstrom_lp.png",
                  f"Hillstrom LP @ {cfg['budget']['hillstrom']['sensitivity_budget_frac']:.0%} budget: IPW net profit per 1k",
                  "E-mail cost multiplier (× config costs)", "Gross margin on incremental spend (V)",
                  "IPW incremental net profit per 1,000 customers", fmt="{:+.0f}")
        result = {"champion": champ, "criteo": {
            "estimator": "触达人群内 e(X) 加权、各臂自归一化的组间差 × 触达人数；并列得分按比例分摊；V×C 的 Valid 校准与 ATE 同样加权",
            "assumptions": {"value_per_visit": Bc["value_per_visit"], "cost_per_user": Bc["cost_per_user"]},
            "frontier": frontier_json, "best_budget_by_net_value": best,
            "calibration": {"fit_on": "policy_valid", "bin_cuts": cuts.tolist(), "calibrated_uplift": vals.tolist()},
            "sensitivity": sens.to_dict(orient="records"),
            "sensitivity_gain_nonnegative_share": float((sens["gain_vs_best_blanket_per_1k"] >= -1e-9).mean())},
            "hillstrom_lp": lp_sum | {"table": lp_tab.to_dict(orient="records"), "sensitivity": lp_sens.to_dict(orient="records")},
            "dual_and_pacing": {"assumptions": {k: v for k, v in cfg["pacing"].items()},
                                "static_dual": dual_static, "online_pacing": pacing, "stress": stress,
                                "seconds": round(tm_pace.seconds, 2)}}
        result["criteo"]["frontier_unweighted"] = frontier_unweighted
        ctx.save(result, "budget_optimization.json")
        info.update({"champion": champ})
    print(fr[fr["budget_frac"].isin([0.1, 0.3, 1.0])][["policy", "budget_frac", "incremental", "roi", "icac"]].to_string(index=False))
    print(lp_tab[lp_tab["policy"].isin(["lp", "greedy", "random_same_budget"])][["budget_frac", "policy", "predicted_objective", "ipw_incremental_profit_per_customer", "se"]].to_string(index=False))


if __name__ == "__main__":
    main()
