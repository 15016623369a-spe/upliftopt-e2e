"""阶段 6：上线验证设计。

1. 两个上线候选策略（同一触达预算 B，B 由 02b 冻结，fixed 模式即 ab.policy_budget_frac）：
   A = 响应模型前 B%（现有基线），B = 冠军 Uplift 模型前 B%。冻结预算下的结果是唯一的主结果（primary_result），
   其余预算的扫描只作探索（exploratory_results），不得替换主结果——即使主效果为负、接近零或区间跨零。
   人群访问率 p(π) 用交叉拟合 e(X) 加权的自归一化（Hájek）估计（见 src/experiment/ab_design.py），
   跨越切点的并列得分按比例分摊（与 5.1 节同口径），差值的 SE 由线性化影响项配对计算。
   旧版用常数 P(T=1) 的未归一化 Horvitz-Thompson：Criteo 的处理比例随 X 变化，它会同时高估触达组与未触达组
   （50% 预算的估计甚至高于“全部触达”）；这里保留它只作为 estimator_check 中的对照，并做运行时一致性断言。
2. α=0.05、功效 0.8 下，相对 MDE +5% / +10% / +15%（以及离线预估的真实提升）所需每组样本量与实验天数。
3. CUPED：协变量由 02b 在 Policy Valid 上选定并冻结（响应模型得分或单特征），样本量按 Policy Valid 上估计的方差缩减规划；
   Test 只报告实际缩减；蒙特卡洛仿真验证方差缩减、功效提升且 A/A 假阳性率不膨胀。
4. 灰度门禁参数：分流层级、SRM 阈值、放量节奏、护栏指标、防交叉污染。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.loader import load_split
from src.experiment.ab_design import (cuped_simulation, cuped_summary, experiment_days, ht_constant_policy_value,
                                      mde_for_n, policy_value_hajek, sample_size_two_proportions, topk_policy,
                                      weighted_uplift)
from src.metrics.uplift_metrics import compute_uplift_at_k
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.utils.config import context_from_cli
from src.utils.plotting import MUTED, label, plt, save
from src.utils.reproducibility import load_json, track_stage

# V(π) - V(none) 与 P(π)·τ_w(π)（及 05 前沿）的允许差：两边只差一个零均值的有限样本平衡项，量级随样本缩小而变大，
# 因此阈值取 max(0.02 pp, 0.5 × V(none) 的 SE)。全量 Test（约 280 万行）下即 0.02 pp。
CONSISTENCY_TOL_FLOOR = 2e-4
CONSISTENCY_TOL_SE = 0.5


def compare(vb: dict, va: dict) -> dict:
    """两策略价值之差（线性化影响项配对，计入同一批用户带来的相关性）。"""
    d = vb["value"] - va["value"]
    se = float(np.sqrt(((vb["phi"] - va["phi"]) ** 2).sum()))
    return {"abs": d, "se": se, "ci_low": d - 1.96 * se, "ci_high": d + 1.96 * se, "relative": d / va["value"]}


def estimator_check(y, t, e, scores: dict, frac: float, p_treat: float, v_none: dict, v_all: dict,
                    frontier_05: dict[str, float]) -> dict:
    """新旧估计量对照 + 与 05 的 e(X) 加权预算前沿交叉核对 + 并列口径 + 全量 ATE 交叉验证。

    frontier_05[name] 为 budget_optimization.json 中该策略在预算 frac 下的增量访问数。
    5.1 节口径的人群访问率 = V(不触达) + 增量 / N，应与 V(π) 一致（运行时断言）。
    """
    N = len(y)
    out = {"budget_frac": frac, "policies": {}}
    for name, s in scores.items():
        pi = topk_policy(s, frac)
        v = policy_value_hajek(y, t, pi, e)
        inc_w = float(pi.mean() * weighted_uplift(y, t, pi, e))
        uk = compute_uplift_at_k(y, t, s, k_list=[frac]).iloc[0]
        q = s >= np.quantile(s, 1 - frac)
        inc_05 = float(frontier_05[name] / N)
        level_05 = v_none["value"] + inc_05
        ht_old = ht_constant_policy_value(y, t, pi, p_treat)
        out["policies"][name] = {
            "hajek_e": v["value"], "hajek_constant_p": policy_value_hajek(y, t, pi, np.full(N, p_treat))["value"],
            "ht_constant_p_old": ht_old,
            "increment_hajek_e": v["value"] - v_none["value"], "increment_decomposed_e": inc_w,
            "consistency_gap": v["value"] - v_none["value"] - inc_w,
            "increment_frontier_05": inc_05, "level_from_frontier_05": level_05,
            "gap_to_frontier_05_hajek_e": v["value"] - level_05, "gap_to_frontier_05_ht_old": ht_old - level_05,
            "increment_unweighted_diff_in_means": float(uk["incremental_if_all_treated"] / N),
            "gap_to_treat_all": v_all["value"] - v["value"],
            "gap_to_treat_all_se": float(np.sqrt(((v_all["phi"] - v["phi"]) ** 2).sum())),
            "share_selected_quantile_rule": float(q.mean()), "share_selected_proportional": float(pi.mean())}
    naive = float(y[t == 1].mean() - y[t == 0].mean())
    strat = {}
    for q in (5, 10, 20, 50):
        cuts = np.quantile(e, np.linspace(0, 1, q + 1)[1:-1])
        g = np.searchsorted(cuts, e, side="right")
        strat[str(q)] = float(sum((g == k).mean() * (y[(g == k) & (t == 1)].mean() - y[(g == k) & (t == 0)].mean())
                                  for k in range(q)))
    out["ate"] = {"naive_diff_in_means": naive, "hajek_e": v_all["value"] - v_none["value"],
                  "stratified_by_e_quantiles": strat,
                  "note": "朴素 ITT 未校正“处理比例随 X 变化”；按 e(X) 分层越细越接近 e(X) 加权估计"}
    out["treat_none"] = {"hajek_e": v_none["value"], "unweighted_control_mean": float(y[t == 0].mean())}
    out["treat_all"] = {"hajek_e": v_all["value"], "unweighted_treated_mean": float(y[t == 1].mean())}
    return out


def main() -> None:
    ctx = context_from_cli("06_online_ab_plan")
    cfg = ctx.cfg
    tgt, F, ab = cfg["target"], cfg["columns"]["features"], cfg["ab"]
    with track_stage("06_online_ab_plan", ctx.run_meta) as info:
        D = require_frozen(ctx)["decisions"]
        ev = load_json(ctx.artifacts / "evaluation_summary.json")
        champ = D["model"]
        pt = load_scored(ctx, tgt, "test")
        y, t = pt[tgt].to_numpy().astype(float), pt["treatment"].to_numpy().astype(float)
        e = pt["e_hat"].to_numpy()                       # 02 中交叉拟合、裁剪后的 e(X)（Train 拟合，Test 只预测）
        p_treat = float(t.mean())
        B = float(D["budget_fraction"])
        N = len(y)
        s_resp, s_up = pt[D["baseline"]].to_numpy(), pt[champ].to_numpy()
        pv = {"treat_none": policy_value_hajek(y, t, np.zeros(N), e), "treat_all": policy_value_hajek(y, t, np.ones(N), e),
              "response_topB": policy_value_hajek(y, t, topk_policy(s_resp, B), e),
              "uplift_topB": policy_value_hajek(y, t, topk_policy(s_up, B), e)}
        values = {k: {"rate": v["value"], "se": v["se"]} for k, v in pv.items()}
        diff = compare(pv["uplift_topB"], pv["response_topB"])
        pA = values["response_topB"]["rate"]

        primary = {"budget_frac": B, "budget_source": D["budget_source"], "mode": D["mode"], "estimator": D["primary_estimator"],
                   "p_response_policy": values["response_topB"]["rate"], "p_uplift_policy": values["uplift_topB"]["rate"],
                   **{k: diff[k] for k in ("abs", "se", "ci_low", "ci_high", "relative")},
                   "significant": bool(diff["ci_low"] > 0 or diff["ci_high"] < 0), "direction": "positive" if diff["abs"] > 0 else "non-positive"}

        # 探索性扫描：不同预算下两种策略的离线差异。只作探索，主结果固定为冻结预算；从中挑最大值会有赢家诅咒
        scan = []
        for b in D["exploratory_budgets"]:
            pi_u, pi_r = topk_policy(s_up, b), topk_policy(s_resp, b)
            vu = policy_value_hajek(y, t, pi_u, e)
            vr = policy_value_hajek(y, t, pi_r, e)
            c = compare(vu, vr)
            pa_b, rel = vr["value"], c["relative"]
            scan.append({"budget_frac": b, "p_response_policy": pa_b, "p_uplift_policy": vu["value"],
                         "p_uplift_policy_ht_old": ht_constant_policy_value(y, t, pi_u, p_treat),
                         "p_response_policy_ht_old": ht_constant_policy_value(y, t, pi_r, p_treat),
                         "abs_diff": c["abs"], "se": c["se"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                         "relative": rel, "significant": bool(c["ci_low"] > 0),
                         "n_per_group_for_expected": sample_size_two_proportions(pa_b, pa_b * (1 + rel), ab["alpha"], ab["power"]) if rel > 0 else None})

        # 估计量核对与运行时断言
        bo = load_json(ctx.artifacts / "budget_optimization.json")["criteo"]["frontier"]
        B_chk = B if any(abs(r["budget_frac"] - B) < 1e-12 for r in bo[champ]) else float(ab["policy_budget_frac"])
        front_05 = {name: next(r["incremental"] for r in bo[name] if abs(r["budget_frac"] - B_chk) < 1e-12)
                    for name in ("response", champ)}
        check = estimator_check(y, t, e, {"response": s_resp, champ: s_up}, B_chk, p_treat, pv["treat_none"], pv["treat_all"],
                                front_05)
        pvv = load_scored(ctx, tgt, "policy_valid", columns=["e_hat"])
        yv, tv, ev_ = pvv[tgt].to_numpy().astype(float), pvv["treatment"].to_numpy().astype(float), pvv["e_hat"].to_numpy()
        check["ate_valid"] = {"naive_diff_in_means": float(yv[tv == 1].mean() - yv[tv == 0].mean()),
                              "hajek_e": policy_value_hajek(yv, tv, np.ones(len(yv)), ev_)["value"]
                              - policy_value_hajek(yv, tv, np.zeros(len(yv)), ev_)["value"]}
        no_sig_negative = ev[tgt]["test"][champ]["n_sig_negative_deciles"] == 0
        tol = max(CONSISTENCY_TOL_FLOOR, CONSISTENCY_TOL_SE * values["treat_none"]["se"])
        for name, c in check["policies"].items():
            if abs(c["consistency_gap"]) > tol:
                raise AssertionError(f"{name}: V(π)-V(none) 与 P·τ_w 不一致（差 {c['consistency_gap']:.2e}）")
            if abs(c["gap_to_frontier_05_hajek_e"]) > tol:
                raise AssertionError(f"{name}: V(π) 与 5.1 节口径 V(none)+增量/N 不一致（差 {c['gap_to_frontier_05_hajek_e']:.2e}）")
            if no_sig_negative and c["gap_to_treat_all"] < -1.96 * c["gap_to_treat_all_se"]:
                raise AssertionError(f"{name}: 无显著负增益时策略价值不应显著高于全部触达")
            if abs(c["share_selected_proportional"] - B_chk) > 1e-9:
                raise AssertionError(f"{name}: 比例分摊后的触达比例应精确等于预算")
        for r in scan:
            if no_sig_negative and r["p_uplift_policy"] > values["treat_all"]["rate"] + 1.96 * values["treat_all"]["se"]:
                raise AssertionError(f"预算 {r['budget_frac']}: Uplift 策略访问率虚高于全部触达")
        check["assertions"] = {"consistency_tol": tol,
                               "consistency_tol_rule": f"max({CONSISTENCY_TOL_FLOOR}, {CONSISTENCY_TOL_SE} × SE[V(不触达)])",
                               "no_sig_negative_deciles_for_champion": no_sig_negative, "passed": True}

        # CUPED 协变量：02b 在 Policy Valid 上冻结；样本量按 Policy Valid 的方差缩减规划，Test 只报告实际缩减
        best_cov = D["cupac"]["covariate"]
        if best_cov == "cupac_response_score":
            x_cov = pt["response"].to_numpy()
        else:
            test = load_split(ctx, "criteo", "test")
            if not np.array_equal(test["row_id"].to_numpy(), pt["row_id"].to_numpy()):
                raise RuntimeError("Test 特征与预测文件的行标识不一致")
            x_cov = test[best_cov.removeprefix("single_feature_")].to_numpy(float)
        covs = {best_cov: x_cov}
        cuped = {best_cov: cuped_summary(y, x_cov)}
        red = float(D["cupac"]["planned_variance_reduction"])
        for r in scan:
            n = r["n_per_group_for_expected"]
            r["n_per_group_for_expected_cuped"] = int(np.ceil(n * (1 - red))) if n else None
            r["days_for_expected"] = experiment_days(n, 2, ab["daily_eligible_users"], ab["traffic_share_per_arm"]) if n else None
            r["days_for_expected_cuped"] = (experiment_days(r["n_per_group_for_expected_cuped"], 2, ab["daily_eligible_users"],
                                                            ab["traffic_share_per_arm"]) if n else None)

        rows = []
        alpha, power = ab["alpha"], ab["power"]
        targets = [(f"+{int(m * 100)}%", m) for m in ab["mde_rel"]]
        if diff["relative"] > 0:                         # 冻结预算下的离线点估计，只作敏感性场景
            targets.append(("offline_primary", diff["relative"]))
        for name, rel in targets:
            n = sample_size_two_proportions(pA, pA * (1 + rel), alpha, power)
            n_c = int(np.ceil(n * (1 - red)))
            rows.append({"scenario": name, "mde_relative": rel, "p_baseline": pA, "p_treatment": pA * (1 + rel),
                         "n_per_group": n, "n_per_group_cuped": n_c, "sample_saving": 1 - n_c / n,
                         "days": experiment_days(n, 2, ab["daily_eligible_users"], ab["traffic_share_per_arm"]),
                         "days_cuped": experiment_days(n_c, 2, ab["daily_eligible_users"], ab["traffic_share_per_arm"])})
        ss = pd.DataFrame(rows)
        ss["recommended_days"] = np.maximum(np.ceil(ss["days"]), ab["min_days"]).astype(int)
        ss["recommended_days_cuped"] = np.maximum(np.ceil(ss["days_cuped"]), ab["min_days"]).astype(int)
        ss.to_csv(ctx.artifacts / "ab_sample_size.csv", index=False)

        n10 = int(ss.loc[ss["scenario"] == "+10%", "n_per_group"].iloc[0])
        n_sim = int(min(n10, len(y) // 4))
        sim = cuped_simulation(y, covs[best_cov], int(ab["cuped_sims"]), n_sim, effect_abs=0.10 * y.mean(), seed=ctx.seed)

        gate = {"min_days": ab["min_days"],
                "randomization_unit": "user_id（登录用户；未登录用 device_id 并在报告中单列）",
                "bucketing": "hash(user_id, experiment_salt) mod 1000 → 分桶；营销层与推荐/排序层正交分层，同层互斥",
                "arms": {"A_control_policy": "响应模型前 B% 触达（现网基线）", "B_treatment_policy": f"{label(champ)} 前 B% 触达",
                         "holdout": "全局 5% 长期不触达对照（衡量两种策略的绝对增量与长期效应）"},
                "budget_frac": B, "srm_check": {"test": "卡方拟合优度（每日 + 累计）", "alarm_p_value": ab["srm_p_threshold"],
                                                "action": f"p < {ab['srm_p_threshold']} 时立即暂停放量并排查分流 / 日志"},
                "ramp_plan": ab["ramp_plan"], "ramp_rule": "每档至少 1 个完整周（覆盖周内效应），护栏指标无显著恶化才放量",
                "guardrails": ab["guardrails"],
                "contamination_control": ["同一用户在实验期内锁定分组（sticky assignment）",
                                          "排除同期其他营销实验的用户或做正交分层",
                                          "按用户而非曝光随机化，避免同人跨组"],
                "decision_rule": "主指标（人均访问 / 转化）双侧 α=0.05 显著为正且护栏无显著恶化 → 全量；否则回滚",
                "peeking": "固定样本量，不中途看 p 值停止；如需中期分析用 O'Brien-Fleming α 消耗"}
        result = {"champion": champ, "policy_values_ipw": values, "uplift_vs_response_policy": diff,
                  "primary_result": primary, "exploratory_results": scan,
                  "policy_value_estimator": "e(X) 加权自归一化 Hájek（交叉拟合 e_hat）；并列得分按比例分摊；SE 为线性化配对",
                  "estimator_check": check,
                  "mde_for_test_size": {"n_per_group": len(y) // 2, "mde_abs": mde_for_n(pA, len(y) // 2, alpha, power),
                                        "mde_relative": mde_for_n(pA, len(y) // 2, alpha, power) / pA},
                  "sample_size": ss.to_dict(orient="records"),
                  "cuped": {"covariates": cuped, "chosen": best_cov, "chosen_on": "policy_valid",
                            "planned_variance_reduction": red, "test_variance_reduction": cuped[best_cov]["variance_reduction"],
                            "policy_valid_candidates": D["cupac"]["candidates"],
                            "simulation": sim, "note": "协变量只依赖处理前特征 f0–f11，不受处理影响，满足 CUPED 前提"},
                  "gate": gate, "assumptions": {k: ab[k] for k in ("alpha", "power", "daily_eligible_users", "traffic_share_per_arm")}}
        ctx.save(result, "ab_plan.json")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        s2 = ss[ss["scenario"].str.startswith("+")]
        x = np.arange(len(s2))
        w = 0.36
        for ax, (c0, c1, ttl, yl) in zip(axes, [("n_per_group", "n_per_group_cuped", "Sample size per group", "Users per group"),
                                                 ("days", "days_cuped", "Days to reach sample size", "Days")]):
            ax.bar(x - w / 2 - 0.01, s2[c0], width=w, color="#84b9f3", label="Plain t-test")
            ax.bar(x + w / 2 + 0.01, s2[c1], width=w, color="#1757ac", label=f"CUPED ({best_cov})")
            for xi, v0, v1 in zip(x, s2[c0], s2[c1]):
                ax.text(xi - w / 2, v0, f"{v0:,.0f}" if c0 == "n_per_group" else f"{v0:.1f}", ha="center", va="bottom", fontsize=8)
                ax.text(xi + w / 2, v1, f"{v1:,.0f}" if c0 == "n_per_group" else f"{v1:.1f}", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x, [f"MDE {s}" for s in s2["scenario"]])
            ax.set(title=ttl, ylabel=yl)
            ax.grid(axis="x", visible=False)
        axes[0].legend(loc="upper right")
        axes[1].axhline(ab["min_days"], color="#ec4647", ls="--", lw=1.2)
        axes[1].text(len(s2) - 0.5, ab["min_days"], f" {ab['min_days']}-day floor (full weeks)", ha="right", va="bottom", fontsize=8, color=MUTED)
        fig.suptitle(f"A/B sizing: α={alpha}, power={power}, baseline visit rate {pA:.2%}; "
                     f"{ab['daily_eligible_users']:,} eligible users/day, {ab['traffic_share_per_arm']:.0%} per arm",
                     x=0.01, ha="left", fontsize=10.5)
        save(fig, ctx.artifacts / "ab_sample_size_cuped.png")
        info.update({"champion": champ, "cuped_reduction": red})
    print(f"p_A={pA:.5f} p_B={values['uplift_topB']['rate']:.5f} rel={diff['relative']:.4f}±{diff['se'] / pA:.4f}")
    print(ss[["scenario", "n_per_group", "n_per_group_cuped", "days", "days_cuped"]].to_string(index=False))
    print({k: round(v["variance_reduction"], 4) for k, v in cuped.items()}, "sim:", {k: round(v, 4) for k, v in sim.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
