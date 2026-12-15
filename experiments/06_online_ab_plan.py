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
from src.experiment.ab_design import (cuped_simulation, cuped_summary, ht_constant_policy_value, mde_for_n,
                                      obf_boundaries, plan_sample_size, policy_value_hajek, ramp_schedule,
                                      sample_size_two_proportions, topk_policy, weighted_uplift)
from src.metrics.uplift_metrics import compute_uplift_at_k
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.utils.config import context_from_cli
from src.utils.plotting import label, plt, save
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
    tgt, ab = cfg["target"], cfg["ab"]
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
        cuped = {best_cov: cuped_summary(y, x_cov)}
        red = float(D["cupac"]["planned_variance_reduction"])
        # ---------------- 实验规划（V2）：从业务最小有意义效果倒推；规划基准取 Policy Valid，Test 只报告实际表现
        alpha, power = ab["alpha"], ab["power"]
        daily, share = float(ab["daily_eligible_users"]), float(ab["traffic_share_per_arm"])
        pvp = load_scored(ctx, tgt, "policy_valid")
        p_plan = policy_value_hajek(pvp[tgt].to_numpy(float), pvp["treatment"].to_numpy(float),
                                    topk_policy(pvp[D["baseline"]].to_numpy(), B), pvp["e_hat"].to_numpy())["value"]
        var_scen = {"none": 0.0, "conservative": red * float(ab["conservative_cuped_factor"]), "validation": red}
        mw = float(ab["min_worthwhile_rel"])
        mdes = [("min_worthwhile", mw), ("half_min_worthwhile", mw / 2)] + [(f"+{m * 100:g}%", float(m)) for m in ab["mde_rel"]]
        if diff["relative"] > 0:                         # 冻结预算下的离线点估计，只作敏感性场景，不当作必然能检出的真值
            mdes.append(("offline_primary_sensitivity", diff["relative"]))
        rows = []
        for name, rel in mdes:
            for vs, rr in var_scen.items():
                pl = plan_sample_size(p_plan, rel, alpha, power, rr, daily, share)
                rows.append({"scenario": name, "variance_scenario": vs, "p_baseline": p_plan, **pl,
                             "recommended_days": max(pl.get("days", 0), int(ab["min_days"])) if pl["status"] == "ok" else None})
        ss = pd.DataFrame(rows)
        ss.to_csv(ctx.artifacts / "ab_sample_size.csv", index=False)
        for r in scan:                                   # 探索性扫描：只在差值为正时给出检出所需样本，标注为探索
            pl0 = plan_sample_size(r["p_response_policy"], r["relative"], alpha, power, 0.0, daily, share)
            pl1 = plan_sample_size(r["p_response_policy"], r["relative"], alpha, power, red, daily, share)
            ok = pl0["status"] == "ok"
            r |= {"n_per_group_for_expected": pl0["n_per_group"] if ok else None, "n_per_group_for_expected_cuped": pl1["n_per_group"] if ok else None,
                  "days_for_expected": pl0["days"] if ok else None, "days_for_expected_cuped": pl1["days"] if ok else None}
        main = next(r for r in rows if r["scenario"] == "min_worthwhile" and r["variance_scenario"] == "validation")
        seq = obf_boundaries(int(ab["interim_looks"]), alpha, power, seed=ctx.seed)
        n_seq = int(np.ceil(main["n_per_group"] * seq["max_sample_inflation"]))
        ramp = ramp_schedule(n_seq, daily, float(ab["holdout_share"]), list(ab["ramp_plan"]), int(ab["ramp_stage_min_days"]))

        # 仿真：A/A、目标 MDE、半个 MDE；用规划的每组样本量（受 Test 规模限制时如实记录缩小后的规模）
        n_sim = int(min(main["n_per_group"], len(y) // 4))
        sims = {k: cuped_simulation(y, x_cov, int(ab["cuped_sims"]), n_sim, effect_abs=p_plan * rel, seed=ctx.seed + j)
                for j, (k, rel) in enumerate((("target_mde", mw), ("half_mde", mw / 2)))}
        sims["scale"] = {"planned_n_per_group": main["n_per_group"], "simulated_n_per_group": n_sim,
                         "capped_by_test_size": n_sim < main["n_per_group"], "outcome_pool": "Test 的真实 visit（无处理效应注入时即 A/A）"}

        gate = {"min_days": ab["min_days"], "observation_window_days": ab["observation_window_days"],
                "primary_metric": "每位合格用户在统一观察窗内是否访问（分母含两组策略下未被触达的用户）",
                "randomization_unit": "user_id（登录用户；未登录用 device_id 并在报告中单列）",
                "bucketing": "hash(user_id, experiment_salt) mod 1000 → 分桶；营销层与推荐/排序层正交分层，同层互斥",
                "arms": {"A_control_policy": f"响应模型前 {B:.0%} 触达（现网基线）", "B_treatment_policy": f"{label(champ)} 前 {B:.0%} 触达（冻结策略）",
                         "holdout": f"全局 {ab['holdout_share']:.0%} 长期不触达对照（先于分组扣除，衡量两种策略的绝对增量与长期效应）"},
                "allocation_fields": {"per_group_share_fixed_plan": share, "within_group_targeting_share": B, "global_holdout_share": ab["holdout_share"]},
                "budget_frac": B, "srm_check": {"test": "卡方拟合优度（每日 + 累计）", "alarm_p_value": ab["srm_p_threshold"],
                                                "action": f"p < {ab['srm_p_threshold']} 时立即暂停放量并排查分流 / 日志"},
                "ramp_plan": ab["ramp_plan"], "ramp_definition": ramp["definition"],
                "ramp_rule": f"每档至少 {ab['ramp_stage_min_days']} 天（覆盖周内效应），护栏满足非劣界才放量",
                "guardrails": ab["guardrails"], "guardrail_noninferiority_rel": ab["guardrail_noninferiority_rel"],
                "guardrail_rule": f"护栏的相对恶化的 95% 置信上界须低于 {ab['guardrail_noninferiority_rel']:.0%}；“未显著恶化”不等于满足安全裕度",
                "contamination_control": ["同一用户在实验期内锁定分组（sticky assignment）",
                                          "排除同期其他营销实验的用户或做正交分层",
                                          "按用户而非曝光随机化，避免同人跨组"],
                "decision_rule": "主指标在最终分析（或越过 O'Brien-Fleming 边界的中期分析）显著为正且护栏满足非劣界 → 全量；否则回滚",
                "stop_rules": ["SRM 报警", "任一护栏越过非劣界", "中期分析越过无效边界或有害方向的边界"],
                "rollback": "停止 B 组投放、恢复 A 策略；数据、日志与冻结策略文件保留以便复盘",
                "peeking": f"预定 {seq['n_looks']} 次分析（等信息间隔）的 O'Brien-Fleming 边界 {[round(z, 3) for z in seq['z_boundaries']]}，"
                           f"最大样本量需放大 {seq['max_sample_inflation']:.3f} 倍；不按 p 值随意停止"}
        result = {"champion": champ, "policy_values_ipw": values, "uplift_vs_response_policy": diff,
                  "primary_result": primary, "exploratory_results": scan,
                  "policy_value_estimator": "e(X) 加权自归一化 Hájek（交叉拟合 e_hat）；并列得分按比例分摊；SE 为线性化配对",
                  "estimator_check": check,
                  "mde_for_test_size": {"n_per_group": len(y) // 2, "mde_abs": mde_for_n(pA, len(y) // 2, alpha, power),
                                        "mde_relative": mde_for_n(pA, len(y) // 2, alpha, power) / pA},
                  "planning": {"p_baseline_policy_valid": p_plan, "p_baseline_test": pA, "min_worthwhile_rel": mw,
                               "min_worthwhile_note": "业务假设：低于该相对提升不足以覆盖触达与实施成本，需业务方确认",
                               "variance_scenarios": var_scen, "main": main, "sequential": seq,
                               "n_per_group_with_sequential": n_seq, "ramp_schedule": ramp,
                               "duration_note": "未计入爬坡外的结果回收窗口、用户重复进入或节假日流量变化；按日样本假设每日合格用户互不重复"},
                  "sample_size": ss.to_dict(orient="records"),
                  "cuped": {"covariates": cuped, "chosen": best_cov, "chosen_on": "policy_valid",
                            "planned_variance_reduction": red, "test_variance_reduction": cuped[best_cov]["variance_reduction"],
                            "policy_valid_candidates": D["cupac"]["candidates"],
                            "simulations": sims, "note": "协变量只依赖处理前特征 f0–f11，不受处理影响，满足 CUPED 前提"},
                  "gate": gate, "assumptions": {k: ab[k] for k in ("alpha", "power", "daily_eligible_users", "traffic_share_per_arm",
                                                                   "holdout_share", "observation_window_days")}}
        ctx.save(result, "ab_plan.json")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        okr = ss[ss["status"] == "ok"]
        scen_order = list(dict.fromkeys(okr["scenario"]))
        x = np.arange(len(scen_order))
        wbar = 0.26
        colors = {"none": "#84b9f3", "conservative": "#4f95e8", "validation": "#1757ac"}
        for k, vs in enumerate(var_scen):
            d = okr[okr["variance_scenario"] == vs].set_index("scenario").reindex(scen_order)
            for ax, col in zip(axes, ("n_per_group", "days")):
                ax.bar(x + (k - 1) * wbar, d[col], width=wbar, color=colors[vs],
                       label={"none": "No variance reduction", "conservative": "Conservative CUPAC", "validation": "CUPAC (policy-valid estimate)"}[vs])
        for ax, ttl, yl in zip(axes, ("Sample size per group", "Whole days at fixed allocation"), ("Users per group", "Days")):
            ax.set_xticks(x, [s.replace("_", "\n") for s in scen_order], fontsize=7.5)
            ax.set(title=ttl, ylabel=yl, yscale="log")
            ax.grid(axis="x", visible=False)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[1].axhline(ab["min_days"], color="#ec4647", ls="--", lw=1.2)
        fig.suptitle(f"A/B planning from minimum worthwhile effect: α={alpha}, power={power}, policy-valid baseline {p_plan:.2%}; "
                     f"{int(daily):,} eligible users/day, {share:.0%} per arm", x=0.01, ha="left", fontsize=10)
        save(fig, ctx.artifacts / "ab_sample_size_cuped.png")
        info.update({"champion": champ, "cuped_reduction": red})
    print(f"p_A={pA:.5f} p_B={values['uplift_topB']['rate']:.5f} rel={diff['relative']:.4f}±{diff['se'] / pA:.4f}")
    print(ss[["scenario", "variance_scenario", "status", "n_per_group", "days"]].to_string(index=False))


if __name__ == "__main__":
    main()
