"""阶段 10（V2.1 收尾分析，只读，不参与选模）：同一资金上限下，按预测增益选人是否比按预测响应选人带来更高的离线估计净收益。

- 四种规则只改变排序：response、uplift、response_per_cost（r/c）、uplift_per_cost（V·τ̂/c）；可投人群、逐用户成本、
  整数预算、并列哈希与“放不下就跳过”的补齐逻辑完全共用，不给 uplift 单独加正收益过滤器；
- 四种成本场景：固定、独立随机（把正相关场景的成本按行标识置换，5 个种子）、与响应正相关（V2 的假设）、负相关；
  后三者的档位人数与总成本相同。成本只由冻结切点、行标识与种子生成，不读取结果、曝光或残差；
- 收益：I(π) = Σπψ（DR 相对不投放的增量访问）、S(π) = 实际模拟支出、P(π) = V·I − S；配对差 ΔP = Σ(π_B − π_A)(Vψ − c)；
- 参考对照在配置里预先写定：独立成本、资金上限 30%、uplift_per_cost − response_per_cost，对 5 个成本种子逐用户取平均；
  主区间为批次级 Bootstrap（每轮重算总成本、资金上限与选择边界），固定名单区间只作诊断。
成本是模拟假设，不是采购价；净收益不是线上利润。这份 Test 在 V1 已被看过，本分析是回顾性的，不替换 30% 人数主结果。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from src.causal.policy_gap import aipw_psi
from src.causal.policy_value import dr_pair
from src.data.loader import split_path
from src.metrics.uplift_metrics import bootstrap_p_value, holm_adjust, mc_error, percentile_ci
from src.optimization.monetary_policy import (allocate, bootstrap_reference, budget_units, cost_scenarios, ranking_order,
                                              rule_scores, stable_keys, validate_config)
from src.policy.analysis import analysis_identity, publish, require_inputs
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.utils.config import ROOT, context_from_cli
from src.utils.fingerprint import array_sha256, set_sha256
from src.utils.plotting import MUTED, plt, save
from src.utils.reproducibility import Timer, peak_rss_gb, save_json

CODE = ["experiments/10_monetary_budget.py", "src/optimization/monetary_policy.py", "src/optimization/pacing.py",
        "src/causal/policy_gap.py", "src/causal/policy_value.py", "src/policy/analysis.py"]
PAIRS = (("main", "response_per_cost", "uplift_per_cost"), ("raw_ranking", "response", "uplift"),
         ("cost_adjust_response", "response", "response_per_cost"), ("cost_adjust_uplift", "uplift", "uplift_per_cost"))
Z = float(norm.ppf(0.975))
STYLE = {"response": ("#9c9c9c", ":", "Response"), "uplift": ("#84b9f3", ":", "Uplift"),
         "response_per_cost": ("#4a4a4a", "-", "Response / cost"), "uplift_per_cost": ("#1757ac", "-", "Uplift / cost")}
TITLE = {"fixed": "Fixed cost", "independent": "Independent cost (mean of 5 seeds, min–max bars)",
         "positive": "Cost rises with response (V2 assumption)", "negative": "Cost falls with response"}


def plot_profit(pol: pd.DataFrame, scenarios: list[str], value: float, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True)
    for ax, sc in zip(axes.ravel(), scenarios):
        d = pol[pol["cost_scenario"] == sc]
        for k, (rule, (c, ls, lab)) in enumerate(STYLE.items()):
            g = d[d["policy"] == rule].groupby("budget_frac")["net_profit_per_1k"].agg(["mean", "min", "max"])
            x = g.index.to_numpy() * 100 + (k - 1.5) * 0.5
            ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], color=c, ls=ls, marker="o", ms=4,
                        capsize=2, lw=1.4, label=lab)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(TITLE[sc], fontsize=10)
        ax.set_xticks([10, 20, 30, 50], ["10%", "20%", "30%", "50%"])
    for ax in axes[1]:
        ax.set_xlabel("Money cap (% of the cost of targeting everyone)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Net profit per 1,000 eligible users")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Offline DR net profit under the same money cap (simulated costs, V = {value:g} per visit; 4 evaluated caps)",
                 x=0.01, ha="left", fontsize=11)
    save(fig, path)


def main() -> None:
    ctx = context_from_cli("10_monetary_budget", add_args=lambda p: p.add_argument("--config", default="configs/monetary_analysis.yaml"))
    require_inputs(ctx)
    raw = yaml.safe_load((ROOT / ctx.args["config"]).read_text(encoding="utf-8"))
    M = validate_config(raw)
    tgt = M["target"]
    if tgt != ctx.cfg["target"]:
        raise ValueError("monetary_analysis.target 与主目标不一致")
    pol = require_frozen(ctx)
    if pol["mode"] != ctx.mode:                              # 命令行模式覆盖 parent_mode，但父产物必须真的是该模式
        raise ValueError(f"父运行模式 {pol['mode']} ≠ {ctx.mode}")
    if ctx.mode == "smoke":
        M = dict(M, bootstrap_reps=min(int(M["bootstrap_reps"]), 200), bootstrap_min_reps=50, bootstrap_probe_reps=10)
    M = dict(M, parent_mode=ctx.mode)
    D = pol["decisions"]
    ident = analysis_identity(ctx, pol, "monetary", M, CODE, [ctx.processed / f"preds_{tgt}_test.parquet", split_path(ctx, "criteo", "test")])
    V, unit, ps = float(M["value_per_visit"]), float(M["cost_unit"]), M["primary_scenario"]
    with Timer() as tm:
        pt = load_scored(ctx, tgt, "test")
        y, t = pt[tgt].to_numpy(float), pt["treatment"].to_numpy(float)
        e, m0, m1 = pt["e_hat"].to_numpy(), pt["mu0_hat"].to_numpy(), pt["mu1_hat"].to_numpy()
        psi = aipw_psi(y, t, e, m0, m1)
        r, tau, rid = pt[D["baseline"]].to_numpy(float), pt[D["model"]].to_numpy(float), pt["row_id"].to_numpy()
        n = len(y)
        ties = stable_keys(rid, int(M["tie_seed"]))
        costs = cost_scenarios(r, D["cost_tier_cuts_response_score"], M["tier_cost_units"], int(M["fixed_cost_units"]), rid,
                               M["cost_scenarios"], M["random_cost_seeds"], int(M["tie_seed"]))
        tag = {"parent_run_id": pol["run_id"], "analysis_id": ident["analysis_id"], "decision_sha256": pol["decision_sha256"]}

        diag, rows, pairs, vsens = [], [], [], []
        fam = {}                                             # 预先列出的检验族：main 对照 × 4 场景 × 4 预算（独立成本先逐用户平均）
        ref = {"contrib": np.zeros(n), "seeds": [], "costs": [], "oa": [], "ob": [], "spend": {"a": [], "b": []}, "n": {"a": [], "b": []}}
        fixed_same = {}
        for key, c in costs.items():
            sc, seed = (key.split("_")[0], int(key.split("_")[1])) if key.startswith("independent_") else (key, None)
            cm = c * unit
            total = int(c.sum())
            diag.append({**tag, "cost_scenario": sc, "cost_seed": seed, "cost_fingerprint": array_sha256(c)[:16], "n_users": n,
                         **{f"n_cost_{u}": int((c == u).sum()) for u in sorted({*M["tier_cost_units"], int(M["fixed_cost_units"])})},
                         "total_cost": total * unit, "mean_cost": float(cm.mean()),
                         "corr_response_score": float(np.corrcoef(c, r)[0, 1]) if c.std() > 0 else None,
                         "corr_predicted_uplift": float(np.corrcoef(c, tau)[0, 1]) if c.std() > 0 else None,
                         "corr_dr_gain": float(np.corrcoef(c, psi)[0, 1]) if c.std() > 0 else None})
            orders = {p: ranking_order(rule_scores(p, r, tau, c.astype(float), V), ties) for p in M["policies"]}
            for b in M["budget_fractions"]:
                pct = int(round(b * 100))
                B = budget_units(c, pct)
                base = {**tag, "cost_scenario": sc, "cost_seed": seed, "budget_frac": b}
                X, P = {}, {}
                for p in M["policies"]:
                    x, spent = allocate(orders[p], c, B)
                    sel = x == 1
                    inc, S, k = float(psi[sel].sum()), spent * unit, int(sel.sum())
                    P[p] = V * inc - S
                    X[p] = x
                    rows.append({**base, "policy": p, "status": "ok", "budget_cap": B * unit, "spend": S, "unspent": (B - spent) * unit,
                                 "n_selected": k, "share_selected": k / n, "mean_cost_selected": S / k if k else None,
                                 **{f"share_cost_{u}": float((c[sel] == u).mean()) if k else None for u in M["tier_cost_units"]},
                                 "n_selected_negative_uplift": int((tau[sel] < 0).sum()), "incremental_visits": inc,
                                 "incremental_visits_se": float(np.sqrt(n) * np.std(x * psi, ddof=1)), "net_profit": P[p],
                                 "net_profit_per_1k": P[p] / n * 1000, "roi": P[p] / S if S > 0 else None,
                                 "selection_sha256": set_sha256(rid[sel])[:16]})
                if sc == "fixed" and b == ps["budget_fraction"]:
                    fixed_same = {"response": int((X["response"] != X["response_per_cost"]).sum()),
                                  "uplift": int((X["uplift"] != X["uplift_per_cost"]).sum())}
                for name, pa, pb in PAIRS:
                    if not {pa, pb} <= set(M["policies"]):
                        continue
                    d = X[pb].astype(np.float64) - X[pa]
                    g, h = d * psi, d * cm                   # 逐用户增量访问与支出差
                    dI, dS = float(g.sum()), float(h.sum())
                    var_g, var_h, cov = g.var(ddof=1), h.var(ddof=1), float(np.cov(g, h)[0, 1])
                    se_i = float(np.sqrt(n * var_g))
                    for v in sorted({V, *map(float, M["secondary_value_grid"])}):
                        dP = v * dI - dS
                        se = float(np.sqrt(max(n * (v ** 2 * var_g - 2 * v * cov + var_h), 0.0)))
                        rec = {**base, "pair": name, "policy_a": pa, "policy_b": pb, "value_per_visit": v, "d_net_profit": dP,
                               "d_net_profit_se": se, "ci_low": dP - Z * se, "ci_high": dP + Z * se, "d_net_profit_per_1k": dP / n * 1000,
                               "d_visits": dI, "d_visits_se": se_i, "d_spend": dS}
                        if v == V:
                            if abs(dP - (P[pb] - P[pa])) > 1e-6 * max(1.0, abs(P[pa]), abs(P[pb])):
                                raise AssertionError(f"净收益差对账失败：{base} {name}")
                            pairs.append({**rec, "d_n_selected": int(d.sum()), "share_users_different": float((d != 0).mean()),
                                          "break_even_value": dS / dI if abs(dI) > 2 * se_i and dS * dI > 0 else None,
                                          "interval": "固定名单的线性化诊断区间，不含批次重新分配的波动"})
                        vsens.append(rec)
                    if name == "main":
                        acc = fam.setdefault((sc, b), [np.zeros(n), 0])
                        acc[0] += V * g - h
                        acc[1] += 1
                        if sc == ps["cost"] and b == ps["budget_fraction"]:
                            ref["contrib"] += V * g - h
                            ref["seeds"].append({"cost_seed": seed, "d_net_profit": V * dI - dS, "d_visits": dI, "d_spend": dS})
                            ref["costs"].append(c)
                            ref["oa"].append(orders[pa])
                            ref["ob"].append(orders[pb])
                            for arm, pp_ in (("a", pa), ("b", pb)):
                                ref["spend"][arm].append(rows[-len(M["policies"]) + M["policies"].index(pp_)]["spend"])
                                ref["n"][arm].append(int(X[pp_].sum()))
                                chk = dr_pair(y, t, e, m0, m1, np.zeros(n), X[pp_].astype(float))["delta"] * n
                                if abs(chk - float(psi[X[pp_] == 1].sum())) > 1e-6 * max(1.0, abs(chk)):
                                    raise AssertionError("增量访问与 dr_pair(不投放, 策略) × N 不一致")
            print(f"  {key}: total cost {total * unit:,.1f}", flush=True)
        if (ps["policy_a"], ps["policy_b"]) != PAIRS[0][1:]:
            raise ValueError("参考对照必须是 uplift_per_cost − response_per_cost")

        # 检验族（固定名单线性化 p 值 + Holm），只作敏感性
        pv, fam_rows = {}, {}
        for (sc, b), (acc, m) in fam.items():
            q = acc / m
            est, se = float(q.sum()), float(np.sqrt(n) * q.std(ddof=1))
            pv[f"{sc}@{b:.0%}"] = float(2 * norm.sf(abs(est / se))) if se > 0 else 1.0
            fam_rows[f"{sc}@{b:.0%}"] = {"d_net_profit": est, "se": se, "ci_low": est - Z * se, "ci_high": est + Z * se}
        holm = holm_adjust(pv)
        for k in fam_rows:
            fam_rows[k] |= {"p_value": pv[k], "p_holm": holm[k], "significant_holm": holm[k] < 0.05}

        # 参考对照：先试跑估时，再定轮数
        pct = int(round(ps["budget_fraction"] * 100))
        with Timer() as tp:
            bootstrap_reference(psi, ref["costs"], ref["oa"], ref["ob"], pct, V, unit, int(M["bootstrap_probe_reps"]), ctx.seed + 1)
        per = tp.seconds / int(M["bootstrap_probe_reps"])
        reps = int(M["bootstrap_reps"])
        if per * reps / 60 > float(M["bootstrap_max_minutes"]):
            reps = max(int(M["bootstrap_min_reps"]), int(float(M["bootstrap_max_minutes"]) * 60 / per))
        print(f"  probe {per:.2f}s/round, peak RSS {peak_rss_gb():.1f} GB → {reps} rounds", flush=True)
        with Timer() as tb:
            bs = bootstrap_reference(psi, ref["costs"], ref["oa"], ref["ob"], pct, V, unit, reps, ctx.seed)
        q = ref["contrib"] / len(ref["costs"])
        est, se = float(q.sum()), float(np.sqrt(n) * q.std(ddof=1))
        bci = {k: percentile_ci(v) for k, v in bs.items()}
        p_b = bootstrap_p_value(bs["d_profit"])
        sd_ = [s["d_net_profit"] for s in ref["seeds"]]

    pol_tab, pair_tab = pd.DataFrame(rows), pd.DataFrame(pairs)
    over = pol_tab["spend"] > pol_tab["budget_cap"] + 1e-9
    if over.any() or len(pol_tab) != len(costs) * len(M["budget_fractions"]) * len(M["policies"]):
        raise AssertionError("存在超预算或矩阵行数不对")
    tiers = [d for d in diag if d["cost_scenario"] != "fixed"]
    same_margin = len({tuple(d[f"n_cost_{u}"] for u in M["tier_cost_units"]) for d in tiers}) == 1
    if not same_margin:
        raise AssertionError("分档场景的档位人数不一致")
    reference = {"definition": ps, "value_per_visit": V, "n_users": n, "cost_seeds": M["random_cost_seeds"],
                 "d_net_profit": est, "d_net_profit_per_1k": est / n * 1000,
                 "d_visits": float(np.mean([s["d_visits"] for s in ref["seeds"]])), "d_spend": float(np.mean([s["d_spend"] for s in ref["seeds"]])),
                 "batch_bootstrap": {"n_boot": reps, "ci": list(bci["d_profit"]), "ci_per_1k": [v / n * 1000 for v in bci["d_profit"]],
                                     "d_visits_ci": list(bci["d_visits"]), "d_spend_ci": list(bci["d_spend"]), "p_value": p_b,
                                     "covers_zero": bool(bci["d_profit"][0] <= 0 <= bci["d_profit"][1]),
                                     "ci_mc_halfwidth": mc_error(bs["d_profit"], p_b)["ci_endpoint_mc_halfwidth"],
                                     "scope": "用户有放回抽样；A/B 与 5 个成本场景共享抽样；每轮重算总成本、资金上限与选择边界；nuisance 与成本向量固定"},
                 "fixed_list_ci": [est - Z * se, est + Z * se], "fixed_list_se": se,
                 "cost_seed_range": [min(sd_), max(sd_)], "per_seed": ref["seeds"],
                 "spend_a": float(np.mean(ref["spend"]["a"])), "spend_b": float(np.mean(ref["spend"]["b"])),
                 "n_selected_a": float(np.mean(ref["n"]["a"])), "n_selected_b": float(np.mean(ref["n"]["b"]))}
    summary = {**tag, "analysis": "monetary", "config": M, "config_sha256": ident["analysis_config_sha256"], "reference": reference,
               "family_main_pair": fam_rows, "family_rule": "预先列出：uplift_per_cost − response_per_cost × 4 场景 × 4 预算；固定名单线性化 p 值，Holm 校正；只作敏感性",
               "n_policy_rows": len(pol_tab), "same_tier_margins": same_margin, "fixed_cost_users_changed_by_cost_division": fixed_same,
               "max_unspent": float(pol_tab["unspent"].max()),
               "limits": ["成本与单位访问价值是模拟假设，不是采购价或线上利润", "这份 Test 在 V1 已被看过，本分析为回顾性，不替换 30% 人数主结果",
                          "区间跨零不代表两种规则等效", "未运行可选的“校准 + 求解器 + 正收益过滤”联合方案"]}
    publish(ctx, ident, {
        "monetary_policy.csv": lambda f: pol_tab.to_csv(f, index=False),
        "monetary_pairs.csv": lambda f: pair_tab.to_csv(f, index=False),
        "cost_diagnostics.csv": lambda f: pd.DataFrame(diag).to_csv(f, index=False),
        "value_sensitivity.csv": lambda f: pd.DataFrame(vsens).to_csv(f, index=False),
        "monetary_summary.json": lambda f: save_json(summary, f),
        "net_profit_by_budget.png": lambda f: plot_profit(pol_tab, M["cost_scenarios"], V, f)},
        {"seconds": round(tm.seconds, 1), "probe_seconds_per_round": round(per, 3), "bootstrap_seconds": round(tb.seconds, 1),
         "peak_rss_gb": round(peak_rss_gb(), 2)})
    print(f"analysis_id={ident['analysis_id']}  rows={len(pol_tab)}  ({tm.seconds:.0f}s)")
    print(f"reference ΔP={est:+.2f} ({est / n * 1000:+.4f}/1k)  batch CI [{bci['d_profit'][0]:+.2f}, {bci['d_profit'][1]:+.2f}]  "
          f"fixed-list CI [{est - Z * se:+.2f}, {est + Z * se:+.2f}]  seeds [{min(sd_):+.2f}, {max(sd_):+.2f}]")
    print(pd.DataFrame(fam_rows).T[["d_net_profit", "ci_low", "ci_high", "p_holm"]].to_string())


if __name__ == "__main__":
    main()
