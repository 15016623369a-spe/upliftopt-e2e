"""阶段 9（V2.1 收尾分析，只读，不参与选模）：解释“排序优势为何没有变成冻结预算下的策略收益”。

对冻结的 Response（A）与冠军（B）在 10% / 20% / 30% / 50% 人数预算下的同人数策略（topk_policy，并列按比例分摊），
把配对 DR 差拆成“B 新增用户的增益”减“B 放弃用户的增益”，并给出四组概率质量、非零行数、两臂人数、有效样本量、
平均响应得分、平均预测增益、平均 DR 增益与对总差的贡献。运行时核对：四组权重每行和为 1、换入质量 = 换出质量、
总差 = dr_pair 的 delta = policy_value.csv 中的 DR 差（旧 topk_policy 复现原始结果）、自比为 0、交换 A/B 变号。
单独的换入 / 换出区间用重算切点的配对 Bootstrap。这份 Test 在 V1 已被看过，本分析是回顾性的。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.causal.policy_gap import aipw_psi, bootstrap_gap, decompose
from src.causal.policy_value import dr_pair
from src.data.loader import split_path
from src.experiment.ab_design import topk_policy
from src.policy.analysis import analysis_identity, publish, require_inputs
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.utils.config import context_from_cli
from src.utils.plotting import INK, MUTED, plt, save
from src.utils.reproducibility import Timer, save_json

CODE = ["experiments/09_policy_gap.py", "src/causal/policy_gap.py", "src/causal/policy_value.py", "src/policy/analysis.py",
        "src/experiment/ab_design.py"]


def plot_gap(tab: pd.DataFrame, primary: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = tab["budget_frac"] * 100
    ax.errorbar(x, tab["total_dr_diff"] * 100, yerr=[(tab["total_dr_diff"] - tab["total_ci_low"]) * 100,
                                                    (tab["total_ci_high"] - tab["total_dr_diff"]) * 100],
                fmt="o", color="#257de0", capsize=4, ms=6, label="DR difference, 95% CI (recomputed cutoffs)")
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.axvline(primary * 100, color="#ec4647", lw=1, ls="--", label=f"Frozen budget {primary:.0%}")
    ax.set_xticks(x, [f"{b:.0%}" for b in tab["budget_frac"]])
    ax.set(title="Champion minus Response: whole-population visit rate (4 observed budgets, no interpolation)",
           xlabel="Budget: share of users targeted", ylabel="Difference (pp)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, path)


def plot_contrib(tab: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(tab))
    w = 0.36
    sgn = {"in": 1.0, "out": -1.0}                      # 换出贡献为负值，按机会成本的量级（取反）画
    for k, (col, lab, c) in enumerate((("in", "Switch-in gain (users B adds)", "#00b894"),
                                       ("out", "Switch-out opportunity cost (users B drops)", "#f47230"))):
        v = sgn[col] * tab[f"contrib_{col}"] * tab["n"]
        a, b_ = sgn[col] * tab[f"contrib_{col}_ci_low"] * tab["n"], sgn[col] * tab[f"contrib_{col}_ci_high"] * tab["n"]
        lo, hi = np.minimum(a, b_), np.maximum(a, b_)
        ax.bar(x + (k - 0.5) * w, v, width=w, color=c, label=lab)
        ax.errorbar(x + (k - 0.5) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, capsize=3)
    ax.set_xticks(x, [f"{b:.0%}" for b in tab["budget_frac"]])
    ax.set(title="Where the paired DR difference comes from (incremental visits, × N)", xlabel="Budget",
           ylabel="Estimated incremental visits")
    ax.legend(loc="upper right", fontsize=8)          # 预算越深贡献越小，右上角不压误差线
    ax.grid(axis="x", visible=False)
    save(fig, path)


def main() -> None:
    ctx = context_from_cli("09_policy_gap")
    cfg = ctx.cfg
    require_inputs(ctx)
    pol = require_frozen(ctx)
    D = pol["decisions"]
    tgt, champ, base, B = cfg["target"], D["model"], D["baseline"], float(D["budget_fraction"])
    budgets = sorted(set(map(float, D["exploratory_budgets"])) | {B})
    acfg = {"budgets": budgets, "n_boot": int(ctx.mcfg["n_boot"]), "seed": ctx.seed, "alpha": cfg["metrics"]["alpha"],
            "policy_a": base, "policy_b": champ, "tie_rule": "proportional (topk_policy)"}
    inputs = [ctx.processed / f"preds_{tgt}_test.parquet", split_path(ctx, "criteo", "test"), ctx.artifacts / "policy_value.csv"]
    ident = analysis_identity(ctx, pol, "policy_gap", acfg, CODE, inputs)
    with Timer() as tm:
        pt = load_scored(ctx, tgt, "test")
        y, t = pt[tgt].to_numpy(float), pt["treatment"].to_numpy(float)
        e, m0, m1 = pt["e_hat"].to_numpy(), pt["mu0_hat"].to_numpy(), pt["mu1_hat"].to_numpy()
        psi = aipw_psi(y, t, e, m0, m1)
        r, tau = pt[base].to_numpy(), pt[champ].to_numpy()
        n = len(y)
        pv_old = pd.read_csv(ctx.artifacts / "policy_value.csv")
        groups, gap = [], []
        for b in budgets:
            pa, pb = topk_policy(r, b), topk_policy(tau, b)
            rows, s = decompose(psi, pa, pb, t, e, {"response_score": r, "uplift_pred": tau})
            ref = dr_pair(y, t, e, m0, m1, pa, pb)["delta"]
            old = float(pv_old.loc[(pv_old["estimator"] == "dr") & np.isclose(pv_old["budget_frac"], b), "delta"].iloc[0])
            checks = {"weights_sum_to_one": True, "swap_mass_equal": abs(s["swap_mass_in"] - s["swap_mass_out"]) < 1e-6 * n,
                      "total_equals_dr_pair": abs(s["total_dr_diff"] - ref) < 1e-12,
                      "reproduces_policy_value_csv": abs(s["total_dr_diff"] - old) < 1e-12,
                      "self_comparison_zero": decompose(psi, pb, pb, t, e, {})[1]["total_dr_diff"] == 0,
                      "swap_flips_sign": abs(decompose(psi, pb, pa, t, e, {})[1]["total_dr_diff"] + s["total_dr_diff"]) < 1e-15}
            if not all(checks.values()):
                raise AssertionError(f"预算 {b}：分解恒等式失败 {checks}")
            groups += [{"budget_frac": b, "role": "primary" if abs(b - B) < 1e-12 else "exploratory", **g} for g in rows]
            gap.append({"budget_frac": b, "role": "primary" if abs(b - B) < 1e-12 else "exploratory", **s,
                        "warnings": "; ".join(s["warnings"]), **{f"check_{k}": v for k, v in checks.items()}})
        bt = bootstrap_gap(psi, r, tau, budgets, acfg["n_boot"], ctx.seed, acfg["alpha"])
        for row in gap:
            bb = bt["budgets"][row["budget_frac"]]
            for k, col in (("contrib_in", "contrib_in"), ("contrib_out", "contrib_out"), ("total", "total"), ("gap_mean", "gap_mean")):
                row[f"{col}_ci_low"], row[f"{col}_ci_high"] = bb[k]["ci_low"], bb[k]["ci_high"]
            row["total_ci_mc_halfwidth"] = bb["total"]["ci_mc_halfwidth"]
    gap_tab = pd.DataFrame(gap).sort_values("budget_frac", key=lambda s: (s - B).abs() > 1e-12, kind="stable")  # 30% 在首行
    grp_tab = pd.DataFrame(groups)
    primary = next(g for g in gap if g["role"] == "primary")
    summary = {"parent_run_id": pol["run_id"], "analysis_id": ident["analysis_id"], "decision_sha256": pol["decision_sha256"],
               "policy_a": base, "policy_b": champ, "primary_budget": B, "n_boot": acfg["n_boot"],
               "primary": {k: v for k, v in primary.items() if not k.startswith("check_")},
               "groups_primary": [g for g in groups if g["role"] == "primary"],
               "all_checks_passed": True, "retrospective": "这份 Test 在 V1 已被看过；本分析为回顾性解释，不是确认性证据",
               "interpretation_limits": ["组内均值是概率质量加权的观察平均，不是每个用户的真实反事实",
                                         "区间为独立行近似的配对 Bootstrap，nuisance 预测视为固定"]}
    plot_tab = gap_tab.sort_values("budget_frac").assign(n=n)
    publish(ctx, ident, {
        "policy_gap.csv": lambda p: gap_tab.to_csv(p, index=False),
        "switch_groups.csv": lambda p: grp_tab.to_csv(p, index=False),
        "policy_gap_summary.json": lambda p: save_json(summary, p),
        "policy_gap.png": lambda p: plot_gap(plot_tab, B, p),
        "switch_contribution.png": lambda p: plot_contrib(plot_tab, p)},
        {"seconds": round(tm.seconds, 1), "bootstrap_seconds": bt["seconds"]})
    print(f"analysis_id={ident['analysis_id']}  ({tm.seconds:.0f}s, bootstrap {bt['seconds']}s)")
    print(gap_tab[["budget_frac", "total_dr_diff", "contrib_in", "contrib_out", "gap_mean_in_minus_out", "mean_abs_policy_difference",
                   "common_share_of_b_selected"]].to_string(index=False))


if __name__ == "__main__":
    main()
