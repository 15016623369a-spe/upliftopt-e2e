"""阶段 7：冻结策略的估计器对照与识别诊断（Test）。

1. 同一对策略（A = 响应模型前 B%，B = 冻结冠军前 B%）、同一批用户上，DM / Hájek / DR 三种估计并列：
   主结果只看冻结预算与冻结的主估计器（Hájek），DR 与 DM 是并行评估，不得事后改为主估计器；
2. 两种绝对增量口径对账：前沿口径（触达人群内 e(X) 加权组间差 × 触达人数）与总体口径（全体访问率差 × N）；
3. 识别诊断：重叠性与权重尾部、加权前后 SMD、有效样本量、决策不一致人群、倾向模型（常数 / 逻辑回归 / LightGBM）
   × 裁剪区间的敏感性，以及同一权重下的 ITT、曝光一阶段与 Wald 比值。
运行时断言：同一策略自比差值与 SE 为 0；DR 的“全投 − 全不投”等于 AIPW 平均效应。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.causal.diagnostics import (disagreement_summary, ess_by_policy, ipw_arm_weights, overlap_summary,
                                    wald_with_weights, weighted_smd)
from src.causal.policy_value import aipw_ate, bootstrap_policy_pair, dm_pair, dr_pair, hajek_pair, safe_pair
from src.data.loader import load_split
from src.experiment.ab_design import policy_value_hajek, topk_policy
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.utils.config import context_from_cli
from src.utils.plotting import MUTED, plt, save
from src.utils.reproducibility import Timer, track_stage

ESTIMATORS = ("dm", "hajek", "dr")
CLIPS = ((0.01, 0.99), (0.05, 0.95), (0.10, 0.90))


def increment_with_phi(y, t, pi, e) -> tuple[float, np.ndarray]:
    """前沿口径：Σπ · τ_w(π)，τ_w 为触达人群内 e(X) 加权、各臂自归一化的组间差；返回增量与影响项。"""
    a, b = pi * t / e, pi * (1 - t) / (1 - e)
    sa, sb = a.sum(), b.sum()
    m1, m0 = (a * y).sum() / sa, (b * y).sum() / sb
    s = pi.sum()
    return float(s * (m1 - m0)), s * (a * (y - m1) / sa - b * (y - m0) / sb)


def estimator_rows(y, t, e, m0, m1, pi_a, pi_b, alpha) -> dict[str, dict]:
    return {"dm": safe_pair(dm_pair, m0, m1, pi_a, pi_b, alpha=alpha),
            "hajek": safe_pair(hajek_pair, y, t, e, pi_a, pi_b, alpha=alpha),
            "dr": safe_pair(dr_pair, y, t, e, m0, m1, pi_a, pi_b, alpha=alpha)}


def fit_logistic_propensity(ctx, F: list[str], max_rows: int = 2_000_000) -> tuple[StandardScaler, LogisticRegression, dict]:
    """逻辑回归倾向模型：只在 Train 上拟合（超过 max_rows 时随机子抽样），只用处理前特征。"""
    tr = load_split(ctx, "criteo", "train")
    idx = np.arange(len(tr))
    if len(idx) > max_rows:
        idx = np.sort(np.random.default_rng(ctx.seed).choice(len(idx), max_rows, replace=False))
    X, t = tr[F].to_numpy(np.float64)[idx], tr["treatment"].to_numpy()[idx]
    sc = StandardScaler().fit(X)
    with Timer() as tm:
        lr = LogisticRegression(max_iter=500).fit(sc.transform(X), t)
    return sc, lr, {"n_fit": len(idx), "seconds": round(tm.seconds, 2), "train_mean": float(tr["treatment"].mean())}


def plot_estimators(rows: pd.DataFrame, primary_b: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = {"dm": "#9c9c9c", "hajek": "#257de0", "dr": "#00b894"}
    budgets = sorted(rows["budget_frac"].unique())
    for k, est in enumerate(ESTIMATORS):
        d = rows[(rows["estimator"] == est) & (rows["status"] == "ok")].set_index("budget_frac")
        x = np.array([budgets.index(b) for b in d.index]) + (k - 1) * 0.18
        ax.errorbar(x, d["delta"] * 100, yerr=[(d["delta"] - d["ci_low"]) * 100, (d["ci_high"] - d["delta"]) * 100],
                    fmt="o", color=cols[est], capsize=3, lw=1.6, ms=5, label={"dm": "DM", "hajek": "Hájek (primary)", "dr": "DR (AIPW)"}[est])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(budgets)), [f"{b:.0%}" + (" ★" if abs(b - primary_b) < 1e-12 else "") for b in budgets])
    ax.set(title="Champion minus Response policy: whole-population visit rate (95% CI)", xlabel="Budget (★ = frozen primary)",
           ylabel="Difference (pp)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    save(fig, path)


def main() -> None:
    ctx = context_from_cli("07_policy_evaluation")
    cfg = ctx.cfg
    tgt, F, alpha = cfg["target"], cfg["columns"]["features"], cfg["metrics"]["alpha"]
    with track_stage("07_policy_evaluation", ctx.run_meta) as info:
        pol = require_frozen(ctx)
        D = pol["decisions"]
        champ, base, B = D["model"], D["baseline"], float(D["budget_fraction"])
        pt = load_scored(ctx, tgt, "test")
        y, t = pt[tgt].to_numpy(float), pt["treatment"].to_numpy(float)
        e, e_raw = pt["e_hat"].to_numpy(), pt["e_raw"].to_numpy()
        m0, m1 = pt["mu0_hat"].to_numpy(), pt["mu1_hat"].to_numpy()
        s_a, s_b = pt[base].to_numpy(), pt[champ].to_numpy()
        n = len(y)
        cost = float(cfg["budget"]["criteo"]["cost_per_user"])
        budgets = sorted(set(map(float, D["exploratory_budgets"])) | {B})

        # 运行时恒等式：同一策略自比为 0；DR 的全投 − 全不投 = AIPW 平均效应
        same = dr_pair(y, t, e, m0, m1, topk_policy(s_b, B), topk_policy(s_b, B))
        if same["delta"] != 0 or same["se"] != 0:
            raise AssertionError("同一策略自比的 DR 差值或 SE 不为 0")
        ate_dr = dr_pair(y, t, e, m0, m1, np.zeros(n), np.ones(n))["delta"]
        if abs(ate_dr - aipw_ate(y, t, e, m0, m1)) > 1e-12:
            raise AssertionError("DR 全投 − 全不投 与 AIPW 平均效应不一致")

        rows, recon = [], []
        v_none = policy_value_hajek(y, t, np.zeros(n), e)
        for b in budgets:
            pa, pb = topk_policy(s_a, b), topk_policy(s_b, b)
            role = "primary" if abs(b - B) < 1e-12 else "exploratory"
            for est, r in estimator_rows(y, t, e, m0, m1, pa, pb, alpha).items():
                rows.append({"run_id": pol["run_id"], "decision_sha256": pol["decision_sha256"], "target": tgt, "budget_frac": b,
                             "role": role, "estimator": est, "is_primary_estimator": est == D["primary_estimator"] and role == "primary",
                             "spend_a": cost * pa.sum(), "spend_b": cost * pb.sum(), **r})
            ia, phia = increment_with_phi(y, t, pa, e)
            ib, phib = increment_with_phi(y, t, pb, e)
            hz = hajek_pair(y, t, e, pa, pb, alpha)
            dr = dr_pair(y, t, e, m0, m1, pa, pb, alpha)
            vb_none = {k: dr_pair(y, t, e, m0, m1, np.zeros(n), p)["delta"] * n for k, p in (("a", pa), ("b", pb))}
            recon.append({"budget_frac": b, "role": role, "n_users": n, "n_targeted": float(pb.sum()),
                          "frontier_increment_a": ia, "frontier_increment_b": ib, "frontier_diff": ib - ia,
                          "frontier_diff_se": float(np.sqrt(((phib - phia) ** 2).sum())),
                          "frontier_denominator": "各策略触达人群内的自归一化组间差 × 触达人数",
                          "population_hajek_increment_a": (policy_value_hajek(y, t, pa, e)["value"] - v_none["value"]) * n,
                          "population_hajek_increment_b": (policy_value_hajek(y, t, pb, e)["value"] - v_none["value"]) * n,
                          "population_hajek_diff": hz["delta"] * n, "population_hajek_diff_se": hz["se"] * n,
                          "population_dr_increment_a": vb_none["a"], "population_dr_increment_b": vb_none["b"],
                          "population_dr_diff": dr["delta"] * n, "population_dr_diff_se": dr["se"] * n,
                          "population_denominator": "全体用户（含未触达者）的访问率差 × N",
                          "frontier_minus_population_hajek": (ib - ia) - hz["delta"] * n})
        pv_tab, rec_tab = pd.DataFrame(rows), pd.DataFrame(recon)
        pv_tab.to_csv(ctx.artifacts / "policy_value.csv", index=False)
        rec_tab.to_csv(ctx.artifacts / "estimator_reconciliation.csv", index=False)
        plot_estimators(pv_tab, B, ctx.artifacts / "policy_value_estimators.png")

        # 重算切点的配对 Bootstrap：与线性化区间并列，只作敏感性检查，主结果的区间口径不变（02b 冻结）
        BT = bootstrap_policy_pair(y, t, e, m0, m1, s_a, s_b, budgets, int(ctx.mcfg["n_boot"]), ctx.seed, alpha)
        brows, agree = [], {}
        for b in budgets:
            lin = {r["estimator"]: r for r in rows if r["budget_frac"] == b}
            role = "primary" if abs(b - B) < 1e-12 else "exploratory"
            for est in ("hajek", "dr"):
                L_ = lin[est]
                cover = {"linearized": L_["ci_low"] <= 0 <= L_["ci_high"]}
                brows.append({"budget_frac": b, "role": role, "estimator": est, "method": "linearized", "delta": L_["delta"],
                              "ci_low": L_["ci_low"], "ci_high": L_["ci_high"], "sd": L_["se"],
                              "p_value": float(2 * norm.sf(abs(L_["delta"] / L_["se"]))) if L_["se"] > 0 else None})
                for mode in ("recompute", "fixed"):
                    q = BT["budgets"][b][f"{est}_{mode}"]
                    cover[mode] = q["ci_low"] <= 0 <= q["ci_high"]
                    brows.append({"budget_frac": b, "role": role, "estimator": est, "method": f"bootstrap_{mode}", "delta": q["observed"],
                                  "ci_low": q["ci_low"], "ci_high": q["ci_high"], "sd": q["sd"], "p_value": q["p_value"],
                                  "p_mc_se": q["p_mc_se"], "ci_mc_halfwidth": q["ci_endpoint_mc_halfwidth"]})
                agree[f"{b}:{est}"] = {"ci_covers_zero": cover, "same_conclusion": len(set(cover.values())) == 1,
                                       "sd_ratio_recompute_vs_linearized": BT["budgets"][b][f"{est}_recompute"]["sd"] / L_["se"] if L_["se"] > 0 else None}
        boot_tab = pd.DataFrame(brows)
        boot_tab.to_csv(ctx.artifacts / "policy_value_bootstrap.csv", index=False)

        # 识别诊断
        pa, pb = topk_policy(s_a, B), topk_policy(s_b, B)
        test = load_split(ctx, "criteo", "test")
        if not np.array_equal(test["row_id"].to_numpy(), pt["row_id"].to_numpy()):
            raise RuntimeError("Test 特征与预测文件的行标识不一致")
        X = test[F].to_numpy(np.float64)
        clip0 = tuple(cfg["causal"]["propensity_clip"])
        bal = weighted_smd(X, t, ipw_arm_weights(t, e), F)
        sc, lr, lr_info = fit_logistic_propensity(ctx, F)
        props = {"constant": np.full(n, lr_info["train_mean"]), "logistic": lr.predict_proba(sc.transform(X))[:, 1], "lightgbm": e_raw}
        sens = []
        for model, er in props.items():
            for clip in CLIPS:
                if model == "constant" and clip != clip0:
                    continue                                    # 常数倾向与裁剪无关，只算一次
                ec = np.clip(er, *clip)
                smd = weighted_smd(X, t, ipw_arm_weights(t, ec), F)["smd_weighted"].abs().max()
                base_row = {"propensity_model": model, "clip_low": clip[0], "clip_high": clip[1],
                            "clipped_share": float(np.mean((er < clip[0]) | (er > clip[1]))),
                            "max_abs_smd_weighted": float(smd),
                            "ate_hajek": policy_value_hajek(y, t, np.ones(n), ec)["value"] - policy_value_hajek(y, t, np.zeros(n), ec)["value"],
                            "ate_aipw": aipw_ate(y, t, ec, m0, m1)}
                for b in budgets:
                    qa, qb = topk_policy(s_a, b), topk_policy(s_b, b)
                    h, d = hajek_pair(y, t, ec, qa, qb, alpha), dr_pair(y, t, ec, m0, m1, qa, qb, alpha)
                    eb = ess_by_policy(t, ec, qb)
                    sens.append(base_row | {"budget_frac": b, "hajek_delta": h["delta"], "hajek_se": h["se"],
                                            "dr_delta": d["delta"], "dr_se": d["se"],
                                            "ess_treated_part_b": eb["ess_treated_part"], "ess_untreated_part_b": eb["ess_untreated_part"],
                                            "max_weight": float(ipw_arm_weights(t, ec).max())})
        sens_tab = pd.DataFrame(sens)
        sens_tab.to_csv(ctx.artifacts / "propensity_sensitivity.csv", index=False)
        prim = sens_tab[np.isclose(sens_tab["budget_frac"], B)]
        signs = {"hajek": int(np.sign(prim["hajek_delta"]).nunique()), "dr": int(np.sign(prim["dr_delta"]).nunique())}

        d_exp = test["exposure"].to_numpy(float)                 # 处理后变量：只在依从性分析中出现，不入任何模型
        late = {"weighted_e_hat": wald_with_weights(y, d_exp, t, e, alpha),
                "constant_p": wald_with_weights(y, d_exp, t, np.full(n, t.mean()), alpha),
                "assumptions": ["相关性：一阶段显著不为 0", "分配独立性：RCT 内随机，但 Criteo 由多个子实验拼接，需以 e(X) 校正",
                                "排除限制：未曝光的处理组用户不受广告影响（无法用数据检验）",
                                "单调性：对照组曝光率为 0（单边不依从），天然成立", "无干扰：用户之间不相互影响（无法检验）"],
                "scope": "依从者效应只描述会被曝光的用户，且公开样本经过非均匀抽样，不能外推到全部用户或原始业务量级"}

        z = norm.ppf(1 - alpha / 2)
        prim_rows = {r["estimator"]: r for r in rows if r["role"] == "primary"}
        result = {"champion": champ, "baseline": base, "budget_frac": B, "primary_estimator": D["primary_estimator"],
                  "primary": prim_rows, "budgets": budgets,
                  "identities": {"self_comparison_delta": same["delta"], "self_comparison_se": same["se"],
                                 "dr_all_minus_none": ate_dr, "aipw_ate": aipw_ate(y, t, e, m0, m1)},
                  "dr_vs_hajek_primary": {"diff": prim_rows["dr"]["delta"] - prim_rows["hajek"]["delta"],
                                          "same_sign": bool(np.sign(prim_rows["dr"]["delta"]) == np.sign(prim_rows["hajek"]["delta"])),
                                          "both_ci_cover_zero": bool(all(r["ci_low"] <= 0 <= r["ci_high"] for k, r in prim_rows.items() if k != "dm"))},
                  "reconciliation": rec_tab.to_dict(orient="records"),
                  "diagnostics": {"overlap": overlap_summary(e_raw, t, clip0),
                                  "balance": {"max_abs_smd_raw": float(bal["smd_raw"].abs().max()),
                                              "max_abs_smd_weighted": float(bal["smd_weighted"].abs().max()),
                                              "n_features_worse_after_weighting": int((bal["smd_weighted"].abs() > bal["smd_raw"].abs()).sum()),
                                              "table": bal.to_dict(orient="records")},
                                  "disagreement_primary": disagreement_summary(t, e, pa, pb),
                                  "ess_primary": {"a": ess_by_policy(t, e, pa), "b": ess_by_policy(t, e, pb)},
                                  "logistic_propensity": lr_info},
                  "propensity_sensitivity": {"n_rows": len(sens_tab), "sign_classes_at_primary": signs,
                                             "primary_budget_range": {k: [float(prim[f"{k}_delta"].min()), float(prim[f"{k}_delta"].max())] for k in ("hajek", "dr")},
                                             "ate_range": {"hajek": [float(sens_tab["ate_hajek"].min()), float(sens_tab["ate_hajek"].max())],
                                                           "aipw": [float(sens_tab["ate_aipw"].min()), float(sens_tab["ate_aipw"].max())]}},
                  "late_check": late, "z": z,
                  "bootstrap": {"n_boot": BT["n_boot"], "seconds": BT["seconds"], "seconds_per_rep": BT["seconds_per_rep"],
                                "methods": {"linearized": "影响函数线性化 SE，策略视为固定（主结果口径，02b 冻结）",
                                            "bootstrap_recompute": "每次重抽样后两个模型分别重算 Top-B% 切点与并列份额（每批用户内选前 B%）",
                                            "bootstrap_fixed": "选中概率固定为全样本结果（按固定分数阈值投放），记录触达率漂移"},
                                "budgets": BT["budgets"], "agreement": agree,
                                "all_same_conclusion": all(v["same_conclusion"] for v in agree.values()),
                                "max_ci_mc_halfwidth": float(boot_tab["ci_mc_halfwidth"].max())},
                  "notes": ["SE 为独立行近似，未计入 nuisance 估计误差与策略选择的不确定性",
                            "主估计器在 02b 冻结为 Hájek；DR / DM 只作并行评估，不因 Test 上更显著而改为主口径"]}
        ctx.save(result, "policy_evaluation.json")
        info.update({"budget_frac": B, "dr_delta": prim_rows["dr"]["delta"], "hajek_delta": prim_rows["hajek"]["delta"]})
    print(pv_tab[["budget_frac", "estimator", "delta", "ci_low", "ci_high", "status"]].to_string(index=False))
    print(rec_tab[["budget_frac", "frontier_diff", "population_hajek_diff", "population_dr_diff"]].to_string(index=False))
    print("sign classes at primary:", signs, " LATE(weighted):", late["weighted_e_hat"].get("late"))


if __name__ == "__main__":
    main()
