"""阶段 3：手写 Qini / AUUC / Uplift@K、10 分位单调性检验与配对 Bootstrap 显著性对比。

- 冠军模型由 02b 在 Model Valid 上选定并冻结；本阶段先校验冻结策略与输入指纹，之后才读取 Test 标签；
- 所有模型共用同一组 Bootstrap 重抽样（配对），给出 95% CI、冠军 vs 其余模型的差值 CI、双侧 p 值与 Holm 校正；
- 口径：排序类指标（Qini / AUUC）沿用标准的未加权定义作为主口径，并给出 e(X) 加权 Qini 作稳健性检验；
  效应量类指标（Uplift@K、10 分位表、Bootstrap 的 Uplift@20%）一律用交叉拟合 e(X) 加权的自归一化组间差——
  Criteo 由处理比例不同的子实验拼接，未加权组间差会把效应量抬高约两成；
- 消融：稀疏 conversion 目标上重复同一套评估，量化置信区间变宽与显著性丢失。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.metrics.uplift_metrics import (QINI, bootstrap_samples, compute_auuc, compute_decile_table,
                                        compute_qini_coefficient, compute_qini_curve, compute_uplift_at_k,
                                        holm_adjust, holm_multipliers, mc_error, paired_summary, percentile_ci,
                                        spearman_corr, uplift_at)
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.utils.config import context_from_cli
from src.utils.plotting import INK, MUTED, RANDOM_GRAY, color, label, plt, save
from src.utils.reproducibility import Timer, track_stage

ALL_MODELS = ["response", "s_learner", "t_learner", "x_learner", "dr_learner", "ipw_to", "causal_forest", "dragonnet"]


def evaluate_models(y, t, scores: dict, cfg: dict, e: np.ndarray) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    mc = cfg["metrics"]
    res, dec_rows, uk_rows = {}, [], []
    for m, s in scores.items():
        dec = compute_decile_table(y, t, s, mc["n_bins"], mc["alpha"], e=e)
        uk = compute_uplift_at_k(y, t, s, mc["k_list"], mc["alpha"], e=e)
        _, counts = np.unique(s, return_counts=True)
        res[m] = {"largest_tie_share": float(counts.max() / len(s)),
                  "qini": compute_qini_coefficient(y, t, s, normalize=True),
                  "qini_per_capita": compute_qini_coefficient(y, t, s, normalize=False),
                  "auuc": compute_auuc(y, t, s), "auuc_normalized": compute_auuc(y, t, s, normalize=True),
                  "uplift_at_k": uk.to_dict(orient="records"),
                  "decile_spearman": dec.spearman, "n_negative_deciles": dec.n_negative,
                  "n_sig_negative_deciles": dec.n_sig_negative, "tail_decile_uplift": dec.tail_uplift}
        dec_rows.append(dec.table.assign(model=m))
        uk_rows.append(uk.assign(model=m))
    ate = float(y[t == 1].mean() - y[t == 0].mean())
    for m in res:
        res[m]["auuc_random"] = ate / 2
    return res, pd.concat(dec_rows, ignore_index=True), pd.concat(uk_rows, ignore_index=True)


def bootstrap_block(y, t, scores: dict, champion: str, n_boot: int, seed: int, alpha: float,
                    planned: list[tuple[str, str]], e: np.ndarray) -> dict:
    metrics = {"qini": QINI, "uplift@20": uplift_at(0.2, e=e)}
    with Timer() as tm:
        smp = bootstrap_samples(y, t, scores, metrics, n_boot=n_boot, seed=seed)
    obs = {m: {"qini": QINI(y, t, s), "uplift@20": metrics["uplift@20"](y, t, s)} for m, s in scores.items()}
    ci = {m: {k: {"observed": obs[m][k], "ci_low": percentile_ci(smp[m][k], alpha)[0],
                  "ci_high": percentile_ci(smp[m][k], alpha)[1], "boot_mean": float(np.nanmean(smp[m][k])),
                  "boot_std": float(np.nanstd(smp[m][k])),
                  "ci_mc_halfwidth": mc_error(smp[m][k], None, alpha)["ci_endpoint_mc_halfwidth"]} for k in metrics} for m in scores}
    vs_champion = {k: {} for k in metrics}
    for k in metrics:
        for m in scores:
            if m != champion:
                vs_champion[k][m] = paired_summary(smp[champion][k], smp[m][k], obs[champion][k], obs[m][k], alpha)
        pv = {m: v["p_value"] for m, v in vs_champion[k].items()}
        holm, mult = holm_adjust(pv), holm_multipliers(pv)
        for m in vs_champion[k]:
            v = vs_champion[k][m]
            v["p_holm"] = holm[m]
            v["significant_holm"] = holm[m] < alpha
            # 蒙特卡洛稳定性：校正后 p 值离 α 的距离是否超过其蒙特卡洛标准误的 2 倍（p_holm = 1 视为稳定）
            v["p_holm_mc_se"] = min(1.0, mult[m] * v["p_mc_se"])
            v["decision_mc_stable"] = bool(holm[m] >= 1.0 or abs(holm[m] - alpha) > 2 * v["p_holm_mc_se"])
    planned_out = {}
    for a, b in planned:
        if a in scores and b in scores and a != b:
            planned_out[f"{a}_vs_{b}"] = {k: paired_summary(smp[a][k], smp[b][k], obs[a][k], obs[b][k], alpha)
                                          for k in metrics}
    flat = [v for k in vs_champion for v in vs_champion[k].values()]
    mc = {"n_boot": n_boot, "seconds_per_rep": round(tm.seconds / max(n_boot, 1), 3),
          "max_p_mc_se": max(v["p_mc_se"] for v in flat) if flat else None,
          "unstable_holm_decisions": [f"{k}:{m}" for k in vs_champion for m, v in vs_champion[k].items() if not v["decision_mc_stable"]],
          "max_ci_mc_halfwidth_over_ci_width": max(v["ci_mc_halfwidth"] / (v["ci_high"] - v["ci_low"]) for v in flat
                                                  if v["ci_high"] > v["ci_low"]) if flat else None,
          "rule": "p_holm 与 α 的距离 > 2 × 蒙特卡洛标准误（乘以 Holm 乘数）视为结论不受重抽样次数影响"}
    return {"n_boot": n_boot, "seconds": round(tm.seconds, 1), "ci": ci, "champion_vs_others": vs_champion,
            "planned_comparisons": planned_out, "monte_carlo": mc, "_samples": smp}


def ipw_weights(t: np.ndarray, e: np.ndarray) -> np.ndarray:
    """把处理组、对照组各自重加权到总体协变量分布：w = T/e + (1-T)/(1-e)，再按组内均值归一以保留组规模。"""
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    for g in (0, 1):
        w[t == g] *= (t == g).sum() / w[t == g].sum()
    return w


# ---------------------------------------------------------------- 图
def plot_curves(y, t, scores: dict, path: Path, title: str) -> None:
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    rand_q = rand_u = None
    for m, s in scores.items():
        cur = compute_qini_curve(y, t, s)
        n = cur["n"].iloc[-1]
        q = np.interp(grid, cur["frac"], cur["qini"] / n * 1000)
        u = np.interp(grid, cur["frac"], cur["uplift_curve"] / n * 1000)
        rand_q, rand_u = grid * q[-1], grid * u[-1]
        lw = 2.4 if m != "response" else 1.8
        axes[0].plot(grid, q, color=color(m), label=label(m), lw=lw)
        axes[1].plot(grid, u, color=color(m), label=label(m), lw=lw)
    for ax, r in ((axes[0], rand_q), (axes[1], rand_u)):
        ax.plot(grid, r, color=RANDOM_GRAY, ls="--", lw=1.4, label="Random")
        ax.set_xlabel("Share of population targeted (sorted by score)")
    axes[0].set(title=f"Qini curve G(k)=Y_T-Y_C·N_T/N_C - {title}", ylabel="Incremental outcomes per 1,000 users")
    axes[1].set(title="Uplift curve (ATE of top-k × n) - AUUC", ylabel="Incremental outcomes per 1,000 users")
    axes[1].legend(loc="lower right", fontsize=8.5, ncol=2)
    save(fig, path)


def plot_deciles(dec: pd.DataFrame, models: list[str], res: dict, path: Path, title: str) -> None:
    n = len(models)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.1 * rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, m in zip(axes, models):
        d = dec[dec["model"] == m]
        ax.bar(d["decile"], d["uplift"] * 100, color=color(m), width=0.72)
        ax.errorbar(d["decile"], d["uplift"] * 100, yerr=[(d["uplift"] - d["ci_low"]) * 100, (d["ci_high"] - d["uplift"]) * 100],
                    fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{label(m)}  (Spearman ρ={res[m]['decile_spearman']:.2f})", fontsize=9.5)
        ax.set_xticks(range(1, 11))
        ax.grid(axis="x", visible=False)
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax in axes[::cols]:
        ax.set_ylabel("Observed uplift (pp)")
    fig.suptitle(f"Observed uplift (e(X)-weighted) by predicted-score decile (1 = highest), 95% CI - {title}", x=0.01, ha="left", fontsize=11)
    save(fig, path)


def plot_forest(boot: dict, boot_conv: dict | None, models: list[str], champion: str, path: Path) -> None:
    panels = [("Test Qini (normalized), visit", boot["ci"], "qini", 1.0),
              ("Test Uplift@20% (pp, e(X)-wtd), visit", boot["ci"], "uplift@20", 100.0)]
    if boot_conv is not None:
        panels.append(("Test Qini (normalized), conversion", boot_conv["ci"], "qini", 1.0))
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4.0 * (len(panels) + 1), 4.2), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, (title, ci, k, mult) in zip(axes, panels):
        for yi, m in zip(y, models):
            if m not in ci:
                continue
            c = ci[m][k]
            ax.hlines(yi, c["ci_low"] * mult, c["ci_high"] * mult, color=color(m), lw=2.2)
            ax.scatter(c["observed"] * mult, yi, color=color(m), s=46, zorder=3, edgecolor="white", linewidth=1)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", visible=False)
    ax = axes[-1]
    vs = boot["champion_vs_others"]["qini"]
    for yi, m in zip(y, models):
        if m in vs:
            d = vs[m]
            ax.hlines(yi, d["ci_low"], d["ci_high"], color=color(m), lw=2.2)
            ax.scatter(d["diff_observed"], yi, color=color(m), s=46, zorder=3, edgecolor="white", linewidth=1)
            ax.text(d["diff_observed"], yi + 0.22, f"p_holm={d['p_holm']:.3f}", fontsize=7.5, color=MUTED, ha="center")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(f"ΔQini: {label(champion)} minus model (paired)", fontsize=9.5)
    ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [label(m) + (" ★" if m == champion else "") for m in models])
    fig.suptitle("Paired bootstrap 95% CIs on the test set (★ = champion frozen on model-valid Qini)", x=0.01, ha="left", fontsize=11)
    save(fig, path)


# ---------------------------------------------------------------- 主流程
def run_target(ctx, target: str, champion: str, planned_extra: list[tuple[str, str]]
               ) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, list[str]]:
    cfg = ctx.cfg
    pv = load_scored(ctx, target, "model_valid")
    pt = load_scored(ctx, target, "test")
    models = [m for m in ALL_MODELS if m in pt.columns]
    yv, tv = pv[target].to_numpy().astype(float), pv["treatment"].to_numpy()
    y, t = pt[target].to_numpy().astype(float), pt["treatment"].to_numpy()
    valid_qini = {m: compute_qini_coefficient(yv, tv, pv[m].to_numpy()) for m in models}   # 只作展示，冠军已冻结
    scores = {m: pt[m].to_numpy() for m in models}
    e = pt["e_hat"].to_numpy()                      # 02 中交叉拟合并裁剪的 e(X)
    res, dec, uk = evaluate_models(y, t, scores, cfg, e)
    planned = [("x_learner", "t_learner"), ("dr_learner", "ipw_to"), ("t_learner", "s_learner"),
               (champion, "response"), ("dragonnet", "x_learner")] + planned_extra
    boot = bootstrap_block(y, t, scores, champion, int(ctx.mcfg["n_boot"]), ctx.seed, cfg["metrics"]["alpha"], planned, e)
    w = ipw_weights(t, e)
    robust = {m: compute_qini_coefficient(y, t, scores[m], weights=w) for m in models}
    rank_plain = [res[m]["qini"] for m in models]
    rank_w = [robust[m] for m in models]
    out = {"models": models, "champion": champion, "champion_rule": "02b 冻结：Model Valid 上 Qini 最高的候选",
           "valid_qini": valid_qini, "test": res,
           "bootstrap": {k: v for k, v in boot.items() if k != "_samples"},
           "robustness_ipw_weighted_qini": {"qini": robust, "spearman_vs_unweighted": spearman_corr(rank_plain, rank_w),
                                            "champion_unchanged_among_uplift": max((m for m in models if m != "response"), key=lambda m: robust[m]) == max((m for m in models if m != "response"), key=lambda m: res[m]["qini"])},
           "n_test": len(y), "n_valid": len(yv), "test_ate": float(y[t == 1].mean() - y[t == 0].mean()),
           "test_ate_weighted": float(compute_uplift_at_k(y, t, np.zeros(len(y)), k_list=[1.0], e=e)["uplift"].iloc[0])}
    return out, boot, dec, uk, models


def main() -> None:
    ctx = context_from_cli("03_evaluation_and_bootstrap")
    cfg = ctx.cfg
    tgt, sec = cfg["target"], cfg["secondary_target"]
    with track_stage("03_evaluation_and_bootstrap", ctx.run_meta) as info:
        D = require_frozen(ctx)["decisions"]
        out_p, boot_p, dec_p, uk_p, models = run_target(ctx, tgt, D["model"], [])
        print(f"[{tgt}] champion={out_p['champion']}  bootstrap {boot_p['seconds']}s", flush=True)
        out_s, boot_s, dec_s, uk_s, models_s = run_target(ctx, sec, D["secondary"]["model"], [(out_p["champion"], "t_learner")])
        print(f"[{sec}] champion={out_s['champion']}", flush=True)
        summary = {"primary_target": tgt, "secondary_target": sec, tgt: out_p, sec: out_s,
                   "metric_definitions": {
                       "qini": "(∫G-随机)/(∫G*-随机)，G=Y_T-Y_C·N_T/N_C，完美=1，随机≈0（全文唯一口径）",
                       "qini_per_capita": "∫(G-随机)/N dφ",
                       "auuc": "∫U/N dφ，U=(Ȳ_T-Ȳ_C)·n，随机基线 = ATE/2",
                       "uplift@k": "得分前 k 人（按人数截取）中 e(X) 加权自归一化的 Ȳ_T - Ȳ_C（线性化 95% CI）",
                       "decile_spearman": "corr(分位靠前程度, 分位内 e(X) 加权实测 uplift)，+1 = 完美单调",
                       "weighting": "排序指标 Qini/AUUC 为未加权主口径（3.3 节给出 e(X) 加权版）；效应量指标 Uplift@K / 分位表 / Uplift@20% Bootstrap 为 e(X) 加权"}}
        # 处理效应 CI 宽度对比（conversion 的方差挑战）
        summary["variance_challenge"] = {
            m: {"visit_qini_ci_width": boot_p["ci"][m]["qini"]["ci_high"] - boot_p["ci"][m]["qini"]["ci_low"],
                "conversion_qini_ci_width": boot_s["ci"][m]["qini"]["ci_high"] - boot_s["ci"][m]["qini"]["ci_low"]}
            for m in models_s if m in boot_p["ci"]}
        ctx.save(summary, "evaluation_summary.json")
        rows = []
        for tg, o, b in ((tgt, out_p, boot_p), (sec, out_s, boot_s)):
            for m in o["models"]:
                r = o["test"][m]
                rows.append({"target": tg, "model": m, "champion": m == o["champion"], "valid_qini": o["valid_qini"][m],
                             "test_qini": r["qini"], "qini_ci_low": b["ci"][m]["qini"]["ci_low"],
                             "qini_ci_high": b["ci"][m]["qini"]["ci_high"], "qini_per_capita": r["qini_per_capita"],
                             "auuc": r["auuc"], "auuc_random": r["auuc_random"],
                             "uplift_at_20": b["ci"][m]["uplift@20"]["observed"],
                             "uplift_at_20_ci_low": b["ci"][m]["uplift@20"]["ci_low"],
                             "uplift_at_20_ci_high": b["ci"][m]["uplift@20"]["ci_high"],
                             "decile_spearman": r["decile_spearman"], "n_negative_deciles": r["n_negative_deciles"],
                             "p_vs_champion_holm": b["champion_vs_others"]["qini"].get(m, {}).get("p_holm")})
        pd.DataFrame(rows).to_csv(ctx.artifacts / "model_comparison.csv", index=False)
        pd.concat([dec_p.assign(target=tgt), dec_s.assign(target=sec)]).to_csv(ctx.artifacts / "decile_tables.csv", index=False)
        pd.concat([uk_p.assign(target=tgt), uk_s.assign(target=sec)]).to_csv(ctx.artifacts / "uplift_at_k.csv", index=False)

        pt = load_scored(ctx, tgt, "test")
        y, t = pt[tgt].to_numpy().astype(float), pt["treatment"].to_numpy()
        plot_curves(y, t, {m: pt[m].to_numpy() for m in models}, ctx.artifacts / "qini_auuc_curves_test.png", tgt)
        plot_deciles(dec_p, models, out_p["test"], ctx.artifacts / "uplift_deciles_test.png", tgt)
        plot_forest(boot_p, boot_s, models, out_p["champion"], ctx.artifacts / "bootstrap_ci_forest.png")
        info.update({"champion": out_p["champion"], "n_boot": int(ctx.mcfg["n_boot"]), "bootstrap_seconds": boot_p["seconds"]})
    for m in models:
        c = boot_p["ci"][m]["qini"]
        print(f"  {m:14s} Qini={c['observed']:.4f} [{c['ci_low']:.4f}, {c['ci_high']:.4f}]")


if __name__ == "__main__":
    main()
