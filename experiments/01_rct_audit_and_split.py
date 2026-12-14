"""阶段 1：RCT 随机化审计（SRM / SMD / KS）、ITT vs LATE（Wald）拆解，以及按 treatment*2+outcome 联合分层切分。

exposure 是处理后变量：本脚本是全项目唯一允许读取它的地方（仅用于依从率与 LATE），切分落盘后它会随数据保存，
但 causal_guard 保证它永远不会进入任何模型的特征矩阵。

Criteo v2.1 由多个处理比例不同的增量实验拼接，处理比例随 X 变化：除朴素组间差（ITT 的标准定义）外，
另用 5 折交叉拟合的审计 e(X) 给出加权校正的 ITT / LATE（95% CI），两者并列。审计 e(X) 不参与任何建模。

切分（V2）：Train / Model Valid / Policy Valid / Test = 60 / 10 / 10 / 20。Train 与 Test 的成员与 V1 相同，
原 Valid 按固定种子一分为二；切分清单 splits.json 记录各段各臂人数、正例数、行标识集合哈希与顺序哈希。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.causal.rct_audit import (complier_baseline, covariate_balance, crossfit_propensity, diff_in_means,
                                  naive_as_treated, srm_test, wald_late, weighted_itt_late)
from src.data.causal_guard import assert_disjoint_splits, guard_matrix
from src.data.loader import load_criteo, load_hillstrom, save_split, split_path
from src.data.splitter import joint_strata_key, split_four_way, split_manifest, split_summary
from src.utils.config import context_from_cli
from src.utils.plotting import INK, MUTED, RANDOM_GRAY, plt, save
from src.utils.reproducibility import track_stage

SMD_THRESHOLD = 0.05


def audit_criteo(ctx, df: pd.DataFrame) -> dict:
    cfg = ctx.cfg
    F, T = cfg["columns"]["features"], cfg["columns"]["treatment"]
    t = df[T].to_numpy()
    d = df["exposure"].to_numpy()
    out: dict = {}
    n_t, n_c = int(t.sum()), int((1 - t).sum())
    p_design = cfg["data"]["criteo"]["design_treatment_ratio"]
    out["population"] = {"n": len(df), "n_treated": n_t, "n_control": n_c, "p_treat": n_t / len(df),
                         **{f"{y}_rate": float(df[y].mean()) for y in cfg["columns"]["outcomes"]},
                         **{f"{y}_rate_treated": float(df.loc[t == 1, y].mean()) for y in cfg["columns"]["outcomes"]},
                         **{f"{y}_rate_control": float(df.loc[t == 0, y].mean()) for y in cfg["columns"]["outcomes"]}}
    out["srm"] = srm_test([n_c, n_t], [1 - p_design, p_design]) | {"design_p_treat": p_design}
    bal = covariate_balance(df, F, T, SMD_THRESHOLD)
    out["balance"] = {"threshold": SMD_THRESHOLD, "max_abs_smd": float(bal["smd"].abs().max()),
                      "worst_feature": bal.loc[bal["smd"].abs().idxmax(), "feature"],
                      "max_ks": float(bal["ks_stat"].max()), "all_balanced": bool(bal["balanced"].all()),
                      "unbalanced_features": bal.loc[~bal["balanced"], "feature"].tolist(),
                      "n_significant_smd_at_0.001": int((bal["smd_z"].abs() > 3.29).sum()),
                      "note": "|SMD|<0.05 为实质平衡门槛；超大样本下微小差异也会统计显著，后续以交叉拟合 e(X) 做倾向得分校正",
                      "table": bal.to_dict(orient="records")}
    out["exposure_check"] = {"exposure_rate_treated": float(d[t == 1].mean()),
                             "exposure_rate_control": float(d[t == 0].mean()),
                             "one_sided_noncompliance": bool(d[t == 0].sum() == 0)}
    # 倾向得分校正：Criteo 由处理比例不同的子实验拼接，处理比例随 X 变化，朴素组间差会混入子实验之间的基线差异
    X = guard_matrix(df, F, cfg["target"], cfg["columns"], allowed=F)
    e, e_info = crossfit_propensity(X, t, cfg["audit_propensity"], ctx.seed, cfg["runtime"]["n_jobs"],
                                    tuple(cfg["causal"]["propensity_clip"]))
    out["audit_propensity"] = e_info
    effects = {}
    for y_col in cfg["columns"]["outcomes"]:
        y = df[y_col].to_numpy()
        effects[y_col] = {"itt": diff_in_means(y, t), "late": wald_late(y, t, d),
                          "weighted": weighted_itt_late(y, t, d, e),
                          "naive_exposed_vs_unexposed": naive_as_treated(y, d), "compliers": complier_baseline(y, t, d)}
    out["effects"] = effects
    return out


def audit_hillstrom(ctx, hdf: pd.DataFrame, feats: list[str]) -> dict:
    cfg = ctx.cfg["data"]["hillstrom"]
    arms = {v: k for k, v in cfg["arms"].items()}
    counts = [int((hdf["arm"] == a).sum()) for a in sorted(arms)]
    out = {"n": len(hdf), "arm_counts": {arms[a]: c for a, c in zip(sorted(arms), counts)},
           "srm": srm_test(counts, cfg["design_arm_ratio"])}
    out["control_rates"] = {y: float(hdf.loc[hdf["arm"] == 0, y].mean()) for y in ("visit", "conversion", "spend")}
    out["arms"] = {}
    for a in (1, 2):
        sub = hdf[hdf["arm"].isin([0, a])]
        tt = (sub["arm"] == a).astype(int).to_numpy()
        bal = covariate_balance(sub.assign(_t=tt), feats, "_t", SMD_THRESHOLD)
        out["arms"][arms[a]] = {
            "max_abs_smd": float(bal["smd"].abs().max()), "all_balanced": bool(bal["balanced"].all()),
            "itt": {y: diff_in_means(sub[y].to_numpy(), tt) for y in ("visit", "conversion", "spend")}}
    return out


def plot_balance(bal: pd.DataFrame, path: Path) -> None:
    b = bal.assign(abs_smd=bal["smd"].abs()).sort_values("abs_smd")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    y = np.arange(len(b))
    axes[0].hlines(y, 0, b["abs_smd"], color=GRID_LINE, lw=1)
    axes[0].scatter(b["abs_smd"], y, color="#257de0", s=40, zorder=3, edgecolor="white", linewidth=1)
    axes[0].axvline(SMD_THRESHOLD, color="#ec4647", lw=1.2, ls="--")
    axes[0].text(SMD_THRESHOLD, len(b) - 0.4, " |SMD| = 0.05 gate", color=MUTED, fontsize=8, va="bottom")
    axes[0].set(title="Covariate balance: |SMD| (treated vs control)", xlabel="|SMD|", yticks=y, yticklabels=b["feature"])
    axes[0].set_xlim(0, max(SMD_THRESHOLD * 1.3, b["abs_smd"].max() * 1.2))
    axes[1].hlines(y, 0, b["ks_stat"], color=GRID_LINE, lw=1)
    axes[1].scatter(b["ks_stat"], y, color="#257de0", s=40, zorder=3, edgecolor="white", linewidth=1)
    axes[1].set(title="Two-sample KS statistic", xlabel="KS D")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    save(fig, path)


GRID_LINE = "#d0d0d0"


def plot_itt_late(effects: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, y_col in zip(axes, ("visit", "conversion")):
        e = effects[y_col]
        wt = e["weighted"]
        items = [("ITT\n(unweighted)", e["itt"]["estimate"], e["itt"]["ci_low"], e["itt"]["ci_high"], "#84b9f3"),
                 ("ITT\n(e(X)-weighted)", wt["itt"]["estimate"], wt["itt"]["ci_low"], wt["itt"]["ci_high"], "#257de0"),
                 ("LATE / CACE\n(unweighted)", e["late"]["late"], e["late"]["ci_low"], e["late"]["ci_high"], "#99e3d3"),
                 ("LATE / CACE\n(e(X)-weighted)", wt["late"]["estimate"], wt["late"]["ci_low"], wt["late"]["ci_high"], "#00b894"),
                 ("Naive exposed\nvs unexposed", e["naive_exposed_vs_unexposed"]["naive_diff"], np.nan, np.nan, RANDOM_GRAY)]
        for i, (name, v, lo, hi, c) in enumerate(items):
            ax.bar(i, v * 100, width=0.55, color=c)
            if np.isfinite(lo):
                ax.errorbar(i, v * 100, yerr=[[(v - lo) * 100], [(hi - v) * 100]], color=INK, capsize=4, lw=1.2)
            top = max(v, hi) if np.isfinite(hi) else v
            ax.text(i, top * 100, f"{v * 100:.2f} pp", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(items)), [it[0] for it in items], fontsize=8.5)
        ax.set(title=f"Effect on {y_col} (percentage points, 95% CI)", ylabel="pp")
        ax.grid(axis="x", visible=False)
    save(fig, path)


def main() -> None:
    ctx = context_from_cli("01_rct_audit_and_split")
    cfg = ctx.cfg
    target = cfg["target"]
    with track_stage("01_rct_audit_and_split", ctx.run_meta) as info:
        df, load_meta = load_criteo(ctx)
        audit = {"load": load_meta, "criteo": audit_criteo(ctx, df)}
        t = df["treatment"].to_numpy()
        parts = split_four_way(joint_strata_key(t, df[target].to_numpy()), cfg["split"], cfg["valid_split"], ctx.seed)
        assert_disjoint_splits(parts, n_total=len(df))
        summ = split_summary(df, parts, "treatment", cfg["columns"]["outcomes"])
        p_all = float(t.mean())
        audit["criteo"]["split"] = {
            "stratify_key": f"treatment*2 + {target}", "ratios": cfg["split"], "valid_split": cfg["valid_split"], "summary": summ,
            "max_abs_diff_p_treat": max(abs(v["p_treat"] - p_all) for v in summ.values()),
            "max_abs_diff_target_rate": max(abs(v[f"{target}_rate"] - df[target].mean()) for v in summ.values()),
            "srm_per_split": {s: srm_test([v["n"] * (1 - v["p_treat"]), v["n"] * v["p_treat"]], [1 - p_all, p_all])["p_value"]
                              for s, v in summ.items()},
            "disjoint": True}
        for s, idx in parts.items():
            save_split(ctx, df.iloc[idx].reset_index(drop=True), "criteo", s)

        hdf, hfeat, hmeta = load_hillstrom(ctx)
        audit["hillstrom"] = {"load": hmeta, "features": hfeat, **audit_hillstrom(ctx, hdf, hfeat)}
        hparts = split_four_way(joint_strata_key(hdf["arm"].to_numpy(), hdf["visit"].to_numpy()), cfg["split"],
                                cfg["valid_split"], ctx.seed)
        assert_disjoint_splits(hparts, n_total=len(hdf))
        audit["hillstrom"]["split"] = split_summary(hdf.assign(_any=(hdf["arm"] > 0).astype(int)), hparts, "_any",
                                                    ["visit", "conversion", "spend"])
        for s, idx in hparts.items():
            save_split(ctx, hdf.iloc[idx].reset_index(drop=True), "hillstrom", s)
        for ds in ("criteo", "hillstrom"):                 # V1 的三段切分文件不再使用，删除以免被误读
            split_path(ctx, ds, "valid").unlink(missing_ok=True)

        # 切分清单：数据版本、各段各臂人数与正例数、成员 / 顺序哈希，供策略冻结与评估阶段校验
        manifest = {"criteo": {"data_version": load_meta.get("data_version"), "arm_col": "treatment",
                               **split_manifest(df, parts, "treatment", cfg["columns"]["outcomes"])},
                    "hillstrom": {"data_version": f"hillstrom:{(hmeta.get('raw_sha256') or hmeta['source'])[:12]}", "arm_col": "arm",
                                  **split_manifest(hdf, hparts, "arm", ["visit", "conversion", "spend"])},
                    "ratios": cfg["split"], "valid_split": cfg["valid_split"], "seed": ctx.seed}
        sparse = {s: min(a["conversion_positive"] for a in v["arms"].values()) for s, v in manifest["criteo"]["splits"].items()}
        manifest["criteo"]["min_conversion_events_per_arm"] = sparse
        ctx.save(manifest, "splits.json")

        ctx.save(audit, "rct_audit.json")
        plot_balance(pd.DataFrame(audit["criteo"]["balance"]["table"]), ctx.artifacts / "rct_balance_smd_ks.png")
        plot_itt_late(audit["criteo"]["effects"], ctx.artifacts / "rct_itt_vs_late.png")
        info.update({"n_loaded": len(df), "sampling_ratio": load_meta["sampling_ratio"],
                     "n_split": {s: len(v) for s, v in parts.items()}})
    print("conversion 事件数（各段最少的一臂）：", sparse, flush=True)
    c = audit["criteo"]
    print(f"P(T=1)={c['population']['p_treat']:.4f} SRM p={c['srm']['p_value']:.3g} max|SMD|={c['balance']['max_abs_smd']:.4f} "
          f"audit e(X) OOF AUC={c['audit_propensity']['oof_auc']:.4f}")
    for y in cfg["columns"]["outcomes"]:
        e = c["effects"][y]
        print(f"{y}: ITT={e['itt']['estimate']:.5f} (weighted {e['weighted']['itt']['estimate']:.5f}) "
              f"compliance={e['late']['compliance_rate']:.4f} LATE={e['late']['late']:.4f} (weighted {e['weighted']['late']['estimate']:.4f})")


if __name__ == "__main__":
    main()
