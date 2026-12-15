"""阶段 8（稳定性附录，默认 --dev 的 100 万行样本）：拆开两类随机性。

1. 训练稳定性：数据成员、验证规则与预算不变，只换模型种子（LightGBM 随机性与交叉拟合折号）；
2. 切分稳定性：超参与选择规则不变，换切分种子重新划分 Train / Model Valid / Policy Valid / Test。
每次运行都按同一规则在 Model Valid 上选冠军，在各自的 Test 上报告 Qini、冻结预算下冠军 − 响应模型的
Hájek 与 DR 差值、Top-B% 人群与基准种子的重合度和训练耗时；切分稳定性另记 select_on_validation 模式会选的预算。
为控制耗时只训练 Response / T / X / DR（LightGBM，CPU）；因果森林与 DragonNet 不在此附录内。
不同切分重复使用同一批原始样本，结果彼此相关：种子间的离散程度是稳健性描述，不是独立重复实验。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.causal.policy_value import dr_pair, hajek_pair
from src.data.causal_guard import guard_matrix
from src.data.loader import load_criteo
from src.data.splitter import joint_strata_key, split_four_way
from src.utils.fingerprint import set_sha256
from src.experiment.ab_design import topk_policy
from src.metrics.uplift_metrics import compute_qini_coefficient
from src.models.lgbm_base import spec_from_config
from src.models.meta_learners import CrossFitNuisance, DRLearner, TLearner, XLearner
from src.models.response_baseline import ResponseModel
from src.policy.selector import budget_table, select_budget
from src.utils.config import context_from_cli
from src.utils.plotting import MUTED, label, plt, save
from src.utils.reproducibility import Timer, load_json, track_stage

MODELS = {"response": None, "t_learner": TLearner, "x_learner": XLearner, "dr_learner": DRLearner}


def train_eval(ctx, df: pd.DataFrame, parts: dict, seed: int, tuned: dict, B: float) -> dict:
    cfg = ctx.cfg
    tgt, F, C = cfg["target"], cfg["columns"]["features"], cfg["columns"]
    spec = spec_from_config(cfg, tuned)
    spec = type(spec)(params=spec.params, n_estimators=spec.n_estimators, early_stopping_rounds=spec.early_stopping_rounds,
                      seed=seed, n_jobs=spec.n_jobs)
    d = {s: df.iloc[idx].reset_index(drop=True) for s, idx in parts.items()}
    X = {s: guard_matrix(v, F, tgt, C, allowed=F) for s, v in d.items()}
    t = {s: v["treatment"].to_numpy(float) for s, v in d.items()}
    y = {s: v[tgt].to_numpy(float) for s, v in d.items()}
    with Timer() as tm:
        nuis = CrossFitNuisance(spec, cfg["causal"]["n_folds"], cfg["causal"]["propensity"], tuple(cfg["causal"]["propensity_clip"]))
        nuis.fit(X["train"], t["train"], y["train"], X["model_valid"], t["model_valid"], y["model_valid"])
        npred = {s: nuis.predict(X[s]) for s in ("model_valid", "policy_valid", "test")}
        scores = {s: {} for s in npred}
        for name, cls in MODELS.items():
            m = ResponseModel(spec, cfg["causal"]["response_train_on"]) if name == "response" else cls(spec)
            m.fit(X["train"], t["train"], y["train"], X["model_valid"], t["model_valid"], y["model_valid"], nuisance=nuis)
            for s in scores:
                scores[s][name] = m.predict(X[s], e=npred[s]["e"]) if name == "x_learner" else m.predict(X[s])
    cand = [m for m in cfg["policy"]["candidates"] if m in MODELS]
    q_mv = {m: compute_qini_coefficient(y["model_valid"], t["model_valid"], scores["model_valid"][m]) for m in MODELS}
    champ = max(cand, key=lambda m: q_mv[m])
    pv = pd.DataFrame({tgt: y["policy_valid"], "treatment": t["policy_valid"], "e_hat": npred["policy_valid"]["e"],
                       **scores["policy_valid"]})
    Bc = cfg["budget"]["criteo"]
    tab = budget_table(pv, tgt, champ, "response", sorted(set(map(float, cfg["ab"]["scan_budget_fracs"]))),
                       float(Bc["value_per_visit"]), float(Bc["cost_per_user"]))
    sel_budget = select_budget("select_on_validation", B, tab)["budget_fraction"]
    yt, tt, nt = y["test"], t["test"], npred["test"]
    pa, pb = topk_policy(scores["test"]["response"], B), topk_policy(scores["test"][champ], B)
    h, dr = hajek_pair(yt, tt, nt["e"], pa, pb), dr_pair(yt, tt, nt["e"], nt["mu0"], nt["mu1"], pa, pb)
    # 同一轮内固定模型与轮次冠军并列：都对 Response 比较，冻结的人数预算，复用本轮的预测与 nuisance，不额外训练
    q_resp = compute_qini_coefficient(yt, tt, scores["test"]["response"])
    split_hash = set_sha256(d["test"]["row_id"].to_numpy())[:12]
    cmp_rows = []
    for m, role in [(m, "fixed") for m in ("x_learner", "t_learner", "dr_learner")] + [(champ, "round_champion")]:
        pm = topk_policy(scores["test"][m], B)
        dm = dr_pair(yt, tt, nt["e"], nt["mu0"], nt["mu1"], pa, pm)
        cmp_rows.append({"model": m, "role": role, "split_hash": split_hash, "n_test": len(yt), "budget_frac": B,
                         "qini_diff": compute_qini_coefficient(yt, tt, scores["test"][m]) - q_resp,
                         "dr_diff": dm["delta"], "dr_se": dm["se"], "overlap": float((pm * pa).sum() / pa.sum())})
    return {"champion": champ, "seconds": tm.seconds, "budget_select_on_validation": sel_budget,
            **{f"model_valid_qini_{m}": v for m, v in q_mv.items()},
            **{f"test_qini_{m}": compute_qini_coefficient(yt, tt, scores["test"][m]) for m in MODELS},
            "hajek_diff": h["delta"], "hajek_se": h["se"], "dr_diff": dr["delta"], "dr_se": dr["se"],
            "_top": {m: topk_policy(scores["test"][m], B) for m in MODELS}, "_test_row_id": d["test"]["row_id"].to_numpy(),
            "_cmp": cmp_rows}


def fixed_model_summary(cmp_tab: pd.DataFrame) -> dict:
    """按实验类型汇总：固定模型逐个模型汇总；轮次冠军跨模型合并成一组（每轮冠军可能是不同模型）。"""
    out: dict = {}
    for (kind, role), g0 in cmp_tab.groupby(["experiment", "role"], sort=False):
        groups = g0.groupby("model", sort=False) if role == "fixed" else [("round_champion", g0)]
        for m, g in groups:
            cross = ((g["dr_diff"] - 1.96 * g["dr_se"]) <= 0) & ((g["dr_diff"] + 1.96 * g["dr_se"]) >= 0)
            r = {"runs": len(g), "dr_diff_mean": float(g["dr_diff"].mean()), "dr_diff_min": float(g["dr_diff"].min()),
                 "dr_diff_max": float(g["dr_diff"].max()), "dr_positive": int((g["dr_diff"] > 0).sum()),
                 "ci_crosses_zero": int(cross.sum()), "qini_diff_mean": float(g["qini_diff"].mean()),
                 "overlap_mean": float(g["overlap"].mean())}
            if role != "fixed":
                r["champion_counts"] = g["model"].value_counts().to_dict()
            out.setdefault(kind, {})[f"fixed:{m}" if role == "fixed" else "round_champion"] = r
    return out


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """两组选中概率的期望重合度 Σ a·b / Σ a（并列按比例分摊时即“随机打散”的期望）。"""
    return float((a * b).sum() / a.sum())


def plot_seeds(tab: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, kind, ttl in zip(axes, ("training_seed", "split_seed"), ("Training seed (same split)", "Split seed (re-split)")):
        d = tab[tab["experiment"] == kind].reset_index(drop=True)
        x = np.arange(len(d))
        for k, est in enumerate(("hajek", "dr")):
            ax.errorbar(x + (k - 0.5) * 0.2, d[f"{est}_diff"] * 100, yerr=1.96 * d[f"{est}_se"] * 100, fmt="o", capsize=3,
                        color=("#257de0", "#00b894")[k], label=("Hájek", "DR")[k])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, [f"{s}\n{label(c)}" for s, c in zip(d["seed"], d["champion"])], fontsize=7.5)
        ax.set(title=f"{ttl}: champion − Response at frozen budget", ylabel="Visit-rate difference (pp)")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", fontsize=8)
    save(fig, path)


def main() -> None:
    def extra(p):
        p.add_argument("--allow-full", action="store_true", help="允许在全量数据上运行（默认只在 --dev / --smoke 上运行）")
        p.add_argument("--summarize-only", action="store_true", help="不训练，只从 seed_model_comparison.csv 重算固定模型汇总")

    ctx = context_from_cli("08_robustness", add_args=extra)
    if ctx.args.get("summarize_only"):
        out = {k: v for k, v in load_json(ctx.artifacts / "robustness.json").items() if k != "_meta"}
        out["fixed_model_comparison"] = fixed_model_summary(pd.read_csv(ctx.artifacts / "seed_model_comparison.csv"))
        ctx.save(out, "robustness.json")
        print("fixed_model_comparison 已由 CSV 重算")
        return
    if ctx.mode == "full" and not ctx.args.get("allow_full"):
        raise SystemExit("稳定性附录默认用 --dev 的 100 万行样本；确需全量请加 --allow-full")
    cfg = ctx.cfg
    seeds = [int(s) for s in cfg["robustness"]["seeds"]]
    B = float(cfg["ab"]["policy_budget_frac"])
    with track_stage("08_robustness", ctx.run_meta) as info:
        tuned = load_json(ctx.artifacts / "model_training.json")[cfg["target"]]["tuning"]["best_params"]
        df, _ = load_criteo(ctx)
        key = joint_strata_key(df["treatment"].to_numpy(), df[cfg["target"]].to_numpy())
        base_parts = split_four_way(key, cfg["split"], cfg["valid_split"], ctx.seed)
        rows, tops, cmp_all = [], {}, []
        for kind in ("training_seed", "split_seed"):
            for s in seeds:
                parts = base_parts if kind == "training_seed" else split_four_way(key, cfg["split"], dict(cfg["valid_split"], seed=s + 1), s)
                r = train_eval(ctx, df, parts, s if kind == "training_seed" else ctx.seed, tuned, B)
                tops[(kind, s)] = (r.pop("_top"), r.pop("_test_row_id"))
                cmp_all += [{"experiment": kind, "seed": s, **c} for c in r.pop("_cmp")]
                rows.append({"experiment": kind, "seed": s, **r})
                print(f"  [{kind} {s}] champion={r['champion']} hajek={r['hajek_diff']:+.5f} dr={r['dr_diff']:+.5f} ({r['seconds']:.0f}s)", flush=True)
        ref = tops[("training_seed", seeds[0])][0]
        for row in rows:
            if row["experiment"] == "training_seed":
                top = tops[("training_seed", row["seed"])][0]
                row |= {f"top_overlap_vs_seed{seeds[0]}_{m}": overlap(ref[m], top[m]) for m in MODELS}
        tab = pd.DataFrame(rows)
        tab.to_csv(ctx.artifacts / "seed_summary.csv", index=False)
        cmp_tab = pd.DataFrame(cmp_all)[["model", "role", "experiment", "seed", "split_hash", "n_test", "qini_diff", "dr_diff",
                                         "dr_se", "overlap", "budget_frac"]]
        cmp_tab.to_csv(ctx.artifacts / "seed_model_comparison.csv", index=False)
        fixed_summary = fixed_model_summary(cmp_tab)
        summ = {}
        for kind, g in tab.groupby("experiment", sort=False):
            summ[kind] = {"champion_counts": g["champion"].value_counts().to_dict(),
                          "budget_select_on_validation_counts": {str(k): int(v) for k, v in g["budget_select_on_validation"].value_counts().items()},
                          "hajek_diff_range": [float(g["hajek_diff"].min()), float(g["hajek_diff"].max())],
                          "dr_diff_range": [float(g["dr_diff"].min()), float(g["dr_diff"].max())],
                          "hajek_positive_share": float((g["hajek_diff"] > 0).mean()), "dr_positive_share": float((g["dr_diff"] > 0).mean()),
                          "test_qini_mean": {m: float(g[f"test_qini_{m}"].mean()) for m in MODELS},
                          "test_qini_sd": {m: float(g[f"test_qini_{m}"].std(ddof=1)) for m in MODELS},
                          "seconds_mean": float(g["seconds"].mean())}
            if kind == "training_seed":
                summ[kind]["top_overlap_min"] = {m: float(g[f"top_overlap_vs_seed{seeds[0]}_{m}"].min()) for m in MODELS}
        out = {"seeds": seeds, "budget_frac": B, "models": list(MODELS), "device": "cpu (LightGBM)", "n_rows": len(df),
               "tuned_params_reused": tuned, "summary": summ, "rows": tab.to_dict(orient="records"),
               "fixed_model_comparison": fixed_summary,
               "note": "不同切分重复使用同一批原始样本，结果相关；离散程度是稳健性描述，不能当作独立线上实验。因果森林与 DragonNet 未纳入。"}
        ctx.save(out, "robustness.json")
        plot_seeds(tab, ctx.artifacts / "robustness_seeds.png")
        info.update({"runs": len(tab)})


if __name__ == "__main__":
    main()
