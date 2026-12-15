"""阶段 4：高 / 中 / 低 / 负增益四象限人群画像与可解释归因（冠军模型，Test 集）。

- 分群：预测增益 τ̂ < 0 为“负增益”；τ̂ ≥ 0 的人群按 02b 在 Policy Valid 上冻结的三分位切点分为 低 / 中 / 高；
  每群报告预测 τ̂ 均值与 RCT 实测组间 uplift（含 95% CI），检验画像是否“说到做到”；
  实测 uplift 一律用交叉拟合 e(X) 加权的自归一化组间差（Criteo 的处理比例随 X 变化，未加权组间差会被抬高）；
- 描述性四类型：高预测增益 / 高自然响应且低预测增益 / 低自然响应且低预测增益 / 预测负增益。自然响应倾向用
  交叉拟合的 μ0(X)（不触达时的访问概率）而不是响应模型得分（后者在处理组上拟合，预测的是触达后的响应）；
  两种潜在结果无法同时观测，因此不把用户直接认定为 Sure Things / Sleeping Dogs，经典名称只作类比；
- 补贴浪费：响应模型前 20% 人群落入低 / 负增益群的比例及其真实 uplift；
- Top-K 人群用 topk_policy 的选中概率（跨切点并列按比例分摊），份额与统计量都按概率加权；
- 归因：在 Policy Valid 上拟合深度 3 的代理决策树（解释冠军 τ̂），在 Test 上报告保真度 R² 与每片叶子的真实 uplift。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

from scipy.stats import norm

from src.data.causal_guard import guard_matrix
from src.experiment.ab_design import topk_policy, weighted_group_diff
from src.data.loader import load_split
from src.policy.evaluation import load_scored
from src.policy.registry import require_frozen
from src.metrics.uplift_metrics import spearman_corr
from src.utils.config import context_from_cli
from src.utils.plotting import DIV_CMAP, INK, MUTED, label, plt, save
from src.utils.reproducibility import track_stage

SEG_ORDER = ["high", "mid", "low", "negative"]
TYPE_ANALOGY = {"high_predicted_uplift": "Persuadables（类比）", "high_natural_low_uplift": "Sure Things（类比）",
                "low_natural_low_uplift": "Lost Causes（类比）", "negative_predicted_uplift": "Sleeping Dogs（类比）"}
SEG_LABEL = {"high": "High uplift", "mid": "Mid uplift", "low": "Low uplift", "negative": "Negative uplift"}


def assign_segments(tau: np.ndarray, cuts: list[float]) -> tuple[np.ndarray, dict]:
    """切点来自冻结策略（Policy Valid 上 τ̂ ≥ 0 部分的三分位），Test 上只做查表。"""
    q1, q2 = cuts
    seg = np.where(tau < 0, "negative", np.where(tau >= q2, "high", np.where(tau >= q1, "mid", "low")))
    return seg, {"positive_tertile_cuts": [float(q1), float(q2)], "negative_rule": "tau_hat < 0", "cuts_fit_on": "policy_valid"}


def group_stats(mask: np.ndarray, y: np.ndarray, t: np.ndarray, tau: np.ndarray, resp: np.ndarray,
                e: np.ndarray) -> dict:
    """人群内的实测 uplift：处理组 / 对照组均值按交叉拟合 e(X) 加权自归一化，线性化 95% CI。
    mask 可以是 0/1 选择或选中概率（并列按比例分摊），人数与均值都按概率加权。"""
    w = np.asarray(mask, dtype=float)
    n = float(w.sum())
    out = {"n": n, "share": n / len(y), "tau_pred_mean": float((w * tau).sum() / n) if n else None,
           "response_score_mean": float((w * resp).sum() / n) if n else None}
    if n and ((w > 0) & (t == 1)).sum() > 1 and ((w > 0) & (t == 0)).sum() > 1:
        est, se = weighted_group_diff(y, t, w, e)
        a, b = w * t / e, w * (1 - t) / (1 - e)
        z = norm.ppf(0.975)
        out |= {"uplift": est, "se": se, "ci_low": est - z * se, "ci_high": est + z * se,
                "p_value": float(2 * norm.sf(abs(est / se))) if se > 0 else None,
                "rate_t": float((a * y).sum() / a.sum()), "rate_c": float((b * y).sum() / b.sum())}
    return out


def plot_segments(seg_tab: dict, path: Path, champion: str) -> None:
    segs = [s for s in SEG_ORDER if s in seg_tab and seg_tab[s]["n"] > 0]
    x = np.arange(len(segs))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    pred = [seg_tab[s]["tau_pred_mean"] * 100 for s in segs]
    real = [seg_tab[s].get("uplift", np.nan) * 100 for s in segs]
    lo = [seg_tab[s].get("ci_low", np.nan) * 100 for s in segs]
    hi = [seg_tab[s].get("ci_high", np.nan) * 100 for s in segs]
    ax.bar(x - w / 2 - 0.01, pred, width=w, color="#84b9f3", label=f"Predicted τ̂ ({label(champion)})")
    ax.bar(x + w / 2 + 0.01, real, width=w, color="#1757ac", label="Observed uplift, e(X)-weighted (test RCT)")
    ax.errorbar(x + w / 2 + 0.01, real, yerr=[np.subtract(real, lo), np.subtract(hi, real)], fmt="none", ecolor=INK, capsize=4, lw=1.1)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [f"{SEG_LABEL[s]}\n{seg_tab[s]['share'] * 100:.1f}% of users" for s in segs])
    ax.set(title="Uplift segments: predicted vs observed (95% CI)", ylabel="Uplift (percentage points)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, path)


def plot_heatmap(z: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    lim = float(np.nanmax(np.abs(z.to_numpy()))) or 1.0
    im = ax.imshow(z.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(z.shape[1]), z.columns)
    ax.set_yticks(range(z.shape[0]), [SEG_LABEL[s] for s in z.index])
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = z.iat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.6 * lim else INK)
    ax.grid(False)
    ax.set_title("Feature profile by segment: standardized mean difference vs. all test users")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="(segment mean − overall mean) / overall SD")
    save(fig, path)


def main() -> None:
    ctx = context_from_cli("04_segment_profiling")
    cfg = ctx.cfg
    tgt, F = cfg["target"], cfg["columns"]["features"]
    with track_stage("04_segment_profiling", ctx.run_meta) as info:
        D = require_frozen(ctx)["decisions"]
        champ = D["model"]
        pt = load_scored(ctx, tgt, "test")
        pv = pd.read_parquet(ctx.processed / f"preds_{tgt}_policy_valid.parquet", columns=["row_id", champ])
        test, valid = load_split(ctx, "criteo", "test"), load_split(ctx, "criteo", "policy_valid")
        if not (np.array_equal(test["row_id"].to_numpy(), pt["row_id"].to_numpy())
                and np.array_equal(valid["row_id"].to_numpy(), pv["row_id"].to_numpy())):
            raise RuntimeError("特征与预测文件的行标识不一致")
        Xte = guard_matrix(test, F, tgt, cfg["columns"], allowed=F)
        Xva = guard_matrix(valid, F, tgt, cfg["columns"], allowed=F)
        y, t = pt[tgt].to_numpy().astype(float), pt["treatment"].to_numpy().astype(float)
        e = pt["e_hat"].to_numpy()                                   # 02 中交叉拟合的 e(X)（Train 拟合，Test 只预测）
        tau, resp = pt[champ].to_numpy(), pt["response"].to_numpy()

        seg, seg_rule = assign_segments(tau, D["segments"]["positive_tertile_cuts"])
        seg_tab = {s: group_stats(seg == s, y, t, tau, resp, e) for s in SEG_ORDER}
        means, sds = Xte.mean(axis=0), Xte.std(axis=0)
        z = pd.DataFrame({s: (Xte[seg == s].mean(axis=0) - means) / sds if (seg == s).any() else np.full(len(F), np.nan)
                          for s in SEG_ORDER}, index=F).T
        for s in SEG_ORDER:
            seg_tab[s]["feature_z"] = {f: float(z.loc[s, f]) for f in F}
            seg_tab[s]["top_features"] = z.loc[s].abs().sort_values(ascending=False).index[:3].tolist() if seg_tab[s]["n"] else []

        # 描述性四类型：自然响应倾向 = μ0(X)，中位数在 Policy Valid 上冻结
        hi_nat = pt["mu0_hat"].to_numpy() >= D["segments"]["natural_response_median_mu0"]
        types = np.where(seg == "negative", "negative_predicted_uplift", np.where(seg == "high", "high_predicted_uplift",
                         np.where(hi_nat, "high_natural_low_uplift", "low_natural_low_uplift")))
        type_tab = {k: group_stats(types == k, y, t, tau, resp, e) | {"classic_analogy": TYPE_ANALOGY[k]} for k in TYPE_ANALOGY}

        # 响应模型前 20% 的补贴浪费（选中概率按比例分摊并列，份额按概率加权）
        k = 0.2
        top_resp, top_up = topk_policy(resp, k), topk_policy(tau, k)
        wsum = top_resp.sum()
        waste = {"k": k, "tie_rule": "proportional",
                 "response_top_segment_mix": {s: float(top_resp[seg == s].sum() / wsum) for s in SEG_ORDER},
                 "response_top_low_or_negative_share": float(top_resp[np.isin(seg, ["low", "negative"])].sum() / wsum),
                 "response_top_high_natural_low_uplift_share": float(top_resp[types == "high_natural_low_uplift"].sum() / wsum),
                 "overlap_response_vs_uplift_top": float((top_resp * top_up).sum() / wsum),
                 "response_top": group_stats(top_resp, y, t, tau, resp, e),
                 "uplift_top": group_stats(top_up, y, t, tau, resp, e)}

        # 代理决策树：Policy Valid 上拟合，Test 上验证
        depth = int(cfg["segments"]["surrogate_tree_depth"])
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=max(50, int(0.02 * len(Xva))), random_state=ctx.seed)
        tree.fit(Xva, pv[champ].to_numpy())
        pred_te = tree.predict(Xte)
        r2 = 1 - np.sum((tau - pred_te) ** 2) / np.sum((tau - tau.mean()) ** 2)
        leaf = tree.apply(Xte)
        leaves = []
        for lf in np.unique(leaf):
            m = leaf == lf
            leaves.append({"leaf": int(lf), **group_stats(m, y, t, tau, resp, e), "surrogate_value": float(pred_te[m][0])})
        leaves.sort(key=lambda r: -r["surrogate_value"])
        leaf_real = [r.get("uplift", np.nan) for r in leaves]
        surrogate = {"fit_on": "policy_valid", "max_depth": depth, "fidelity_r2_test": float(r2),
                     "rules": export_text(tree, feature_names=F, decimals=3),
                     "feature_importance": dict(sorted(zip(F, tree.feature_importances_.tolist()), key=lambda kv: -kv[1])),
                     "leaves_test": leaves,
                     "leaf_rank_spearman": spearman_corr([r["surrogate_value"] for r in leaves], leaf_real) if len(leaves) > 2 else None}
        corr = {f: spearman_corr(Xte[:, j], tau) for j, f in enumerate(F)}

        result = {"champion": champ, "uplift_estimator": "e(X) 加权自归一化组间差（交叉拟合 e_hat）", "segment_rule": seg_rule, "segments": seg_tab,
                  "marketing_types": type_tab, "type_rule": "τ̂ 高三分位 = 高预测增益；τ̂<0 = 预测负增益；其余按 μ0(X) 的 Policy Valid 中位数分高 / 低自然响应",
                  "response_model_waste": waste, "surrogate_tree": surrogate,
                  "feature_tau_spearman": dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))), "n_test": len(y)}
        ctx.save(result, "segment_profile.json")
        rows = [{"segment": s, **{k2: v for k2, v in seg_tab[s].items() if k2 not in ("feature_z", "top_features")},
                 "top_features": ",".join(seg_tab[s]["top_features"])} for s in SEG_ORDER]
        pd.DataFrame(rows).to_csv(ctx.artifacts / "segment_table.csv", index=False)
        plot_segments(seg_tab, ctx.artifacts / "segment_uplift.png", champ)
        plot_heatmap(z.loc[[s for s in SEG_ORDER if seg_tab[s]["n"] > 0]], ctx.artifacts / "segment_feature_heatmap.png")
        info.update({"champion": champ, "surrogate_r2": float(r2)})
    for s in SEG_ORDER:
        st = seg_tab[s]
        print(f"  {s:9s} share={st['share']:.3f} pred={st['tau_pred_mean']} real={st.get('uplift')}")
    print(f"  surrogate R²(test)={r2:.3f}  response-top20 low/neg share={waste['response_top_low_or_negative_share']:.3f}")


if __name__ == "__main__":
    main()
