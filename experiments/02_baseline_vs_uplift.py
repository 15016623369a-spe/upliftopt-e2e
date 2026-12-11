"""阶段 2：传统响应基线 + 6 类 Uplift 方法（S / T / X / DR + IPW-TO / Causal Forest）+ PyTorch DragonNet
在同一份数据上训练，落盘 Valid / Test 预测分。树模型底层统一为在 Valid 上调优的 LightGBM（控制变量）；
DragonNet 按 Valid Qini 早停。Test 不参与任何拟合或早停。

另外：
- 主目标 visit 之外，对稀疏 conversion 目标重复训练（消融，量化方差挑战）；
- Hillstrom 多臂：每个邮件臂 vs 不发邮件各拟合一个 X-Learner（结果 = spend），供 05 的线性规划使用；
- 增量训练：`--models dragonnet` 只训练指定模型，合并进已落盘的预测分与 model_training.json，
  其余模型原样复用（先校验已存预测分与当前切分逐行对齐，同一切分、同一种子）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.causal_guard import guard_matrix
from src.data.loader import load_split
from src.metrics.uplift_metrics import compute_qini_coefficient
from src.models.causal_forest import CausalForestModel
from src.models.lgbm_base import spec_from_config, tune_base_params
from src.models.meta_learners import (CrossFitNuisance, DRLearner, IPWTransformedOutcome, SLearner, TLearner,
                                      XLearner)
from src.models.response_baseline import ResponseModel
from src.utils.config import context_from_cli
from src.utils.reproducibility import Timer, load_json, track_stage

MODEL_ORDER = ["response", "s_learner", "t_learner", "x_learner", "dr_learner", "ipw_to", "causal_forest", "dragonnet"]
NEEDS_NUISANCE = {"x_learner", "dr_learner", "ipw_to"}


def make_model(name: str, ctx, spec, best_iter: int):
    cfg, cz = ctx.cfg, ctx.cfg["causal"]
    if name == "response":
        return ResponseModel(spec, cz["response_train_on"])
    if name == "causal_forest":
        return CausalForestModel(spec, best_iter, cfg["causal_forest"], ctx.mcfg["cf_max_train"])
    if name == "dragonnet":
        from src.models.deep_uplift import DragonNet      # 延迟导入：只训练树模型时不需要 PyTorch
        p = dict(cfg["dragonnet"]) | {"max_epochs": ctx.mcfg["dl_max_epochs"], "batch_size": ctx.mcfg["dl_batch"]}
        return DragonNet(p, seed=ctx.seed)
    return {"s_learner": SLearner, "t_learner": TLearner, "x_learner": XLearner, "dr_learner": DRLearner,
            "ipw_to": IPWTransformedOutcome}[name](spec)


def score_stats(s: np.ndarray) -> dict:
    return {"mean": float(s.mean()), "std": float(s.std()), "p01": float(np.quantile(s, 0.01)),
            "p99": float(np.quantile(s, 0.99)), "share_negative": float((s < 0).mean()),
            "n_unique": int(np.unique(s).size)}


def _check_aligned(pred: pd.DataFrame, split: pd.DataFrame, name: str) -> None:
    """增量模式下，已落盘的预测分必须与当前切分逐行对齐，否则拒绝合并。"""
    for c in ("treatment", "visit", "conversion"):
        if len(pred) != len(split) or not np.array_equal(pred[c].to_numpy(), split[c].to_numpy()):
            raise RuntimeError(f"{name} 与当前切分不对齐（列 {c}），请完整重跑 02")


def run_target(ctx, target: str, train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame,
               include_cf: bool, cf_scaling: bool, only: set[str] | None = None, prev: dict | None = None) -> dict:
    cfg = ctx.cfg
    C, F = cfg["columns"], cfg["columns"]["features"]
    Xtr, Xva, Xte = (guard_matrix(d, F, target, C, allowed=F) for d in (train, valid, test))
    ttr, tva = train["treatment"].to_numpy().astype(float), valid["treatment"].to_numpy().astype(float)
    ytr, yva = train[target].to_numpy().astype(float), valid[target].to_numpy().astype(float)
    cz = cfg["causal"]
    names = [m for m in MODEL_ORDER if (only is None or m in only) and (m != "causal_forest" or include_cf)]
    pv_path, pt_path = ctx.processed / f"preds_{target}_valid.parquet", ctx.processed / f"preds_{target}_test.parquet"

    if only is None:
        info: dict = {"n_train": len(ytr), "n_valid": len(yva), "n_test": len(Xte)}
        with Timer() as tm:
            tune = tune_base_params(Xtr, ttr, ytr, Xva, tva, yva, spec_from_config(cfg), cfg["lgbm"]["grid"],
                                    ctx.mcfg["tune_rows"])
        info["tuning"] = tune | {"seconds": round(tm.seconds, 2), "selected_on": "valid logloss of P(Y|X,T)"}
        print(f"  [{target}] tuned {tune['best_params']} best_iter={tune['best_iter']} ({tm.seconds:.0f}s)", flush=True)
    else:
        if prev is None or not pv_path.exists():
            raise RuntimeError("增量训练需要已有的 model_training.json 与预测分，请先完整运行 02")
        info = dict(prev)
        tune = prev["tuning"]
        print(f"  [{target}] 增量训练 {names}，复用已存调参结果与其余模型的预测分", flush=True)
    spec = spec_from_config(cfg, tune["best_params"])

    nuis = None
    if only is None or NEEDS_NUISANCE & set(names):
        nuis = CrossFitNuisance(spec, cz["n_folds"], cz["propensity"], tuple(cz["propensity_clip"]))
        nuis.fit(Xtr, ttr, ytr, Xva, tva, yva)
        nv, nt = nuis.predict(Xva), nuis.predict(Xte)
        info["nuisance"] = nuis.info | {
            "propensity_auc_valid": float(roc_auc_score(tva, nv["e_raw"])),
            "propensity_auc_train_oof": float(roc_auc_score(ttr, nuis.oof["e"])),
            "e_test_mean": float(nt["e_raw"].mean()), "e_test_min": float(nt["e_raw"].min()),
            "e_test_max": float(nt["e_raw"].max())}
        print(f"  [{target}] nuisance {nuis.info['seconds']:.0f}s  propensity AUC(valid)={info['nuisance']['propensity_auc_valid']:.4f}", flush=True)

    if only is None:
        pv = pd.DataFrame({"treatment": valid["treatment"].to_numpy(), "visit": valid["visit"].to_numpy(),
                           "conversion": valid["conversion"].to_numpy(), "e_hat": nv["e"]})
        pt = pd.DataFrame({"treatment": test["treatment"].to_numpy(), "visit": test["visit"].to_numpy(),
                           "conversion": test["conversion"].to_numpy(), "e_hat": nt["e"]})
        info["models"] = {}
    else:
        pv, pt = pd.read_parquet(pv_path), pd.read_parquet(pt_path)
        _check_aligned(pv, valid, pv_path.name)
        _check_aligned(pt, test, pt_path.name)
        info["models"] = dict(info.get("models", {}))
        if nuis is None:                                   # 只有 X-Learner 预测需要 e；增量模式下沿用已存 e_hat
            nv, nt = {"e": pv["e_hat"].to_numpy()}, {"e": pt["e_hat"].to_numpy()}
    models = {name: make_model(name, ctx, spec, tune["best_iter"]) for name in names}
    for name, m in models.items():
        with Timer() as tm:
            m.fit(Xtr, ttr, ytr, Xva, tva, yva, nuisance=nuis)
        with Timer() as tp:
            if name == "x_learner":
                sv, st = m.predict(Xva, e=nv["e"]), m.predict(Xte, e=nt["e"])
            else:
                sv, st = m.predict(Xva), m.predict(Xte)
        pv[name], pt[name] = sv, st
        mi = {"fit_seconds": round(tm.seconds, 2), "predict_seconds": round(tp.seconds, 2),
              "valid_qini": compute_qini_coefficient(yva, tva, sv), "test_score_stats": score_stats(st)}
        mi |= m.info if isinstance(m.info, dict) else {}
        if name == "s_learner":
            mi["treatment_split_share"] = m.treatment_split_share()
        if name in ("dr_learner", "ipw_to"):
            mi["pseudo_outcome"] = m.pseudo_stats
        info["models"][name] = mi
        print(f"  [{target}] {name:14s} fit {tm.seconds:7.1f}s  valid Qini={mi['valid_qini']:.4f}", flush=True)
    if include_cf and cf_scaling and "causal_forest" in models:
        cf = models["causal_forest"]
        info["models"]["causal_forest"]["scaling"] = cf.time_scaling(Xtr, ttr, ytr, list(ctx.mcfg["cf_scaling"])) + [
            {"n_train": cf.info["n_train_used"], "fit_seconds": cf.info["fit_seconds"]}]
        print(f"  [{target}] causal forest scaling {info['models']['causal_forest']['scaling']}", flush=True)
    pv.to_parquet(ctx.processed / f"preds_{target}_valid.parquet", index=False)
    pt.to_parquet(ctx.processed / f"preds_{target}_test.parquet", index=False)
    return info


def run_hillstrom(ctx) -> dict:
    cfg = ctx.cfg
    H = cfg["data"]["hillstrom"]
    hcols = H["columns"]
    out_y = cfg["budget"]["hillstrom"]["outcome"]
    tr, va, te = (load_split(ctx, "hillstrom", s) for s in ("train", "valid", "test"))
    feats = [c for c in tr.columns if c not in ("arm", "visit", "conversion", "spend")]
    spec = spec_from_config(cfg, H["lgbm"])
    preds = {"valid": va[["arm", "visit", "conversion", "spend"]].copy(), "test": te[["arm", "visit", "conversion", "spend"]].copy()}
    info: dict = {"features": feats, "outcome": out_y, "model": H["model"], "arms": {}}
    Xva_all = guard_matrix(va, feats, out_y, hcols, allowed=feats)
    Xte_all = guard_matrix(te, feats, out_y, hcols, allowed=feats)
    for arm_name, a in H["arms"].items():
        if a == 0:
            continue
        sub = {k: d[d["arm"].isin([0, a])] for k, d in (("train", tr), ("valid", va), ("test", te))}
        X = {k: guard_matrix(d, feats, out_y, hcols, allowed=feats) for k, d in sub.items()}
        t = {k: (d["arm"] == a).to_numpy().astype(float) for k, d in sub.items()}
        y = {k: d[out_y].to_numpy().astype(float) for k, d in sub.items()}
        with Timer() as tm:
            nuis = CrossFitNuisance(spec, cfg["causal"]["n_folds"], "constant", tuple(cfg["causal"]["propensity_clip"]),
                                    task="regression").fit(X["train"], t["train"], y["train"], X["valid"], t["valid"], y["valid"])
            xl = XLearner(spec).fit(X["train"], t["train"], y["train"], X["valid"], t["valid"], y["valid"], nuisance=nuis)
        preds["valid"][f"tau_{a}"] = xl.predict(Xva_all)
        preds["test"][f"tau_{a}"] = xl.predict(Xte_all)
        qv = compute_qini_coefficient(y["valid"], t["valid"], xl.predict(X["valid"]))
        qt = compute_qini_coefficient(y["test"], t["test"], xl.predict(X["test"]))
        info["arms"][arm_name] = {"arm_id": a, "fit_seconds": round(tm.seconds, 2), "n_train": len(y["train"]),
                                  "valid_qini_spend": qv, "test_qini_spend": qt,
                                  "test_tau_mean": float(preds["test"][f"tau_{a}"].mean()),
                                  "test_tau_std": float(preds["test"][f"tau_{a}"].std()), **xl.info}
        print(f"  [hillstrom] {arm_name}: valid Qini(spend)={qv:.4f} test Qini={qt:.4f}", flush=True)
    for s, p in preds.items():
        p.to_parquet(ctx.processed / f"hillstrom_preds_{s}.parquet", index=False)
    return info


def main() -> None:
    ctx = context_from_cli("02_baseline_vs_uplift", add_args=lambda p: p.add_argument(
        "--models", default=None, help="逗号分隔的模型名：只训练这些并合并进已存结果（如 dragonnet）"))
    cfg = ctx.cfg
    only = set(ctx.args["models"].split(",")) if ctx.args.get("models") else None
    if only and not only <= set(MODEL_ORDER) | {"hillstrom"}:
        raise SystemExit(f"未知模型 {only - set(MODEL_ORDER)}；可选 {MODEL_ORDER}")
    prev_all = load_json(ctx.artifacts / "model_training.json") if only else {}
    train, valid, test = (load_split(ctx, "criteo", s) for s in ("train", "valid", "test"))
    out: dict = {k: v for k, v in prev_all.items() if k != "_meta"} if only else {}
    out |= {"model_order": MODEL_ORDER, "base_learner": "树模型为 LightGBM（统一底座，Valid 早停）；DragonNet 为 PyTorch（Valid Qini 早停）"}
    stage = "02_baseline_vs_uplift" if only is None else f"02_baseline_vs_uplift[{','.join(sorted(only))}]"
    with track_stage(stage, ctx.run_meta) as info:
        for tgt, cf, scal in ((cfg["target"], True, True), (cfg["secondary_target"], bool(ctx.mcfg["secondary_cf"]), False)):
            print(f"== target {tgt}", flush=True)
            out[tgt] = run_target(ctx, tgt, train, valid, test, include_cf=cf, cf_scaling=scal, only=only,
                                  prev=prev_all.get(tgt))
        if only is None or "hillstrom" in only:
            print("== hillstrom", flush=True)
            out["hillstrom"] = run_hillstrom(ctx)
        info["n_train"] = len(train)
        info["model_seconds"] = {m: v["fit_seconds"] for m, v in out[cfg["target"]]["models"].items()
                                 if only is None or m in only}
    ctx.save(out, "model_training.json")


if __name__ == "__main__":
    main()
