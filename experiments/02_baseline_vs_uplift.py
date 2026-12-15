"""阶段 2：传统响应基线 + 6 类 Uplift 方法（S / T / X / DR + IPW-TO / Causal Forest）+ PyTorch DragonNet
在同一份 Train 上训练。树模型底层统一为在 Model Valid 上调优的 LightGBM（控制变量）；DragonNet 按 Model Valid 上的训练损失早停（不用 Qini，避免与冠军选择共用指标）。
Policy Valid 与 Test 不参与任何拟合、调参或早停。

落盘（V2）：
- preds_<target>_<split>.parquet（split ∈ model_valid / policy_valid / test）只含 row_id、各模型得分与交叉拟合的
  nuisance（mu0_hat、mu1_hat、e_hat、e_raw），不含任何标签；评估时按 row_id 与切分文件中的标签合并；
- model_training.json 记录每个切分的行标识与特征指纹；可序列化的模型另存 data/processed/<mode>/models/。

另外：
- 主目标 visit 之外，对稀疏 conversion 目标重复训练（消融，量化方差挑战）；
- Hillstrom 多臂：每个邮件臂 vs 不发邮件各拟合一个 X-Learner（结果 = spend），供 05 的线性规划使用；
- 增量训练：`--models dragonnet` 只训练指定模型并合并进已落盘的预测分，先按 row_id 与特征指纹校验对齐。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.causal_guard import guard_matrix
from src.data.loader import load_split
from src.data.splitter import SCORED_SPLITS
from src.metrics.uplift_metrics import compute_qini_coefficient
from src.models.causal_forest import CausalForestModel
from src.models.lgbm_base import spec_from_config, tune_base_params
from src.models.meta_learners import (CrossFitNuisance, DRLearner, IPWTransformedOutcome, SLearner, TLearner,
                                      XLearner)
from src.models.response_baseline import ResponseModel
from src.utils.config import context_from_cli
from src.utils.fingerprint import array_sha256, file_sha256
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


def split_fingerprint(df: pd.DataFrame, X: np.ndarray) -> dict[str, str]:
    """行标识顺序 + 特征矩阵的指纹：同长度、同标签分布的两份数据行序错位也能发现。"""
    return {"row_id_sha256": array_sha256(df["row_id"].to_numpy(np.int64)), "features_sha256": array_sha256(X)}


def check_aligned(pred: pd.DataFrame, split: pd.DataFrame, X: np.ndarray, stored: dict | None, name: str) -> None:
    """增量模式：已落盘的预测分必须与当前切分逐行对齐（row_id 顺序 + 特征指纹），否则拒绝合并。"""
    if len(pred) != len(split) or not np.array_equal(pred["row_id"].to_numpy(), split["row_id"].to_numpy()):
        raise RuntimeError(f"{name} 的 row_id 与当前切分不一致，请完整重跑 02")
    if stored is None or stored != split_fingerprint(split, X):
        raise RuntimeError(f"{name} 的特征指纹与训练时记录的不一致，请完整重跑 02")


def save_model(ctx, target: str, name: str, model) -> dict:
    """可序列化的模型另存（供审计 / 回放）；失败时如实标注只支持当前样本回放。"""
    path = ctx.processed / "models" / target / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(model, path, compress=3)
        return {"file": f"models/{target}/{path.name}", "sha256": file_sha256(path)}
    except Exception as exc:                              # noqa: BLE001 —— torch / econml 对象可能无法序列化
        path.unlink(missing_ok=True)
        return {"file": None, "replay_only": f"{type(exc).__name__}: 只支持当前样本回放"}


def run_target(ctx, target: str, train: pd.DataFrame, scored: dict[str, pd.DataFrame],
               include_cf: bool, cf_scaling: bool, only: set[str] | None = None, prev: dict | None = None) -> dict:
    cfg = ctx.cfg
    C, F = cfg["columns"], cfg["columns"]["features"]
    valid = scored["model_valid"]                          # 早停 / 调参只用 Model Valid
    Xtr = guard_matrix(train, F, target, C, allowed=F)
    Xs = {s: guard_matrix(d, F, target, C, allowed=F) for s, d in scored.items()}
    Xva = Xs["model_valid"]
    ttr, tva = train["treatment"].to_numpy().astype(float), valid["treatment"].to_numpy().astype(float)
    ytr, yva = train[target].to_numpy().astype(float), valid[target].to_numpy().astype(float)
    cz = cfg["causal"]
    names = [m for m in MODEL_ORDER if (only is None or m in only) and (m != "causal_forest" or include_cf)]
    paths = {s: ctx.processed / f"preds_{target}_{s}.parquet" for s in SCORED_SPLITS}
    fps = {"train": split_fingerprint(train, Xtr)} | {s: split_fingerprint(scored[s], Xs[s]) for s in SCORED_SPLITS}

    if only is None:
        info: dict = {"n_train": len(ytr), **{f"n_{s}": len(d) for s, d in scored.items()}, "early_stopping_split": "model_valid",
                      "fingerprints": fps}
        with Timer() as tm:
            tune = tune_base_params(Xtr, ttr, ytr, Xva, tva, yva, spec_from_config(cfg), cfg["lgbm"]["grid"],
                                    ctx.mcfg["tune_rows"])
        info["tuning"] = tune | {"seconds": round(tm.seconds, 2), "selected_on": "model_valid logloss of P(Y|X,T)"}
        print(f"  [{target}] tuned {tune['best_params']} best_iter={tune['best_iter']} ({tm.seconds:.0f}s)", flush=True)
    else:
        if prev is None or not all(p.exists() for p in paths.values()):
            raise RuntimeError("增量训练需要已有的 model_training.json 与预测分，请先完整运行 02")
        info = dict(prev)
        tune = prev["tuning"]
        print(f"  [{target}] 增量训练 {names}，复用已存调参结果与其余模型的预测分", flush=True)
    spec = spec_from_config(cfg, tune["best_params"])

    nuis = None
    if only is None or NEEDS_NUISANCE & set(names):
        nuis = CrossFitNuisance(spec, cz["n_folds"], cz["propensity"], tuple(cz["propensity_clip"]))
        nuis.fit(Xtr, ttr, ytr, Xva, tva, yva)
        npred = {s: nuis.predict(Xs[s]) for s in SCORED_SPLITS}
        info["nuisance"] = nuis.info | {
            "propensity_auc_valid": float(roc_auc_score(tva, npred["model_valid"]["e_raw"])),
            "propensity_auc_train_oof": float(roc_auc_score(ttr, nuis.oof["e"])),
            "e_test_mean": float(npred["test"]["e_raw"].mean()), "e_test_min": float(npred["test"]["e_raw"].min()),
            "e_test_max": float(npred["test"]["e_raw"].max())}
        print(f"  [{target}] nuisance {nuis.info['seconds']:.0f}s  propensity AUC(model_valid)={info['nuisance']['propensity_auc_valid']:.4f}", flush=True)
        if only is None:
            info["nuisance_model"] = save_model(ctx, target, "nuisance", nuis)

    if only is None:
        # 预测文件不含标签：row_id + 交叉拟合 nuisance（每个目标各用自己的结果模型）
        preds = {s: pd.DataFrame({"row_id": scored[s]["row_id"].to_numpy(), "mu0_hat": npred[s]["mu0"], "mu1_hat": npred[s]["mu1"],
                                  "e_hat": npred[s]["e"], "e_raw": npred[s]["e_raw"]}) for s in SCORED_SPLITS}
        info["models"] = {}
    else:
        preds = {s: pd.read_parquet(p) for s, p in paths.items()}
        for s in SCORED_SPLITS:
            check_aligned(preds[s], scored[s], Xs[s], (prev.get("fingerprints") or {}).get(s), paths[s].name)
        info["models"] = dict(info.get("models", {}))
        if nuis is None:                                   # 只有 X-Learner 预测需要 e；增量模式下沿用已存 e_hat
            npred = {s: {"e": preds[s]["e_hat"].to_numpy()} for s in SCORED_SPLITS}
    models = {name: make_model(name, ctx, spec, tune["best_iter"]) for name in names}
    for name, m in models.items():
        with Timer() as tm:
            m.fit(Xtr, ttr, ytr, Xva, tva, yva, nuisance=nuis)
        with Timer() as tp:
            out = {s: (m.predict(Xs[s], e=npred[s]["e"]) if name == "x_learner" else m.predict(Xs[s])) for s in SCORED_SPLITS}
        for s in SCORED_SPLITS:
            preds[s][name] = out[s]
        sv, st = out["model_valid"], out["test"]
        mi = {"fit_seconds": round(tm.seconds, 2), "predict_seconds": round(tp.seconds, 2),
              "valid_qini": compute_qini_coefficient(yva, tva, sv), "valid_split": "model_valid",
              "test_score_stats": score_stats(st), "saved_model": save_model(ctx, target, name, m)}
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
    for s in SCORED_SPLITS:
        preds[s].to_parquet(paths[s], index=False)
    return info


def run_hillstrom(ctx) -> dict:
    cfg = ctx.cfg
    H = cfg["data"]["hillstrom"]
    hcols = H["columns"]
    out_y = cfg["budget"]["hillstrom"]["outcome"]
    tr = load_split(ctx, "hillstrom", "train")
    sc = {s: load_split(ctx, "hillstrom", s) for s in SCORED_SPLITS}
    feats = [c for c in tr.columns if c not in ("row_id", "arm", "visit", "conversion", "spend")]
    spec = spec_from_config(cfg, H["lgbm"])
    preds = {s: pd.DataFrame({"row_id": d["row_id"].to_numpy()}) for s, d in sc.items()}   # 不含标签
    info: dict = {"features": feats, "outcome": out_y, "model": H["model"], "early_stopping_split": "model_valid", "arms": {}}
    X_all = {s: guard_matrix(d, feats, out_y, hcols, allowed=feats) for s, d in sc.items()}
    va = sc["model_valid"]
    for arm_name, a in H["arms"].items():
        if a == 0:
            continue
        sub = {k: d[d["arm"].isin([0, a])] for k, d in (("train", tr), ("valid", va))}
        X = {k: guard_matrix(d, feats, out_y, hcols, allowed=feats) for k, d in sub.items()}
        t = {k: (d["arm"] == a).to_numpy().astype(float) for k, d in sub.items()}
        y = {k: d[out_y].to_numpy().astype(float) for k, d in sub.items()}
        with Timer() as tm:
            nuis = CrossFitNuisance(spec, cfg["causal"]["n_folds"], "constant", tuple(cfg["causal"]["propensity_clip"]),
                                    task="regression").fit(X["train"], t["train"], y["train"], X["valid"], t["valid"], y["valid"])
            xl = XLearner(spec).fit(X["train"], t["train"], y["train"], X["valid"], t["valid"], y["valid"], nuisance=nuis)
        for s in SCORED_SPLITS:
            preds[s][f"tau_{a}"] = xl.predict(X_all[s])
        qv = compute_qini_coefficient(y["valid"], t["valid"], xl.predict(X["valid"]))
        info["arms"][arm_name] = {"arm_id": a, "fit_seconds": round(tm.seconds, 2), "n_train": len(y["train"]),
                                  "valid_qini_spend": qv, "test_tau_mean": float(preds["test"][f"tau_{a}"].mean()),
                                  "test_tau_std": float(preds["test"][f"tau_{a}"].std()), **xl.info}
        print(f"  [hillstrom] {arm_name}: model_valid Qini(spend)={qv:.4f}", flush=True)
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
    train = load_split(ctx, "criteo", "train")
    scored = {s: load_split(ctx, "criteo", s) for s in SCORED_SPLITS}
    out: dict = {k: v for k, v in prev_all.items() if k != "_meta"} if only else {}
    out |= {"model_order": MODEL_ORDER, "base_learner": "树模型为 LightGBM（统一底座，Model Valid 早停）；DragonNet 为 PyTorch（Model Valid 损失早停）"}
    stage = "02_baseline_vs_uplift" if only is None else f"02_baseline_vs_uplift[{','.join(sorted(only))}]"
    with track_stage(stage, ctx.run_meta) as info:
        for tgt, cf, scal in ((cfg["target"], True, True), (cfg["secondary_target"], bool(ctx.mcfg["secondary_cf"]), False)):
            print(f"== target {tgt}", flush=True)
            out[tgt] = run_target(ctx, tgt, train, scored, include_cf=cf, cf_scaling=scal, only=only,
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
