"""V4 M2 · 共用因果评价与成本。

每个数据单元（数据集 × 块 × 世界）只建一套公共结果模型：Train 按动作五折（seed 3102），逐臂 LightGBM（参数继承对应 V3 YAML），
Model Valid 早停；Train 行恰得一次 OOF，Cal / Select / Eval 用训练折集成（Eval 只用 X）。成本表每块生成一次并冻结：
基础与哈希情景跨世界共享，代理情景按世界（训练用 OOF 代理，其余用折集成）。只读可见分区标签；Eval 标签与真值从不打开。
产出：folds.parquet、oof.parquet、nuisance/…、models/common/…、evaluator.json、dr_checks.json、costs_manifest.json、costs/…。
"""
from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from src.v3.config import load_config as load_v3
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError
from src.v3.run import StageResult, atomic_write_bytes, atomic_write_json, sha256_file
from src.v4 import costs as K4
from src.v4 import data as D
from src.v4 import nuisance as NU
from src.v4.access import LabelGateV4, journal_summary
from src.v4.run import RunContext
from src.v4.simulation import world_spec


def _e_vec(cfg: Any, world: str, k: int) -> np.ndarray:
    if world == "REAL":
        return np.full(k, 1.0 / k)
    return np.array([float(Fraction(p)) for p in world_spec(cfg.raw["simulation"], world)["propensity"]])


def _lgbm(cfg: Any, v3name: str) -> dict[str, Any]:
    p = dict(load_v3(v3name).raw["crossfit"]["lgbm"])
    p["max_rounds"] = min(p["max_rounds"], cfg.raw["training"]["lgbm_max_rounds"])
    return p


def run_m2(ctx: RunContext) -> StageResult:
    items = [it for it in D.catalog(ctx.run_dir, ctx.cfg) if not it.get("formal")]
    if not items:
        raise AcceptanceError("没有可用的数据单元（先完成 M1）")
    return crossfit_stage(ctx, items, "M2", suffix="")


def crossfit_stage(ctx: RunContext, items: list[dict[str, Any]], stage: str, *, suffix: str) -> StageResult:
    """对给定数据单元做公共交叉拟合与成本表（M2；正式块在 --evaluate 中以 suffix='_formal' 调用）。"""
    cfg, rd = ctx.cfg, ctx.run_dir
    checks, outputs, exc = [], [], []
    cf = cfg.raw["crossfit"]
    qs = sorted({*cfg.raw["budgets"]["train_q"], *cfg.raw["budgets"]["valid_q"], *cfg.raw["budgets"]["formal_q"],
                 *cfg.raw["budgets"]["extrapolation_q"]})
    fold_rows, oof_rows, info, warns, overlap = [], [], {}, [], []
    cman: dict[str, Any] = {"label": "SIMULATED_COST", "q": qs, "entries": {},
                            "rule": "Bmax=Σᵢ maxₐ Cᵢₐ（合法动作）；B=(Bmax×q)//100；生成一次后冻结，不因预算变化重分档；限臂前算 B"}
    ok_once = ok_prob = ok_support = True
    t_fit = time.perf_counter()
    for it in items:
        ds, b, k = it["dataset"], it["block"], it["k"]
        base = rd / "data" / ds / f"b{b}"
        feat = {p: read_columns(base / "features" / f"{p}.parquet", ["row_id", *it["feats"]]) for p in it["parts"]}
        ids = {p: f["row_id"].to_numpy(np.int64) for p, f in feat.items()}
        X = {p: f[it["feats"]].to_numpy(np.float64) for p, f in feat.items()}
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, stage, log_path=rd / "access.jsonl")
        params = _lgbm(cfg, it["v3cfg"])
        others = [p for p in it["parts"] if p != "train"]
        # 基础与哈希情景：每块一次，跨世界共享
        for s in K4.scenarios(cfg):
            if K4.is_proxy(cfg, s):
                continue
            for p in it["parts"]:
                C, M = K4.cost_matrix(cfg, s, ids[p], arms=k)
                tab = pd.DataFrame(C, columns=[f"c_A{j}" for j in range(k)])
                tab.insert(0, "row_id", ids[p])
                fp = D.write_parquet(rd / "costs" / ds / f"b{b}" / s / f"{p}.parquet", tab)
                outputs.append(fp)
                bm = int(np.where(M, C, 0).max(1).sum())
                cman["entries"][f"{ds}/b{b}/{s}/{p}"] = {"n": int(ids[p].size), "bmax": bm,
                                                         "B": {str(q): K4.budget(C, M, q) for q in qs}, "sha256": sha256_file(fp)}
        for w in it["worlds"]:
            e = _e_vec(cfg, w, k)
            vis = [p for p in it["parts"] if p != "eval"]
            cols = ["row_id", "a", "e", *it["outcomes"]]
            lab = {p: gate.read(p, lambda q_=base / w / "labels" / f"{p}.parquet": read_columns(q_, cols),
                                expected_ids=ids[p], block=b) for p in vis}
            for p in vis:
                ok_support &= np.unique(lab[p]["a"]).size == k and bool(np.allclose(lab[p]["e"], e[lab[p]["a"]]))
            for out in it["outcomes"]:
                res = NU.fit_common(ids["train"], X["train"], lab["train"]["a"].to_numpy(), lab["train"][out].to_numpy(),
                                    X["model_valid"], lab["model_valid"]["a"].to_numpy(), lab["model_valid"][out].to_numpy(),
                                    {p: X[p] for p in others}, k=k, params=params, seed=cf["seed"], folds=cf["n_folds"],
                                    smoothing=float(cf["single_class_smoothing"]))
                ok_once &= bool((res["oof_count"] == 1).all())
                preds = {"train": res["oof"], **res["preds"]}
                ok_prob &= all(np.isfinite(v).all() and (v > 0).all() and (v < 1).all() for v in preds.values())
                warns += [f"{ds}/b{b}/{w}/{out}/{x}" for x in res["warnings"]]
                key = f"{ds}/b{b}/{w}/{out}"
                info[key] = [{kk: vv for kk, vv in i.items() if kk != "train_ids_sha256"} for i in res["info"]]
                for model, i in zip(res["models"], res["info"]):
                    mp = rd / "models" / "common" / ds / f"b{b}" / w / out / f"fold{i['fold']}_A{i['arm']}.txt"
                    atomic_write_bytes(mp, model.to_string().encode())
                    outputs.append(mp)
                for p, m in preds.items():
                    df = pd.DataFrame(m, columns=[f"m_A{j}" for j in range(k)])
                    df.insert(0, "row_id", ids[p])
                    outputs.append(D.write_parquet(rd / "nuisance" / ds / f"b{b}" / w / out / f"{p}.parquet", df))
                o = pd.DataFrame(res["oof"], columns=[f"m_A{j}" for j in range(k)])
                o.insert(0, "row_id", ids["train"])
                for c, v in (("dataset", ds), ("block", b), ("world", w), ("outcome", out), ("fold", res["folds"])):
                    o.insert(1, c, v)
                oof_rows.append(o)
                if out == "y":
                    fold_rows.append(pd.DataFrame({"dataset": ds, "block": b, "world": w, "row_id": ids["train"],
                                                   "fold": res["folds"]}))
                    for p in vis:                                          # 常数策略重叠诊断
                        E = np.tile(e, (len(lab[p]), 1))
                        for j in range(k):
                            ev = NU.evaluate_list(np.full(len(lab[p]), j), preds[p], lab[p]["a"].to_numpy(),
                                                  lab[p][out].to_numpy(), E)
                            overlap.append({"item": key, "partition": p, "policy": f"always_A{j}", **ev})
                    # 代理情景：按世界
                    for s in K4.scenarios(cfg):
                        if not K4.is_proxy(cfg, s):
                            continue
                        for p in it["parts"]:
                            m = preds[p]
                            C, M = K4.cost_matrix(cfg, s, ids[p], arms=k, proxy=(m[:, 1:] - m[:, [0]]).max(1))
                            tab = pd.DataFrame(C, columns=[f"c_A{j}" for j in range(k)])
                            tab.insert(0, "row_id", ids[p])
                            fp = D.write_parquet(rd / "costs" / ds / f"b{b}" / s / w / f"{p}.parquet", tab)
                            outputs.append(fp)
                            bm = int(np.where(M, C, 0).max(1).sum())
                            cman["entries"][f"{ds}/b{b}/{s}/{w}/{p}"] = {"n": int(ids[p].size), "bmax": bm,
                                                                         "B": {str(q): K4.budget(C, M, q) for q in qs},
                                                                         "sha256": sha256_file(fp)}
    fit_s = time.perf_counter() - t_fit
    p = rd / f"folds{suffix}.parquet"
    outputs.append(D.write_parquet(p, pd.concat(fold_rows)))
    p2 = rd / f"oof{suffix}.parquet"
    outputs.append(D.write_parquet(p2, pd.concat(oof_rows)))
    checks.append(ctx.check(f"{stage}.crossfit", "每世界每块一套公共模型；Train 按动作五折（seed 3102）恰一次 OOF、无折内自预测；"
                            "Cal / Select / Eval 用训练折集成；概率在 (0,1)",
                            {"items": len(info), "oof_once": ok_once, "prob_ok": ok_prob, "fit_s": round(fit_s, 1)},
                            ok_once and ok_prob, t0=t_fit, evidence=p2))
    checks.append(ctx.check(f"{stage}.support", "可见分区各臂有样本，e 与世界设计一致（完整 N×K）", ok_support, ok_support))

    t0 = time.perf_counter()
    G, g = NU.gamma_g(np.array([[0.2, 0.3]]), np.array([1]), np.array([1.0]), np.array([[0.5, 0.5]]))
    rng = np.random.default_rng(cfg.primary_seed)
    ids_t = np.arange(500, dtype=np.int64)
    m_t = rng.uniform(0.05, 0.3, (500, 3))
    A_t, Y_t = rng.integers(0, 3, 500), (rng.random(500) < 0.3).astype(float)
    E_t = np.full((500, 3), 1 / 3)
    perm = rng.permutation(500)
    g1, g2 = NU.gamma_by_id(ids_t, m_t, A_t, Y_t, E_t), NU.gamma_by_id(ids_t[perm], m_t[perm], A_t[perm], Y_t[perm], E_t[perm])
    zero = NU.evaluate_list(np.where(A_t == 0, 1, 0), m_t, A_t, Y_t, E_t)
    C3, M3 = K4.cost_matrix(cfg, "S0", np.arange(3200, dtype=np.int64), arms=3)
    checks_dr = {"hand_gamma": G.tolist(), "hand_g": g.tolist(),
                 "hand_ok": bool(np.allclose(G, [[0.2, 1.7]]) and np.allclose(g, [[0, 1.5]])),
                 "id_order_invariant": all(np.array_equal(g1[i], g2[i]) for i in ids_t),
                 "zero_hits_not_estimable": not zero["estimable"] and zero["ess"] is None,
                 "three_arm_3200_S0_q10": K4.budget(C3, M3, 10), "overlap_rows": len(overlap)}
    ok = checks_dr["hand_ok"] and checks_dr["id_order_invariant"] and checks_dr["zero_hits_not_estimable"] and \
        checks_dr["three_arm_3200_S0_q10"] == 3840
    p = rd / f"dr_checks{suffix}.json"
    atomic_write_json(p, checks_dr | {"overlap": overlap})
    outputs.append(p)
    checks.append(ctx.check(f"{stage}.dr_checks", "手算 m=[0.2,0.3]、A=1、Y=1、e=[0.5,0.5] → Γ=[0.2,1.7]、g=[0,1.5]；按 ID 对齐不受行序影响；"
                            "零命中不可估；3200 人三臂 S0、q=10 → 3840 点",
                            {k_: v for k_, v in checks_dr.items() if k_ != "overlap_rows"}, ok, t0=t0, evidence=p))
    bad_ov = [o for o in overlap if not o["estimable"]]
    checks.append(ctx.check(f"{stage}.overlap", "所有“全给 a”策略在各可见分区可估（命中>0、ESS>0）", {"rows": len(overlap), "not_estimable": len(bad_ov)},
                            not bad_ov, t0=t0))
    t0 = time.perf_counter()
    p = rd / f"costs_manifest{suffix}.json"
    atomic_write_json(p, cman)
    outputs.append(p)
    ok = all(all(v["B"][str(q)] == v["bmax"] * q // 100 for q in qs) for v in cman["entries"].values())
    checks.append(ctx.check(f"{stage}.costs", "成本为非负整数点，A0 恒可行零成本；基础 / 哈希情景跨世界共享、代理情景按世界；B=(Bmax×q)//100",
                            {"tables": len(cman["entries"]), "q": qs}, ok, t0=t0, evidence=p))
    p = rd / f"evaluator{suffix}.json"
    atomic_write_json(p, {"estimator": "逐臂 LightGBM 公共结果模型（参数继承 V3 YAML）", "folds": cf["n_folds"], "seed": cf["seed"],
                          "preprocessing": "无训练折外拟合：特征已在 M1 由 Train 标准化（半合成）或为原始数值（Hillstrom）",
                          "calibration": "Cal 保留，默认不校准", "smoothing": cf["single_class_smoothing"], "warnings": warns,
                          "formula": "Γ=m+1[A=a](Y−m)/e，完整 N×K 设计概率；g=Γ−Γ₀；DR=meanΓᵢ,hᵢ；不裁剪",
                          "fits": info, "fit_seconds": round(fit_s, 2)})
    outputs.append(p)
    if warns:
        exc.append(f"单类臂已平滑并告警：{len(warns)} 处")
    s = journal_summary(rd / "access.jsonl")
    reads = [r for r in s["_intents"].values() if r["stage"] == stage]
    ok = all(r["partition"] != "eval" and r["kind"] != "truth" for r in reads)
    checks.append(ctx.check(f"{stage}.isolation", "只读可见分区事实标签；Eval 标签与真值从不打开", {"m2_reads": len(reads)}, ok))
    return StageResult(checks, outputs, summary=f"{len(info)} 套公共模型，拟合 {fit_s:.1f}s", exceptions=exc)
