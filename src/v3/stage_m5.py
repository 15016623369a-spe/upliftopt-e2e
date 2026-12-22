"""M5 · D1 隐式微分与 StopGrad（主场景：主成本情景 × 主预算 × 主种子 × 主世界）。

锁定初始化（M3 共享起点）、批序、步数、学习率、温度、α 与种子；两分支同一前向，只有反向不同。
每组 (T, α) 两个分支都训练，按两分支 Select 硬 DR 均值成对选参（平局：更低平均消耗 → 名称序）。
推理：原始 s（未校准概率差）交 M3 分配器，不复用 λ。另报激活率、λ 分位、D、梯度范数、预算残差、软硬价值差、
修复率，以及训练批大小与整批推理的差异。
产出：gradcheck.json、solver_trace.csv、mechanism_pairs.json、soft_hard_gap.csv、allocation_d1.parquet、models/d1/…。
"""
from __future__ import annotations

import itertools
import time
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.v3 import allocation as AL
from src.v3 import baselines as BL
from src.v3 import costs as K
from src.v3 import direct as P1
from src.v3 import dr
from src.v3 import implicit as IM
from src.v3 import neural as NN
from src.v3.access import LabelGate
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError
from src.v3.run import RunContext, StageResult, atomic_write_bytes, atomic_write_json, load_json
from src.v3.stage_m1 import write_parquet
from src.v3.stage_m3 import _read_costs

PARTS = ("train", "select")
BRANCHES = {"D1-Implicit": True, "D1-StopGrad": False}
LOW_ACTIVATION = 0.05


def _list_from(rd, name: str, ids: np.ndarray, **filt) -> np.ndarray:
    t = read_columns(rd / name, ["row_id", "action", *filt])
    for k, v in filt.items():
        t = t[t[k] == v]
    return t.set_index("row_id").loc[ids, "action"].to_numpy()


def run_m5(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    k, feats, seed = cfg.n_actions, cfg.raw["features"], cfg.primary_seed
    mcfg, ncfg = cfg.mode_cfg(ctx.mode), cfg.raw["training"]["neural"]
    world = "REAL" if cfg.dataset == "hillstrom" else cfg.raw["simulation"]["primary_world"]
    scen, q = cfg.raw["costs"]["primary"], cfg.raw["budget"]["q_primary_pct"]
    amap = load_json(rd / "action_map.json")
    e_vec = np.array([float(Fraction(p)) for p in amap["propensity_by_world"][world]])
    gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M5", log_path=rd / "access" / "M5.jsonl")
    checks, outputs = [], []

    # ------------------------------------------------ 梯度验收（与数据无关，先做）
    t0 = time.perf_counter()
    gc = IM.gradient_suite(seed)
    p = rd / "gradcheck.json"
    atomic_write_json(p, gc)
    outputs.append(p)
    checks.append(ctx.check("M5.gradcheck", "手算反例、前向相同、松弛一致、活跃正交、数值梯度（活跃 / 松弛各 24 点）、切换点、极端输入",
                            {kk: v["pass"] for kk, v in gc.items() if isinstance(v, dict)}, gc["all_pass"], t0=t0,
                            evidence=p))

    # ------------------------------------------------ 数据
    feat = {pp: read_columns(rd / "data" / "features" / f"{pp}.parquet", ["row_id", *feats]) for pp in PARTS}
    ids = {pp: f["row_id"].to_numpy(np.int64) for pp, f in feat.items()}
    X = {pp: f[feats].to_numpy(np.float64) for pp, f in feat.items()}
    lab = {pp: gate.read(pp, lambda q_=rd / "data" / world / "labels" / f"{pp}.parquet": read_columns(q_, ["row_id", "a", "y"]),
                         expected_ids=ids[pp]) for pp in PARTS}
    A = {pp: lab[pp]["a"].to_numpy(np.int64) for pp in PARTS}
    Y = {pp: lab[pp]["y"].to_numpy(np.float64) for pp in PARTS}
    G = {}
    for pp in PARTS:
        nu = read_columns(rd / "nuisance" / world / "y" / f"{pp}.parquet", ["row_id", *[f"m_A{j}" for j in range(k)]])
        if not np.array_equal(nu["row_id"].to_numpy(np.int64), ids[pp]):
            raise AcceptanceError(f"公共预测与 {pp} 行序不一致")
        G[pp] = dr.gamma(nu[[f"m_A{j}" for j in range(k)]].to_numpy(np.float64), A[pp], Y[pp],
                         np.tile(e_vec, (A[pp].size, 1)))
    g_tr = dr.g_matrix(G["train"])
    cm = {}
    for pp in PARTS:
        cid, C, M = _read_costs(rd, scen, pp, k)
        if not np.array_equal(cid, ids[pp]):
            raise AcceptanceError(f"成本表与 {pp} 行序不一致")
        cm[pp] = (C, M)
    cmax = K.scenario_max_points(cfg, scen)
    Bp = {pp: K.budget_points(K.bmax(*cm[pp]), q) for pp in PARTS}
    b_n = Bp["train"] / len(ids["train"]) / cmax
    Cn_tr = cm["train"][0] / cmax
    init = NN.load_init(rd / "shared_init.pt")
    epochs = mcfg["neural_finetune_epochs"]
    grid = list(itertools.product(cfg.raw["training"]["d1"]["temperature"], cfg.raw["training"]["d1"]["alpha"]))
    if len(grid) > cfg.raw["selection"]["max_configs_per_route"]:
        raise AcceptanceError("D1 搜索超过每路线至多四组")

    # 同权重同输入：两分支前向相同；决策损失单独回传有有限非零梯度
    t0 = time.perf_counter()
    nb = min(len(ids["train"]), ncfg["batch_size"])
    idx0 = NN.batch_order(len(ids["train"]), ncfg["batch_size"], seed, init["pretrain_epochs"])[0][:nb]
    fw, gn = {}, {}
    for br, imp in BRANCHES.items():
        mdl = NN.model_from_init(init)
        s0 = IM.prob_diff(mdl(NN.apply_std(init["std"], X["train"][idx0])))
        out = IM.budget_layer(s0, torch.as_tensor(Cn_tr[idx0]), torch.as_tensor(np.array(cm["train"][1][idx0])),
                              b_n * len(idx0), grid[0][0], implicit=imp)
        ld = IM.decision_loss(out["p"], torch.as_tensor(np.array(g_tr[idx0])))
        ld.backward()
        fw[br] = (out["p"].detach().numpy(), out["lam0"], float(ld.detach()), out["status"])
        gn[br] = float(np.sqrt(sum(float((q_.grad ** 2).sum()) for q_ in mdl.parameters())))
    a_, b_ = fw["D1-Implicit"], fw["D1-StopGrad"]
    same = bool(np.array_equal(a_[0], b_[0]) and a_[1] == b_[1] and a_[2] == b_[2])
    checks.append(ctx.check("M5.same_forward", "同权重同输入：两分支 p、λ、L_dec 逐位相同", {"same": same, "status": a_[3],
                                                                                    "lam0": a_[1]}, same, t0=t0))
    nz = all(np.isfinite(v) and v > 0 for v in gn.values())
    checks.append(ctx.check("M5.nonzero_grad", "非退化样本单独回传决策损失：两分支梯度有限且非零",
                            {k_: round(v, 8) for k_, v in gn.items()}, nz and a_[3] == "active", t0=t0))

    # α=0 对账：与同初始化、同步数、同批序的 B4-Neural 一致
    t0 = time.perf_counter()
    b4n, _ = NN.finetune(init, X["train"], A["train"], Y["train"], cfg=ncfg, seed=seed, epochs=epochs)
    a0 = IM.train_d1(init, X["train"], A["train"], Y["train"], g_tr, Cn_tr, cm["train"][1], b_n=b_n, T=grid[0][0],
                     alpha=0.0, implicit=True, cfg=ncfg, seed=seed, epochs=epochs)
    gap0 = float(np.max(np.abs(NN.scores(b4n, init["std"], X["select"]) - NN.scores(a0["model"], init["std"], X["select"]))))
    checks.append(ctx.check("M5.alpha0", "α=0 复现同初始化同训练步数的 B4-Neural（Select 评分最大绝对差 ≤1e-12）",
                            gap0, gap0 <= 1e-12, t0=t0))

    # ------------------------------------------------ 成对训练
    Cs, Ms = cm["select"]
    Gs = G["select"]
    rows = np.arange(len(ids["select"]))
    B_sel_n = Bp["select"] / cmax
    trace, configs, gaps, alloc_rows = [], {}, [], []
    rows_ok = sane = True
    t_train = time.perf_counter()
    for T, alpha in grid:
        name = f"T{T:g}_alpha{alpha:g}"
        per: dict[str, Any] = {}
        for br, imp in BRANCHES.items():
            t1 = time.perf_counter()
            res = IM.train_d1(init, X["train"], A["train"], Y["train"], g_tr, Cn_tr, cm["train"][1], b_n=b_n, T=T,
                              alpha=alpha, implicit=imp, cfg=ncfg, seed=seed, epochs=epochs)
            secs = time.perf_counter() - t1
            mp = rd / "models" / "d1" / br / f"{name}.pt"
            P1.save_model(mp, res["model"])
            outputs.append(mp)
            tr = pd.DataFrame(res["trace"])
            tr.insert(0, "branch", br)
            tr.insert(0, "config", name)
            trace.append(tr)
            s = NN.scores(res["model"], init["std"], X["select"])          # 原始 s，不复用 λ
            r = AL.allocate(s, Cs, Ms, Bp["select"], ids["select"])
            obj, cost = AL.recompute(r.actions, s, Cs, Ms)
            sane &= cost <= Bp["select"] and cost == r.cost
            hard = float(Gs[rows, r.actions].mean())
            Pf, lf = IM.soft_policy(s, Cs / cmax, Ms, B_sel_n, T)
            Pb, lb = IM.soft_policy(s, Cs / cmax, Ms, B_sel_n, T, batch=ncfg["batch_size"])
            rows_ok &= bool(np.allclose(Pf.sum(1), 1) and (Pf[~Ms] == 0).all())
            soft_full, soft_batch = float((Pf * Gs).sum(1).mean()), float((Pb * Gs).sum(1).mean())
            act = tr["status"] == "active"
            lam = tr.loc[act, "lam0"]
            per[br] = {"select_dr": hard, "select_spend": int(cost), "train_seconds": round(secs, 2),
                       "activation_rate": float(act.mean()),
                       "lambda_q": [float(x) for x in np.quantile(lam, [0.1, 0.5, 0.9])] if act.any() else None,
                       "D_median": float(tr.loc[act, "D"].median()) if act.any() else None,
                       "grad_norm_median": float(tr["grad_norm"].median()),
                       "max_residual_ratio": float((tr.loc[act, "residual"].abs() / tr.loc[act, "B"].clip(lower=1)).max())
                       if act.any() else 0.0,
                       "action_share": (np.bincount(r.actions, minlength=k) / rows.size).tolist(),
                       "single_paid_arm": BL.single_paid_arm(r.actions), "allocator": r.summary(), "model": mp.name}
            gaps.append({"config": name, "branch": br, "T": T, "alpha": alpha, "hard_dr": hard, "soft_dr_full": soft_full,
                         "soft_dr_batched": soft_batch, "soft_minus_hard_per_1000": 1000 * (soft_full - hard),
                         "batched_minus_full_per_1000": 1000 * (soft_batch - soft_full),
                         "soft_spend_full": float((Pf * Cs).sum()), "budget": Bp["select"], "lambda_full": lf[0],
                         "lambda_batched_median": float(np.median(lb)), "hard_spend": int(cost),
                         "repair_rate": r.repair_rate, "activation_rate": per[br]["activation_rate"]})
            alloc_rows.append(pd.DataFrame({"row_id": ids["select"], "config": name, "branch": br, "budget": Bp["select"],
                                            "action": r.actions, "cost": Cs[rows, r.actions]}))
            per[br]["_actions"] = r.actions
        ai, as_ = per["D1-Implicit"].pop("_actions"), per["D1-StopGrad"].pop("_actions")
        configs[name] = {"T": T, "alpha": alpha, "branches": per,
                         "pair_mean_dr": 0.5 * (per["D1-Implicit"]["select_dr"] + per["D1-StopGrad"]["select_dr"]),
                         "pair_mean_spend": 0.5 * (per["D1-Implicit"]["select_spend"] + per["D1-StopGrad"]["select_spend"]),
                         "implicit_minus_stopgrad_per_1000": 1000 * float((Gs[rows, ai] - Gs[rows, as_]).mean()),
                         "list_differs_share": float((ai != as_).mean())}
    train_s = time.perf_counter() - t_train
    order = sorted(configs, key=lambda c: (-configs[c]["pair_mean_dr"], configs[c]["pair_mean_spend"], c))
    best = order[0]

    # 对照（诊断，Select 不是独立证据）
    m3 = load_json(rd / "m3_summary.json")
    p1 = load_json(rd / "p1_policy.json")
    alloc = pd.concat(alloc_rows, ignore_index=True)
    d1a = alloc[(alloc.config == best) & (alloc.branch == "D1-Implicit")].set_index("row_id").loc[ids["select"], "action"].to_numpy()
    b4a = _list_from(rd, "allocation.parquet", ids["select"], method=m3["B4"], variant="full", q_pct=q)
    p1a = _list_from(rd, "allocation_p1.parquet", ids["select"], config=p1["selected"])
    diffs = {"D1-B4": 1000 * float((Gs[rows, d1a] - Gs[rows, b4a]).mean()),
             "D1-StopGrad": configs[best]["implicit_minus_stopgrad_per_1000"],
             "D1-P1": 1000 * float((Gs[rows, d1a] - Gs[rows, p1a]).mean())}

    trace_df = pd.concat(trace, ignore_index=True)
    p = rd / "solver_trace.csv"
    atomic_write_bytes(p, trace_df.to_csv(index=False).encode())
    outputs.append(p)
    act = trace_df[trace_df["status"] == "active"]
    resid = float((act["residual"].abs() / act["B"].clip(lower=1)).max()) if len(act) else 0.0
    checks.append(ctx.check("M5.residual", "所有活跃批的预算残差 ≤1e-6×max(1,B)；求根失败与空行会明确报错",
                            {"active_batches": int(len(act)), "max_residual_ratio": resid}, resid <= 1e-6, evidence=p))
    rate = float((trace_df["status"] == "active").mean())
    checks.append(ctx.check("M5.activation", "记录约束激活率、λ 分位、D、梯度范数（激活过低则注明无法辨别机制）",
                            {"activation_rate": round(rate, 4), "status_counts": trace_df["status"].value_counts().to_dict()},
                            True, evidence=p))
    checks.append(ctx.check("M5.rows", "推理软策略概率行和为 1、禁用处为 0", rows_ok, rows_ok))
    p = rd / "soft_hard_gap.csv"
    atomic_write_bytes(p, pd.DataFrame(gaps).to_csv(index=False).encode())
    outputs.append(p)
    checks.append(ctx.check("M5.soft_hard", "软硬价值差、修复率与“训练批大小 vs 整批”推理差异已记录",
                            pd.DataFrame(gaps).set_index(["config", "branch"])[["soft_minus_hard_per_1000",
                                                                                 "batched_minus_full_per_1000"]]
                            .round(3).reset_index().to_dict("records")[:4], True, evidence=p))
    p = rd / "allocation_d1.parquet"
    outputs.append(write_parquet(p, alloc))
    over = int((alloc.groupby(["config", "branch"]).agg(c=("cost", "sum"), b=("budget", "first")).eval("c > b")).sum())
    checks.append(ctx.check("M5.budget", "D1 两分支名单：推理传原始 s 交 M3 分配器（不复用 λ），超支 0、逐行重算一致",
                            {"overspend_lists": over, "recompute_ok": sane}, over == 0 and sane, evidence=p))
    mp_doc = {"label": ctx.identity["labels"]["data"], "world": world, "scenario": scen, "q_pct": q, "seed": seed,
              "budget_select": Bp["select"], "b_n": b_n, "cost_normalizer": cmax,
              "locked": {"init": "shared_init.pt", "batch_order": "NN.batch_order(seed, epoch)", "epochs": epochs,
                         "learning_rate": ncfg["learning_rate"], "seed": seed},
              "configs": configs, "ranking": order, "selected": best,
              "selection_rule": "两分支 Select 硬 DR 均值最大（成对选参）；平局取更低平均消耗，再取名称序",
              "select_diffs_per_1000": diffs, "b4": m3["B4"], "p1": p1["selected"], "train_seconds_total": round(train_s, 2),
              "note": "Select 只用于选参与诊断；机制证据以 M7 的 D1−StopGrad 预登记比较为准；D1 与 P1 目标与解码不同"}
    p = rd / "mechanism_pairs.json"
    atomic_write_json(p, mp_doc)
    outputs.append(p)
    checks.append(ctx.check("M5.selection", f"{len(grid)} 组（≤4）(T, α) 两分支成对训练，按两分支 Select 硬 DR 均值选参",
                            {"selected": best, "pair_mean_dr": {c: round(v["pair_mean_dr"], 5) for c, v in configs.items()}},
                            configs[best]["pair_mean_dr"] == max(v["pair_mean_dr"] for v in configs.values()), evidence=p))
    log = rd / "access" / "M5.jsonl"
    parts_read = sorted({r_.split('"partition": "')[1].split('"')[0] for r_ in log.read_text().splitlines()})
    outputs.append(log)
    checks.append(ctx.check("M5.test_untouched", "只读 Train / Select 标签与 M2 公共预测；Test 与真值从不打开",
                            parts_read, set(parts_read) <= set(PARTS), evidence=log))
    exc = []
    if rate < LOW_ACTIVATION:
        exc.append(f"约束激活率 {rate:.3f} 过低：无法辨别隐式梯度机制，只补预设紧预算诊断")
    for c, v in configs.items():
        for br, x in v["branches"].items():
            if x["single_paid_arm"]:
                exc.append(f"{c}/{br}：只用了一个付费臂（SINGLE_PAID_ARM）")
    return StageResult(checks, outputs,
                       research_status=(f"Select 诊断（非证据）：D1−B4 {diffs['D1-B4']:+.2f}、D1−StopGrad {diffs['D1-StopGrad']:+.2f}、"
                                        f"D1−P1 {diffs['D1-P1']:+.2f}（每千人）"),
                       summary=f"选 {best}；激活率 {rate:.3f}；训练 {train_s:.1f}s", exceptions=exc)
