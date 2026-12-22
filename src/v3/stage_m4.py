"""M4 · P1 直接策略学习（主场景：主成本情景 × 主预算 × 主种子 × 主世界）。

从 M3 的共享起点复制、重置优化器、按相同批序训练；搜索 T × η（至多四组），Select 上以硬名单 DR 选参（平局同 M3）。
每组另报：原生 argmax（不管预算）的消耗与价值、只修复超支后的价值与名单变化、交 M3 分配器后的价值与名单变化。
产出：p1_trace.csv、p1_policy.json、p1_repair.csv、allocation_p1.parquet、models/p1/*.pt。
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
from src.v3 import neural as NN
from src.v3.access import LabelGate
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError
from src.v3.run import RunContext, StageResult, atomic_write_bytes, atomic_write_json, load_json
from src.v3.stage_m1 import write_parquet
from src.v3.stage_m3 import _read_costs

PARTS = ("train", "select")


def run_m4(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    k, feats, seed = cfg.n_actions, cfg.raw["features"], cfg.primary_seed
    mcfg = cfg.mode_cfg(ctx.mode)
    world = "REAL" if cfg.dataset == "hillstrom" else cfg.raw["simulation"]["primary_world"]
    scen, q = cfg.raw["costs"]["primary"], cfg.raw["budget"]["q_primary_pct"]
    amap = load_json(rd / "action_map.json")
    e_vec = np.array([float(Fraction(p)) for p in amap["propensity_by_world"][world]])
    gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M4", log_path=rd / "access" / "M4.jsonl")
    checks, outputs = [], []

    feat = {p: read_columns(rd / "data" / "features" / f"{p}.parquet", ["row_id", *feats]) for p in PARTS}
    ids = {p: f["row_id"].to_numpy(np.int64) for p, f in feat.items()}
    X = {p: f[feats].to_numpy(np.float64) for p, f in feat.items()}
    lab = {p: gate.read(p, lambda q_=rd / "data" / world / "labels" / f"{p}.parquet": read_columns(q_, ["row_id", "a", "y"]),
                        expected_ids=ids[p]) for p in PARTS}
    G = {}
    for p in PARTS:
        nu = read_columns(rd / "nuisance" / world / "y" / f"{p}.parquet", ["row_id", *[f"m_A{j}" for j in range(k)]])
        if not np.array_equal(nu["row_id"].to_numpy(np.int64), ids[p]):
            raise AcceptanceError(f"公共预测与 {p} 行序不一致")
        a = lab[p]["a"].to_numpy(np.int64)
        G[p] = dr.gamma(nu[[f"m_A{j}" for j in range(k)]].to_numpy(np.float64), a, lab[p]["y"].to_numpy(np.float64),
                        np.tile(e_vec, (a.size, 1)))
    g_tr = dr.g_matrix(G["train"])                         # Train OOF 伪结果，只作训练目标
    cm = {}
    for p in PARTS:
        cid, C, M = _read_costs(rd, scen, p, k)
        if not np.array_equal(cid, ids[p]):
            raise AcceptanceError(f"成本表与 {p} 行序不一致")
        cm[p] = (C, M)
    cmax = K.scenario_max_points(cfg, scen)
    B = {p: K.budget_points(K.bmax(*cm[p]), q) for p in PARTS}
    b_n = B["train"] / len(ids["train"]) / cmax
    init = NN.load_init(rd / "shared_init.pt")
    ncfg = cfg.raw["training"]["neural"]
    epochs = mcfg["neural_finetune_epochs"]
    grid = list(itertools.product(cfg.raw["training"]["p1"]["temperature"], cfg.raw["training"]["p1"]["eta"]))
    if len(grid) > cfg.raw["selection"]["max_configs_per_route"]:
        raise AcceptanceError("P1 搜索超过每路线至多四组")

    Cs, Ms = cm["select"]
    Gs = G["select"]
    rows_s = np.arange(len(ids["select"]))
    trace, configs, repair_rows, alloc_rows = [], {}, [], []
    prob_ok = reload_ok = deploy_ok = sane = True
    t_train = time.perf_counter()
    for T, eta in grid:
        name = f"T{T:g}_eta{eta:g}"
        t0 = time.perf_counter()
        res = P1.train_p1(init, X["train"], g_tr, cm["train"][0] / cmax, cm["train"][1], b_n=b_n, T=T, eta=eta,
                          cfg=ncfg, seed=seed, epochs=epochs)
        train_s = time.perf_counter() - t0
        for r in res["trace"]:
            trace.append({"config": name, "T": T, "eta": eta, **r})
        mp = rd / "models" / "p1" / f"{name}.pt"
        P1.save_model(mp, res["model"])
        outputs.append(mp)
        z = P1.logits(res["model"], init["std"], X["select"])
        s = z - z[:, [0]]
        deploy_ok &= bool(np.allclose(s, P1.preference_scores(res["model"], init["std"], X["select"])))
        with torch.no_grad():
            p = P1.masked_softmax(torch.as_tensor(z), torch.as_tensor(np.array(Ms)), T).numpy()
        prob_ok &= bool(np.allclose(p.sum(1), 1) and (p[~Ms] == 0).all())
        ent = float(-(p * np.log(np.clip(p, 1e-300, None))).sum(1).mean())
        native = P1.native_argmax(s, Ms)
        rep = AL.repair_overspend(s, Cs, Ms, B["select"], ids["select"], native)
        r = AL.allocate(s, Cs, Ms, B["select"], ids["select"])
        obj, cost = AL.recompute(r.actions, s, Cs, Ms)
        sane &= cost <= B["select"] and cost == r.cost
        again = AL.allocate(P1.preference_scores(P1.load_model(mp, init), init["std"], X["select"]), Cs, Ms,
                            B["select"], ids["select"])
        reload_ok &= bool(np.array_equal(again.actions, r.actions))
        val = {nm: float(Gs[rows_s, act].mean()) for nm, act in (("native", native), ("repair", rep), ("alloc", r.actions))}
        spend = {nm: int(Cs[rows_s, act].sum()) for nm, act in (("native", native), ("repair", rep), ("alloc", r.actions))}
        last = [t for t in res["trace"] if t["epoch"] == max(x["epoch"] for x in res["trace"])]
        flips = int(np.sum(np.diff(np.sign([t["E"] for t in last])) != 0))
        share = np.bincount(r.actions, minlength=k) / rows_s.size
        configs[name] = {"T": T, "eta": eta, "select_dr": val["alloc"], "select_spend": spend["alloc"],
                         "nu_final": res["nu"], "train_seconds": round(train_s, 2), "select_entropy": ent,
                         "action_share": share.tolist(), "single_paid_arm": BL.single_paid_arm(r.actions),
                         "last_epoch_E_sign_flips": flips,
                         "collapse": bool(share.max() > 0.99 or ent < 1e-3),
                         "allocator": r.summary(), "model": mp.name}
        repair_rows.append({"config": name, "budget": B["select"], "native_spend": spend["native"],
                            "native_overspend_ratio": spend["native"] / B["select"] - 1, "native_dr": val["native"],
                            "repair_spend": spend["repair"], "repair_dr": val["repair"],
                            "repair_changed_vs_native": float((rep != native).mean()),
                            "alloc_spend": spend["alloc"], "alloc_dr": val["alloc"],
                            "alloc_changed_vs_repair": float((r.actions != rep).mean()),
                            "alloc_minus_repair_per_1000": 1000 * (val["alloc"] - val["repair"])})
        alloc_rows.append(pd.DataFrame({"row_id": ids["select"], "config": name, "action": r.actions,
                                        "cost": Cs[rows_s, r.actions], "score": s[rows_s, r.actions]}))
    train_s = time.perf_counter() - t_train
    order = sorted(configs, key=lambda c: (-configs[c]["select_dr"], configs[c]["select_spend"], c))
    best = order[0]

    # B4 对照（诊断，Select 不是独立证据）
    m3 = load_json(rd / "m3_summary.json")
    al3 = read_columns(rd / "allocation.parquet", ["row_id", "method", "variant", "q_pct", "action"])
    b4a = al3[(al3.method == m3["B4"]) & (al3.variant == "full") & (al3.q_pct == q)].set_index("row_id").loc[ids["select"],
                                                                                                         "action"].to_numpy()
    p1a = alloc_rows[[n for n in configs].index(best)]["action"].to_numpy()
    p1_b4 = 1000 * float((Gs[rows_s, p1a] - Gs[rows_s, b4a]).mean())

    p = rd / "p1_trace.csv"
    tr = pd.DataFrame(trace)
    atomic_write_bytes(p, tr.to_csv(index=False).encode())
    outputs.append(p)
    finite = bool(np.isfinite(tr[["loss", "E", "value", "grad_norm"]].to_numpy()).all())
    checks.append(ctx.check("M4.trace", "每批先下降网络损失、再用本次前向脱离计算图的超支更新 ν；ν≥0；损失与梯度有限",
                            {"rows": len(tr), "nu_min": float(tr["nu_after"].min()), "finite": finite,
                             "nu_final": {c: round(v["nu_final"], 4) for c, v in configs.items()}},
                            finite and (tr["nu_after"] >= 0).all(), evidence=p))
    t0 = time.perf_counter()
    # 掩码概率：真实掩码 + 人造掩码（随机禁用非参照动作）
    rng = np.random.default_rng(seed)
    fake = np.ones((200, k), bool)
    fake[:, 1:] = rng.random((200, k - 1)) > 0.4
    with torch.no_grad():
        pf = P1.masked_softmax(torch.as_tensor(rng.normal(size=(200, k))), torch.as_tensor(fake), 0.5).numpy()
    prob_ok &= bool(np.allclose(pf.sum(1), 1) and (pf[~fake] == 0).all())
    checks.append(ctx.check("M4.probabilities", "概率行和为 1、禁用处为 0（真实掩码与人造掩码）", prob_ok, prob_ok, t0=t0))
    # 乘子单调性：固定网络与初始 ν
    t0 = time.perf_counter()
    m0 = NN.model_from_init(init)
    n_b = min(len(ids["train"]), ncfg["batch_size"])
    with torch.no_grad():
        pb = P1.masked_softmax(m0(NN.apply_std(init["std"], X["train"][:n_b])), torch.as_tensor(np.array(cm["train"][1][:n_b])), grid[0][0])
    gb, Cb = torch.as_tensor(np.array(g_tr[:n_b])), torch.as_tensor(cm["train"][0][:n_b] / cmax)
    E_tight = float(P1.p1_loss(pb, gb, Cb, 0.0, 0.5)[1])
    nus = [P1.nu_update(0.5, float(P1.p1_loss(pb, gb, Cb, bb, 0.5)[1]), grid[0][1]) for bb in (0.0, b_n, 2 * b_n, 1.0)]
    mono = E_tight > 0 and nus[0] > 0.5 and all(x >= y for x, y in zip(nus, nus[1:])) and min(nus) >= 0
    checks.append(ctx.check("M4.multiplier", "固定网络与初始 ν：正超支使 ν 上升；放宽预算的一步更新不更大；ν≥0",
                            {"E_at_b0": round(E_tight, 5), "nu_after": [round(v, 6) for v in nus]}, mono, t0=t0))
    checks.append(ctx.check("M4.deploy", "部署分 = z − z_参照 交 M3 分配器，不扣 νC；保存与重载后硬名单一致",
                            {"deploy_rule": deploy_ok, "reload_identical": reload_ok}, deploy_ok and reload_ok, t0=t0))
    p = rd / "p1_repair.csv"
    rp = pd.DataFrame(repair_rows)
    atomic_write_bytes(p, rp.to_csv(index=False).encode())
    outputs.append(p)
    rep_ok = bool((rp["repair_spend"] <= rp["budget"]).all() and (rp["alloc_spend"] <= rp["budget"]).all() and sane)
    checks.append(ctx.check("M4.repair", "原生 argmax 的超支、只修复超支（只降档）与分配器的价值和名单变化均已报告；后两者不超支",
                            rp.set_index("config")[["native_overspend_ratio", "repair_dr", "alloc_dr"]].round(4).to_dict("index"),
                            rep_ok, t0=t0, evidence=p))
    p = rd / "allocation_p1.parquet"
    outputs.append(write_parquet(p, pd.concat(alloc_rows, ignore_index=True)))
    pol = {"label": ctx.identity["labels"]["data"], "world": world, "scenario": scen, "q_pct": q, "seed": seed,
           "budget_select": B["select"], "budget_train": B["train"], "b_n": b_n, "cost_normalizer": cmax,
           "epochs": {"start": init["pretrain_epochs"], "n": epochs}, "configs": configs, "selected": best,
           "selection_rule": "Select 硬名单 DR 最大；平局取更低消耗，再取名称序", "ranking": order,
           "deploy": "z − z_参照 交 M3 分配器；不扣 νC；logit 不是访问率",
           "p1_minus_b4_select_per_1000": p1_b4, "b4": m3["B4"], "train_seconds_total": round(train_s, 2),
           "note": "Select 只用于选参与诊断，不是独立证据；P1 与 D1 目标与解码不同，差异不能全部归因于隐式微分"}
    p = rd / "p1_policy.json"
    atomic_write_json(p, pol)
    outputs.append(p)
    checks.append(ctx.check("M4.selection", f"{len(grid)} 组（≤4）T × η 全部训练，Select 硬 DR 选参",
                            {"selected": best, "select_dr": {c: round(v["select_dr"], 5) for c, v in configs.items()}},
                            configs[best]["select_dr"] == max(v["select_dr"] for v in configs.values()), evidence=p))
    log = rd / "access" / "M4.jsonl"
    parts_read = sorted({r.split('"partition": "')[1].split('"')[0] for r in log.read_text().splitlines()})
    outputs.append(log)
    checks.append(ctx.check("M4.test_untouched", "只读 Train / Select 标签与 M2 公共预测；Test 与真值从不打开",
                            parts_read, set(parts_read) <= {"train", "select"}, evidence=log))
    exc = [f"{c}：Select 上动作塌缩（最大份额 {max(v['action_share']):.3f}）" for c, v in configs.items() if v["collapse"]]
    exc += [f"{c}：只用了一个付费臂（SINGLE_PAID_ARM）" for c, v in configs.items() if v["single_paid_arm"]]
    return StageResult(checks, outputs, research_status=f"P1({best}) − B4({m3['B4']}) 在 Select 上 {p1_b4:+.2f}/千人（诊断，非证据）",
                       summary=f"P1 选 {best}，Select 硬 DR {configs[best]['select_dr']:.4f}", exceptions=exc)
