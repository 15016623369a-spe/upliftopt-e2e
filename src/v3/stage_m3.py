"""M3 · 离散分配器、简单策略和强基线 B4（主场景：主成本情景 × 主预算 × 主种子 × 主世界）。

- B4 候选：B4-Tree 概率头、B4-Tree DR 回归头、B4-Neural（共享起点 shared_init.pt，重置优化器后按相同批序微调）；
  Select 上以硬名单 DR 价值选 B4，平局依次取更低消耗与固定名称序；校准默认关闭（只登记原始候选）；
- 简单策略：A0 全不投、统一组合、Hillstrom 历史画像分群；
- 单动作限制：每个方法用自身分数在 A0 + Aj 掩码下、相同绝对 B 重解，Select 选最佳单动作版本；
- 精度：Select 上按行配对重抽样（每轮重算 Bmax、B 并重解名单），只用于规划；Select 不是独立证据；
- Hillstrom 训练集历史回放只作排错（分数解），单存 pilot_only.csv。
"""
from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from src.v3 import allocation as AL
from src.v3 import baselines as BL
from src.v3 import costs as K
from src.v3 import dr
from src.v3 import neural as NN
from src.v3 import pto
from src.v3.access import LabelGate
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError
from src.v3.run import (RunContext, StageResult, atomic_write_bytes, atomic_write_json, load_json, peak_rss_bytes,
                        sha256_file)
from src.v3.stage_m1 import VISIBLE, write_parquet

PILOT_SEEDS = [7, 19, 43, 71, 101, 127, 149, 181, 223, 251]
# AGENTS.md 3B：(归一化成本, 每人上限, 折算 q%, 历史诊断参考值/每千人)
PILOT_ROWS = [([0, 2, 1], 0.30, 15, 8.84), ([0, 2, 1], 0.60, 30, 15.54), ([0, 1, 2], 0.60, 30, 3.79)]
MDE_NOTE = "MDE≈2.802×配对差标准误（双侧 5%、80% 功效），仅用于规划"


def _read_costs(rd, scenario: str, part: str, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = read_columns(rd / "costs" / scenario / f"{part}.parquet",
                     ["row_id", *[f"c_A{j}" for j in range(k)], *[f"m_A{j}" for j in range(k)]])
    return (t["row_id"].to_numpy(np.int64), t[[f"c_A{j}" for j in range(k)]].to_numpy(np.int64),
            t[[f"m_A{j}" for j in range(k)]].to_numpy(bool))


def _copy_keys(ids: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """有放回重抽样：同一行的多个副本用副本序号区分，生成唯一且稳定的并列键。"""
    order = np.argsort(idx, kind="stable")
    srt = idx[order]
    first = np.r_[0, np.flatnonzero(np.diff(srt)) + 1]
    rank = np.arange(srt.size) - np.repeat(first, np.diff(np.r_[first, srt.size]))
    copy = np.empty_like(rank)
    copy[order] = rank
    return ids[idx] * 4096 + copy


def run_m3(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    k, feats, seed = cfg.n_actions, cfg.raw["features"], cfg.primary_seed
    mcfg = cfg.mode_cfg(ctx.mode)
    world = "REAL" if cfg.dataset == "hillstrom" else cfg.raw["simulation"]["primary_world"]
    scen, q = cfg.raw["costs"]["primary"], cfg.raw["budget"]["q_primary_pct"]
    qs = sorted({q, *cfg.raw["budget"]["q_sensitivity_pct"]})
    amap = load_json(rd / "action_map.json")
    e_vec = np.array([float(Fraction(p)) for p in amap["propensity_by_world"][world]])
    gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M3", log_path=rd / "access" / "M3.jsonl")
    checks, outputs, timing = [], [], {}
    t_all = time.perf_counter()

    # ------------------------------------------------ 输入
    feat = {p: read_columns(rd / "data" / "features" / f"{p}.parquet", ["row_id", *feats]) for p in VISIBLE}
    ids = {p: f["row_id"].to_numpy(np.int64) for p, f in feat.items()}
    X = {p: f[feats].to_numpy(np.float64) for p, f in feat.items()}
    lab = {p: gate.read(p, lambda q_=rd / "data" / world / "labels" / f"{p}.parquet": read_columns(q_, ["row_id", "a", "y"]),
                        expected_ids=ids[p]) for p in VISIBLE}
    A = {p: lab[p]["a"].to_numpy(np.int64) for p in VISIBLE}
    Y = {p: lab[p]["y"].to_numpy(np.float64) for p in VISIBLE}
    m = {}
    for p in ("train", "model_valid", "select"):
        nu = read_columns(rd / "nuisance" / world / "y" / f"{p}.parquet", ["row_id", *[f"m_A{j}" for j in range(k)]])
        if not np.array_equal(nu["row_id"].to_numpy(np.int64), ids[p]):
            raise AcceptanceError(f"公共结果模型预测与 {p} 特征行序不一致")
        m[p] = nu[[f"m_A{j}" for j in range(k)]].to_numpy(np.float64)
    G = {p: dr.gamma(m[p], A[p], Y[p], np.tile(e_vec, (len(A[p]), 1))) for p in m}

    # ------------------------------------------------ B4-Tree
    t0 = time.perf_counter()
    tp = dict(cfg.raw["training"]["pto"]["lgbm"])
    tp["max_rounds"] = min(tp["max_rounds"], mcfg["lgbm_max_rounds"])
    heads: dict[str, Any] = {}
    if "probability" in cfg.raw["training"]["pto"]["heads"]:
        heads["B4-Tree/probability"] = pto.fit_prob_head(X["train"], A["train"], Y["train"], X["model_valid"],
                                                         A["model_valid"], Y["model_valid"], k=k, params=tp, seed=seed,
                                                         smoothing=float(cfg.raw["crossfit"]["single_class_smoothing"]))
    if "dr_regression" in cfg.raw["training"]["pto"]["heads"]:
        heads["B4-Tree/dr_regression"] = pto.fit_dr_head(X["train"], dr.g_matrix(G["train"]), X["model_valid"],
                                                         dr.g_matrix(G["model_valid"]), k=k, params=tp, seed=seed)
    for name, h in heads.items():
        for j, s in enumerate(h.model_strings()):
            outputs.append(rd / "models" / "b4" / name.split("/")[1] / f"model_{j}.txt")
            atomic_write_bytes(outputs[-1], s.encode())
    timing["tree_fit_s"] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------ B4-Neural
    t0 = time.perf_counter()
    ncfg = cfg.raw["training"]["neural"]
    init = NN.pretrain(X["train"], A["train"], Y["train"], k=k, cfg=ncfg, seed=seed, epochs=mcfg["neural_pretrain_epochs"])
    p_init = rd / "shared_init.pt"
    NN.save_init(p_init, init)
    outputs.append(p_init)
    timing["neural_pretrain_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    reload = NN.load_init(p_init)
    same_init = np.array_equal(NN.scores(NN.model_from_init(init), init["std"], X["select"]),
                               NN.scores(NN.model_from_init(reload), reload["std"], X["select"]))
    neural, hist = NN.finetune(reload, X["train"], A["train"], Y["train"], cfg=ncfg, seed=seed,
                               epochs=mcfg["neural_finetune_epochs"])
    timing["neural_finetune_s"] = round(time.perf_counter() - t0, 2)
    import io

    import torch
    buf = io.BytesIO()
    torch.save(neural.state_dict(), buf)
    outputs.append(rd / "models" / "b4" / "neural_state.pt")
    atomic_write_bytes(outputs[-1], buf.getvalue())
    nn_ll = NN.factual_logloss(neural, init["std"], X["model_valid"], A["model_valid"], Y["model_valid"])
    checks.append(ctx.check("M3.shared_init", "共享起点落盘后重载评分逐位相同；B4-Neural 从起点重置优化器、按相同批序微调",
                            {"reload_identical": same_init, "pretrain_epochs": init["pretrain_epochs"],
                             "finetune_epochs": len(hist), "valid_factual_logloss": round(nn_ll, 5)},
                            same_init and len(hist) == mcfg["neural_finetune_epochs"], t0=t0, evidence=p_init))

    # ------------------------------------------------ 分配与评价（Select）
    sid, C, mask = _read_costs(rd, scen, "select", k)
    if not np.array_equal(sid, ids["select"]):
        raise AcceptanceError("成本表与 Select 行序不一致")
    bmax = K.bmax(C, mask)
    Bq = {qq: K.budget_points(bmax, qq) for qq in qs}
    B = Bq[q]
    Gs, ms, As, Ys = G["select"], m["select"], A["select"], Y["select"]
    Es = np.tile(e_vec, (len(As), 1))
    scores = {name: h.scores(X["select"]) for name, h in heads.items()}
    scores["B4-Neural"] = NN.scores(neural, init["std"], X["select"])
    scores["uniform"] = BL.uniform_scores(A["train"], Y["train"], k=k, n=len(As))
    if cfg.dataset == "hillstrom":
        fi = {f: i for i, f in enumerate(feats)}
        g_tr = BL.segment_groups(X["train"][:, fi["mens"]], X["train"][:, fi["womens"]])
        g_se = BL.segment_groups(X["select"][:, fi["mens"]], X["select"][:, fi["womens"]])
        scores["segment"] = BL.segment_scores(g_tr, A["train"], Y["train"], g_se, k=k)
    alloc_rows, diag, records = [], [], []
    sane = True

    def solve(method: str, variant: str, s: np.ndarray, msk: np.ndarray, qq: int) -> np.ndarray:
        nonlocal sane
        r = AL.allocate(s, C, msk, Bq[qq], ids["select"])
        if r.status != "FEASIBLE":
            raise AcceptanceError(f"{method}/{variant}/q{qq} 无可行解")
        obj, cost = AL.recompute(r.actions, s, C, msk)
        sane &= cost == r.cost and cost <= Bq[qq] and abs(obj - r.objective) <= 1e-7 * max(1, abs(obj))
        diag.append({"method": method, "variant": variant, "scenario": scen, "q_pct": qq, **r.summary()})
        alloc_rows.append(pd.DataFrame({"row_id": ids["select"], "method": method, "variant": variant, "scenario": scen,
                                        "q_pct": qq, "budget": Bq[qq], "action": r.actions,
                                        "cost": C[np.arange(len(As)), r.actions],
                                        "score": s[np.arange(len(As)), r.actions]}))
        return r.actions

    def evaluate(method: str, variant: str, act: np.ndarray, qq: int) -> dict[str, Any]:
        P = dr.onehot(act, k)
        est = dr.estimates(P, ms, As, Ys, Es)
        use = BL.arm_usage(act, C, k)
        rec = {"method": method, "variant": variant, "scenario": scen, "q_pct": qq, "budget": Bq[qq],
               "dr_value": est["dr"], "dm_value": est["dm"], "ipw_value": est["ipw"], "spend": use["spend"],
               "slack": Bq[qq] - use["spend"], "single_paid_arm": use["single_paid_arm"],
               **{f"n_A{j}": use["n"][j] for j in range(k)}, **{f"spend_A{j}": use["spend_by_arm"][j] for j in range(k)},
               "matches": dr.diagnostics(P, As, Ys, Es)["matches"]}
        records.append(rec)
        return rec

    t0 = time.perf_counter()
    full = mask
    acts = {"A0_none": np.zeros(len(As), np.int64)}
    alloc_rows.append(pd.DataFrame({"row_id": ids["select"], "method": "A0_none", "variant": "full", "scenario": scen,
                                    "q_pct": q, "budget": B, "action": acts["A0_none"], "cost": 0, "score": 0.0}))
    evaluate("A0_none", "full", acts["A0_none"], q)
    for name, s in scores.items():
        acts[name] = solve(name, "full", s, full, q)
        evaluate(name, "full", acts[name], q)
    # B4 选择：硬 DR 最大，平局取更低消耗，再取固定名称序
    cands = sorted(heads) + ["B4-Neural"]
    rec_by = {r["method"]: r for r in records if r["variant"] == "full"}
    order = sorted(cands, key=lambda c: (-rec_by[c]["dr_value"], rec_by[c]["spend"], c))
    b4 = order[0]
    tree_best = sorted(heads, key=lambda c: (-rec_by[c]["dr_value"], rec_by[c]["spend"], c))[0]
    sel_rows = [{"candidate": c, "family": "Neural" if c == "B4-Neural" else "Tree", "dr_value": rec_by[c]["dr_value"],
                 "dm_value": rec_by[c]["dm_value"], "spend": rec_by[c]["spend"], "budget": B,
                 "valid_metric": (heads[c].info["valid_metric"] if c in heads else nn_ll),
                 "valid_metric_name": (heads[c].info["metric"] if c in heads else "factual_logloss"),
                 "calibration": "none（配置关闭，未登记校准候选）", "rank": order.index(c) + 1, "selected": c == b4,
                 "tree_member_selected": c == tree_best} for c in cands]
    p = rd / "b4_selection.csv"
    atomic_write_bytes(p, pd.DataFrame(sel_rows).to_csv(index=False).encode())
    outputs.append(p)
    checks.append(ctx.check("M3.b4_selected", "B4 = Select 上硬名单 DR 最大者（平局：更低消耗 → 名称序）；B4-Tree 取树头中最佳",
                            {"B4": b4, "B4-Tree": tree_best, "dr": {c: round(rec_by[c]["dr_value"], 5) for c in cands}},
                            rec_by[b4]["dr_value"] == max(rec_by[c]["dr_value"] for c in cands), t0=t0, evidence=p))

    # 单动作限制：相同绝对 B
    t0 = time.perf_counter()
    single_best: dict[str, tuple[str, np.ndarray]] = {}
    pool = {"B4": scores[b4], "B4-Tree": scores[tree_best], "B4-Neural": scores["B4-Neural"], "uniform": scores["uniform"]}
    if "segment" in scores:
        pool["segment"] = scores["segment"]
    same_B = True
    for name, s in pool.items():
        best = None
        for j in range(1, k):
            var = f"A0+A{j}"
            msk = BL.restrict(full, [0, j])
            a_r = solve(name, var, s, msk, q)
            rr = evaluate(name, var, a_r, q)
            same_B &= rr["budget"] == B
            if best is None or rr["dr_value"] > best[2] or (rr["dr_value"] == best[2] and rr["spend"] < best[3]):
                best = (var, a_r, rr["dr_value"], rr["spend"])
        single_best[name] = (best[0], best[1])
    checks.append(ctx.check("M3.single_action", "单动作版本用同一分数、相同绝对 B 重解，Select 选最佳单动作版本",
                            {n: v[0] for n, v in single_best.items()} | {"same_absolute_B": same_B}, same_B, t0=t0))
    timing["allocation_eval_s"] = round(time.perf_counter() - t0, 2)

    # 预算前沿
    for c in cands:
        for qq in qs:
            if qq == q:
                continue
            evaluate(c, "full", solve(c, "full", scores[c], full, qq), qq)

    # 切换表：B4 vs B4 最佳单动作
    t0 = time.perf_counter()
    b4_single = single_best["B4"][1]
    sw = BL.switch_table(b4_single, acts[b4], C, Gs, k=k)
    total = 1000 * (Gs[np.arange(len(As)), acts[b4]] - Gs[np.arange(len(As)), b4_single]).mean()
    p = rd / "switch_b4_vs_single.csv"
    atomic_write_bytes(p, sw.to_csv(index=False).encode())
    outputs.append(p)
    ok = abs(sw["value_per_1000"].sum() - total) < 1e-9 and (sw.loc[sw["from"] == sw["to"], "value_per_1000"] == 0).all()
    checks.append(ctx.check("M3.switch_table", "旧（B4 最佳单动作）→新（B4）切换表：对角线贡献 0，各格加总等于总体差",
                            {"total_per_1000": round(total, 4), "sum_cells": round(float(sw["value_per_1000"].sum()), 4)},
                            ok, t0=t0, evidence=p))

    # 精度（规划用）：配对重抽样，每轮重算 Bmax、B 并重解
    t0 = time.perf_counter()
    reps = int(mcfg["planning_reps"])
    rng = np.random.default_rng(np.random.SeedSequence((seed, 5001)))
    pol = {"B4": (scores[b4], full), "B4_single": (scores[b4], BL.restrict(full, [0, int(single_best["B4"][0][-1])])),
           "uniform": (scores["uniform"], full)}
    pairs = [("B4", "B4_single"), ("B4", "uniform"), ("B4", "A0_none")]
    draws = {f"{a}-{b}": [] for a, b in pairs}
    n = len(As)
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        keys = _copy_keys(ids["select"], idx)
        Cb, Mb, Gb = C[idx], full[idx], Gs[idx]
        Bb = K.budget_points(K.bmax(Cb, Mb), q)
        val = {"A0_none": Gb[:, 0].mean()}
        for name, (s, msk) in pol.items():
            r = AL.allocate(s[idx], Cb, msk[idx], Bb, keys)
            val[name] = Gb[np.arange(n), r.actions].mean()
        for a, b in pairs:
            draws[f"{a}-{b}"].append(1000 * (val[a] - val[b]))
    point = {"B4-B4_single": 1000 * (Gs[np.arange(n), acts[b4]] - Gs[np.arange(n), b4_single]).mean(),
             "B4-uniform": 1000 * (Gs[np.arange(n), acts[b4]] - Gs[np.arange(n), acts["uniform"]]).mean(),
             "B4-A0_none": 1000 * (Gs[np.arange(n), acts[b4]] - Gs[:, 0]).mean()}
    precision = {kk: {"point_per_1000": point[kk], "se_per_1000": float(np.std(v, ddof=1)),
                      "mde_per_1000": float(2.802 * np.std(v, ddof=1)), "reps": reps} for kk, v in draws.items()}
    timing["planning_bootstrap_s"] = round(time.perf_counter() - t0, 2)
    checks.append(ctx.check("M3.precision", f"Select 配对重抽样 {reps} 次（每轮重算 B 并重解）得到标准误；{MDE_NOTE}",
                            {kk: round(v["se_per_1000"], 3) for kk, v in precision.items()},
                            all(np.isfinite(v["se_per_1000"]) for v in precision.values()), t0=t0))

    # 写名单、基线表、使用表、前沿
    p = rd / "allocation.parquet"
    allocs = pd.concat(alloc_rows, ignore_index=True)
    outputs.append(write_parquet(p, allocs))
    dup_ok = all(g["row_id"].is_unique for _, g in allocs.groupby(["method", "variant", "scenario", "q_pct"]))
    over = int((allocs.groupby(["method", "variant", "scenario", "q_pct"]).agg(c=("cost", "sum"), b=("budget", "first"))
                .eval("c > b")).sum())
    illegal = int(((allocs["action"] < 0) | (allocs["action"] >= k)).sum())
    checks.append(ctx.check("M3.budget", "全部名单：超支 0、重复 0、非法动作 0；逐行重算动作、消耗与分数一致",
                            {"overspend": over, "duplicates_ok": dup_ok, "illegal": illegal, "recompute_ok": sane,
                             "lists": int(allocs.groupby(["method", "variant", "q_pct"]).ngroups)},
                            over == 0 and dup_ok and illegal == 0 and sane, t0=t0, evidence=p))
    base = pd.DataFrame(records)
    a0 = base[(base.method == "A0_none")]["dr_value"].iloc[0]
    uni = base[(base.method == "uniform") & (base.variant == "full") & (base.q_pct == q)]["dr_value"].iloc[0]
    b4s = base[(base.method == "B4") & (base.variant == single_best["B4"][0])]["dr_value"].iloc[0]
    base["diff_vs_A0_per_1000"] = 1000 * (base["dr_value"] - a0)
    base["diff_vs_uniform_per_1000"] = 1000 * (base["dr_value"] - uni)
    base["diff_vs_B4_best_single_per_1000"] = 1000 * (base["dr_value"] - b4s)
    base["label"] = ctx.identity["labels"]["data"]
    p = rd / "baselines.csv"
    atomic_write_bytes(p, base.to_csv(index=False).encode())
    outputs.append(p)
    p2 = rd / "arm_usage.csv"
    atomic_write_bytes(p2, base[["method", "variant", "scenario", "q_pct", "budget", "spend", "slack", "single_paid_arm",
                                 *[f"n_A{j}" for j in range(k)], *[f"spend_A{j}" for j in range(k)]]]
                       .to_csv(index=False).encode())
    outputs.append(p2)
    fr = base[(base.variant == "full") & base.method.isin(cands)][["method", "q_pct", "budget", "spend", "dr_value"]]
    p3 = rd / "b4_frontier.csv"
    atomic_write_bytes(p3, fr.sort_values(["method", "q_pct"]).to_csv(index=False).encode())
    outputs.append(p3)

    # 分配器证书与小例对账（≥40 组）
    t0 = time.perf_counter()
    rng2 = np.random.default_rng(31)
    chain_ok, n_small = True, 0
    for t in range(48):
        nn_, kk = int(rng2.integers(1, 6)), int(rng2.integers(2, 5))
        s = rng2.integers(-3, 8, (nn_, kk)).astype(float) if t % 2 else rng2.normal(size=(nn_, kk))
        Cs = rng2.integers(0, 5, (nn_, kk))
        Cs[:, 0] = 0
        Ms = np.ones((nn_, kk), bool)
        if t % 3 == 0:
            Ms[:, 1:] = rng2.random((nn_, kk - 1)) > 0.3
        cap = int(np.where(Ms, Cs, 0).max(1).sum())
        Bs = [0, cap, cap // 2, int(rng2.integers(0, cap + 1))][t % 4]
        r = AL.allocate(s, Cs, Ms, Bs, np.arange(nn_))
        en, mi, lp = AL.solve_enumerate(s, Cs, Ms, Bs)[0], AL.solve_milp(s, Cs, Ms, Bs)[0], AL.solve_lp(s, Cs, Ms, Bs)
        chain_ok &= r.objective <= en + 1e-9 and abs(en - mi) <= 1e-7 and mi <= lp + 1e-7 and lp <= r.upper + 1e-7
        n_small += 1
    hand = AL.allocate(np.array([[0, 6, 7], [0, 5, 9]], float), np.array([[0, 1, 2], [0, 1, 2]]), np.ones((2, 3), bool), 2,
                       np.array([1, 2]))
    gaps = [d["rel_gap"] for d in diag]
    p = rd / "solver_diagnostics.json"
    atomic_write_json(p, {"allocations": diag, "small_instances": {"n": n_small, "chain_holds": chain_ok,
                                                                 "chain": "可行值 ≤ 穷举 = MILP ≤ LP 上界 ≤ U"},
                          "hand_example": {"actions": hand.actions.tolist(), "objective": hand.objective},
                          "claims": pd.Series([d["optimal_claim"] for d in diag]).value_counts().to_dict(),
                          "max_rel_gap": max(gaps), "note": "证书只约束对应分数目标；HEURISTIC 不得写成最优解"})
    outputs.append(p)
    checks.append(ctx.check("M3.allocator", "手算例 [1,1] 目标 11；≥40 组小例 可行值≤穷举=MILP≤LP≤U；所有名单 U≥L",
                            {"hand": hand.actions.tolist(), "small": n_small, "chain": chain_ok,
                             "max_rel_gap": max(gaps)},
                            hand.actions.tolist() == [1, 1] and hand.objective == 11 and chain_ok and n_small >= 40
                            and all(d["upper"] >= d["objective"] - 1e-9 for d in diag), t0=t0, evidence=p))

    # Hillstrom 历史回放（只作排错）
    pilot = None
    if cfg.dataset == "hillstrom":
        t0 = time.perf_counter()
        fi = {f: i for i, f in enumerate(feats)}
        grp = BL.segment_groups(X["train"][:, fi["mens"]], X["train"][:, fi["womens"]])
        rows = []
        for costs_, cap, qpct, ref in PILOT_ROWS:
            out = BL.pilot_replay(grp, A["train"], Y["train"], costs=costs_, cap=cap, seeds=PILOT_SEEDS)
            rows.append({"normalized_cost": str(costs_), "cap_per_person": cap, "q_pct": qpct,
                         "segment_minus_uniform_per_1000": out["mean_diff_per_1000"], "reference_per_1000": ref,
                         "per_seed": str({s_: round(v, 3) for s_, v in out["per_seed"].items()}),
                         "max_cap_violation": out["max_cap_violation"], "groups": "/".join(out["groups"]),
                         "status": "PILOT_ONLY 分数解，不作正式硬策略或调参依据"})
        pilot = pd.DataFrame(rows)
        p = rd / "pilot_only.csv"
        atomic_write_bytes(p, pilot.to_csv(index=False).encode())
        outputs.append(p)
        checks.append(ctx.check("M3.pilot", "训练集历史回放（10 个种子、按臂分层五折、LP 分数解）单存 pilot_only.csv；人均上限与 q 分栏",
                                {r["q_pct"]: round(r["segment_minus_uniform_per_1000"], 2) for r in rows},
                                all(r["max_cap_violation"] <= 1e-6 for r in rows), t0=t0, evidence=p))

    # 访问隔离
    t0 = time.perf_counter()
    log = rd / "access" / "M3.jsonl"
    parts_read = sorted({r.split('"partition": "')[1].split('"')[0] for r in log.read_text().splitlines()})
    outputs.append(log)
    checks.append(ctx.check("M3.test_untouched", "只读可见分区标签与 M2 公共预测；Test 与真值从不打开",
                            parts_read, set(parts_read) <= set(VISIBLE), t0=t0, evidence=log))

    # H2 汇总
    timing["stage_s"] = round(time.perf_counter() - t_all, 2)
    layers = mcfg["layers"]
    n_seeds = {"primary": 1, "all": 1 + len(cfg.raw["seeds"]["stability"])}
    units = {}
    for name in layers:
        L = cfg.raw["matrix"][name]
        ns = n_seeds["all"] if (L["seeds"] == "all" and mcfg["seeds"] == "all") else 1
        units[name] = len(L["scenarios"]) * len(L["q_pct"]) * ns * len(L.get("worlds", [world]))
    per_unit = timing["tree_fit_s"] + timing["neural_finetune_s"] * 3
    search = timing["neural_finetune_s"] * 12
    shares = {r["method"]: [round(r[f"n_A{j}"] / len(As), 4) for j in range(k)]
              for r in records if r["variant"] == "full" and r["q_pct"] == q}
    summary = {"label": ctx.identity["labels"]["data"], "cost_label": "SIMULATED_COST", "world": world,
               "scenario": scen, "q_pct": q, "budget_select": B, "bmax_select": bmax,
               "B4": b4, "B4_Tree": tree_best, "B4_best_single": single_best["B4"][0],
               "B4_single_paid_arm": bool(rec_by[b4]["single_paid_arm"]),
               "dr_value": {r["method"]: r["dr_value"] for r in records if r["variant"] == "full" and r["q_pct"] == q},
               "paired_per_1000": point, "precision": precision, "action_share": shares,
               "resources": {"timing_s": timing, "peak_rss_bytes": peak_rss_bytes(), "matrix_units": units,
                             "rough_projection_s": {"search_primary_unit": round(search, 1),
                                                    "retrain_other_units": round(per_unit * max(sum(units.values()) - 1, 0), 1),
                                                    "note": "粗估：搜索 = 12 次神经微调（P1 四组 + D1/StopGrad 各四组）；"
                                                            "其余单元各 3 次神经微调 + 树；D1 求根开销未计入"}},
               "notes": ["Select 只用于选择与诊断，不是独立证据", "名单相同不能证明等效", MDE_NOTE]}
    p = rd / "m3_summary.json"
    atomic_write_json(p, summary)
    outputs.append(p)
    exc = []
    if rec_by[b4]["single_paid_arm"]:
        exc.append(f"B4（{b4}）只用了一个付费臂：SINGLE_PAID_ARM")
    claims = {d["optimal_claim"] for d in diag}
    if "HEURISTIC" in claims:
        exc.append(f"部分名单为启发式解（最大相对差 {max(gaps):.2e}），不称最优")
    return StageResult(checks, outputs,
                       summary=f"B4={b4}，B4−最佳单动作 {point['B4-B4_single']:.2f}/千人（SE {precision['B4-B4_single']['se_per_1000']:.2f}），"
                               f"B4−统一组合 {point['B4-uniform']:.2f}/千人",
                       exceptions=exc, decisions=[])
