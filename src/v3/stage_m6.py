"""M6 · 控制实验矩阵（冻结前）。

按配置矩阵枚举单元：锁定主种子主单元在 M3–M5 选出的模型种类与超参，其他单元只重训不重选；
Select 上的硬 DR 只作诊断与训练稳定性记录。主单元在相同种子下重训，必须逐位复现 M3–M5 的 Select 结果。
规划：主单元上对主比较与预登记次要比较族做配对重抽样（每轮重算 Bmax、B 并重解），测时、峰值内存与 M7 预估成本；
MDE≈2.802×SE，只用于规划。产出 experiment_matrix.csv、selection_log.csv、planning.json、m6_summary.json。
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from src.v3 import allocation as AL
from src.v3 import costs as K
from src.v3.access import LabelGate
from src.v3.errors import AcceptanceError
from src.v3.matrix import METHODS, Trainer, enumerate_units, locked_choices, primary_world
from src.v3.run import RunContext, StageResult, atomic_write_bytes, atomic_write_json, load_json, peak_rss_bytes
from src.v3.stage_m3 import _copy_keys

PRIMARY = ("D1-Implicit", "B4")
SECONDARY = (("P1", "B4"), ("D1-Implicit", "P1"), ("D1-Implicit", "D1-StopGrad"))


def _selection_log(rd) -> pd.DataFrame:
    rows = []
    b4 = pd.read_csv(rd / "b4_selection.csv")
    for _, r in b4.iterrows():
        rows.append({"route": "B4", "stage": "M3", "candidate": r["candidate"], "metric": "select_hard_dr",
                     "value": r["dr_value"], "spend": r["spend"], "rank": r["rank"], "selected": bool(r["selected"])})
    p1 = load_json(rd / "p1_policy.json")
    for c, v in p1["configs"].items():
        rows.append({"route": "P1", "stage": "M4", "candidate": c, "metric": "select_hard_dr", "value": v["select_dr"],
                     "spend": v["select_spend"], "rank": p1["ranking"].index(c) + 1, "selected": c == p1["selected"]})
    d1 = load_json(rd / "mechanism_pairs.json")
    for c, v in d1["configs"].items():
        rows.append({"route": "D1", "stage": "M5", "candidate": c, "metric": "pair_mean_select_hard_dr",
                     "value": v["pair_mean_dr"], "spend": v["pair_mean_spend"], "rank": d1["ranking"].index(c) + 1,
                     "selected": c == d1["selected"]})
    out = pd.DataFrame(rows)
    out["scope"] = "主种子主单元搜索；其余单元锁定、只重训不重选"
    return out


def run_m6(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    k, seed, mcfg = cfg.n_actions, cfg.primary_seed, cfg.mode_cfg(ctx.mode)
    gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M6", log_path=rd / "access" / "M6.jsonl")
    checks, outputs = [], []
    t_all = time.perf_counter()
    units = enumerate_units(cfg, ctx.mode)
    locked = locked_choices(rd)
    tr = Trainer(rd, cfg, ctx.mode, gate, locked)
    rows: list[dict[str, Any]] = []
    prim: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for u in units:
        if u.eval_only:
            continue
        t0 = time.perf_counter()
        try:
            res = tr.run_unit(u)
        except (AcceptanceError, RuntimeError, ValueError) as e:
            res = [{"unit": u.key, "layer": u.layer, "world": u.world, "scenario": u.scenario, "q_pct": u.q, "seed": u.seed,
                    "outcome": u.outcome, "method": m, "is_primary": u.is_primary, "status": "FAIL", "error": str(e)}
                   for m in METHODS]
        for r in res:
            a, s = r.pop("_actions", None), r.pop("_scores", None)
            if u.is_primary and a is not None:
                prim[r["method"]] = (a, s)
            r["unit_seconds"] = round(time.perf_counter() - t0, 2)
        rows += res
        ctx.log(f"单元 {u.key}: {sum(r['status'] == 'OK' for r in res)}/{len(res)} OK，{time.perf_counter() - t0:.1f}s")
    # 次要结果：冻结的 visit 主单元名单在 conversion 上的 Select 诊断（不训练、不搜索）
    for u in (x for x in units if x.eval_only):
        G2 = tr.world(u.world, "y2")["G"]["select"]
        n = G2.shape[0]
        for m in METHODS:
            base = {"unit": u.key, "layer": u.layer, "world": u.world, "scenario": u.scenario, "q_pct": u.q, "seed": u.seed,
                    "outcome": u.outcome, "method": m, "is_primary": False}
            if m in prim:
                rows.append(base | {"status": "EVAL_ONLY", "error": "", "select_dr": float(G2[np.arange(n), prim[m][0]].mean()),
                                    "note": "冻结 visit 策略名单在 conversion 公共模型上的评价"})
            else:
                rows.append(base | {"status": "FAIL", "error": "主单元缺该方法名单"})
    mx = pd.DataFrame(rows)
    p = rd / "experiment_matrix.csv"
    atomic_write_bytes(p, mx.to_csv(index=False).encode())
    outputs.append(p)
    n_units = mx["unit"].nunique()
    fails = mx[mx["status"] == "FAIL"]
    checks.append(ctx.check("M6.units", f"{len(units)} 个单元 × {len(METHODS)} 个标识全部有状态（OK / FAIL / EVAL_ONLY）；失败照实记录",
                            {"units": int(n_units), "status": mx["status"].value_counts().to_dict()},
                            n_units == len(units) and mx["status"].isin(["OK", "FAIL", "EVAL_ONLY"]).all(), evidence=p))
    ok = mx[mx["status"] == "OK"]
    over = int((ok["spend"] > ok["budget"]).sum()) if len(ok) else 0
    checks.append(ctx.check("M6.budget", "所有单元名单零超支（Select）", {"lists": int(len(ok)), "overspend": over},
                            over == 0, evidence=p))
    lock_ok = bool((ok["locked"] == ok["method"].map({"B4": locked["B4"], "B4-Tree": locked["B4_Tree"], "B4-Neural": "B4-Neural",
                                                    "P1": locked["P1"]["name"], "D1-StopGrad": locked["D1"]["name"],
                                                    "D1-Implicit": locked["D1"]["name"]})).all())
    checks.append(ctx.check("M6.locked", "主种子主单元的模型种类与超参锁定给全部单元，其他单元只重训不重选",
                            {"B4": locked["B4"], "B4-Tree": locked["B4_Tree"], "P1": locked["P1"]["name"],
                             "D1": locked["D1"]["name"]}, lock_ok))
    p = rd / "selection_log.csv"
    sl = _selection_log(rd)
    atomic_write_bytes(p, sl.to_csv(index=False).encode())
    outputs.append(p)

    # 主单元复现 M3–M5
    m3, p1, d1 = load_json(rd / "m3_summary.json"), load_json(rd / "p1_policy.json"), load_json(rd / "mechanism_pairs.json")
    want = {"B4-Tree": m3["dr_value"][locked["B4_Tree"]], "B4-Neural": m3["dr_value"]["B4-Neural"],
            "B4": m3["dr_value"][locked["B4"]], "P1": p1["configs"][p1["selected"]]["select_dr"],
            "D1-StopGrad": d1["configs"][d1["selected"]]["branches"]["D1-StopGrad"]["select_dr"],
            "D1-Implicit": d1["configs"][d1["selected"]]["branches"]["D1-Implicit"]["select_dr"]}
    pu = ok[ok["is_primary"]].set_index("method")["select_dr"].to_dict()
    gap = {m: (abs(pu[m] - want[m]) if m in pu else None) for m in want}
    rep_ok = all(v is not None and v <= 1e-12 for v in gap.values())
    checks.append(ctx.check("M6.primary_reproduces", "主单元（种子 42）重训后 Select 硬 DR 逐位复现 M3–M5",
                            {m: (None if v is None else float(v)) for m, v in gap.items()}, rep_ok, evidence=rd / "experiment_matrix.csv"))

    # 规划：主比较与预登记次要比较族的配对重抽样
    t0 = time.perf_counter()
    w0 = primary_world(cfg)
    scen, q = cfg.raw["costs"]["primary"], cfg.raw["budget"]["q_primary_pct"]
    Cs, Ms = tr.costs(scen, w0, "select")
    Gs = tr.world(w0)["G"]["select"]
    ids = tr.ids["select"]
    n = ids.size
    reps = int(mcfg["planning_reps"])
    rng = np.random.default_rng(np.random.SeedSequence((seed, 6001)))
    need = sorted({m for pair in (PRIMARY, *SECONDARY) for m in pair})
    draws = {f"{a}-{b}": [] for a, b in (PRIMARY, *SECONDARY)}
    t_rep = []
    if all(m in prim for m in need):
        for _ in range(reps):
            t1 = time.perf_counter()
            idx = rng.integers(0, n, n)
            keys = _copy_keys(ids, idx)
            Cb, Mb, Gb = Cs[idx], Ms[idx], Gs[idx]
            Bb = K.budget_points(K.bmax(Cb, Mb), q)
            val = {}
            for m in need:
                r = AL.allocate(prim[m][1][idx], Cb, Mb, Bb, keys)
                val[m] = Gb[np.arange(n), r.actions].mean()
            for a, b in (PRIMARY, *SECONDARY):
                draws[f"{a}-{b}"].append(1000 * (val[a] - val[b]))
            t_rep.append(time.perf_counter() - t1)
    point = {f"{a}-{b}": 1000 * float((Gs[np.arange(n), prim[a][0]] - Gs[np.arange(n), prim[b][0]]).mean())
             for a, b in (PRIMARY, *SECONDARY) if a in prim and b in prim}
    sp = load_json(rd / "splits.json")["partitions"]
    n_test = sp["test"]["n"] if "test" in sp else cfg.raw.get("splits", {}).get("sizes", {}).get("test")
    per_rep = float(np.mean(t_rep)) if t_rep else None
    plan = {"label": ctx.identity["labels"]["data"], "unit": "主单元", "reps": reps, "split": "select",
            "contrasts": {kk: {"point_per_1000": point.get(kk), "se_per_1000": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                               "mde_per_1000": float(2.802 * np.std(v, ddof=1)) if len(v) > 1 else None}
                          for kk, v in draws.items()},
            "primary": f"{PRIMARY[0]}-{PRIMARY[1]}", "secondary_family": [f"{a}-{b}" for a, b in SECONDARY],
            "seconds_per_rep": per_rep, "n_select": int(n), "n_test": n_test,
            "projected_m7_bootstrap_s": (None if per_rep is None or not n_test else
                                         round(per_rep * cfg.raw["inference"]["bootstrap_reps"] * n_test / n, 1)),
            "note": "MDE≈2.802×配对差标准误（双侧 5%、80% 功效），仅用于规划；Select 不是独立证据"}
    p = rd / "planning.json"
    atomic_write_json(p, plan)
    outputs.append(p)
    se_ok = all(v["se_per_1000"] is not None and np.isfinite(v["se_per_1000"]) for v in plan["contrasts"].values())
    checks.append(ctx.check("M6.planning", f"主单元 Select 配对重抽样 {reps} 次：测时、SE、MDE 与 M7 预估成本",
                            {kk: (None if v["se_per_1000"] is None else round(v["se_per_1000"], 2))
                             for kk, v in plan["contrasts"].items()} | {"projected_m7_bootstrap_s": plan["projected_m7_bootstrap_s"]},
                            se_ok, t0=t0, evidence=p))

    # Test 标签与仿真真值读取次数为零（M1–M6 全部访问日志）
    t0 = time.perf_counter()
    reads = []
    for f in sorted((rd / "access").glob("M*.jsonl")):
        reads += [json.loads(x) for x in f.read_text().splitlines()]
    bad = [r for r in reads if r["granted"] and (r["partition"] == "test" or r["kind"] == "truth")]
    log = rd / "access" / "M6.jsonl"
    outputs.append(log)
    checks.append(ctx.check("M6.no_test_truth", "训练与选模（M1–M6）读取 Test 标签与仿真真值的次数均为零",
                            {"reads": len(reads), "test_or_truth_granted": len(bad)}, not bad, t0=t0, evidence=log))

    summary = {"label": ctx.identity["labels"]["data"], "units": [u.key for u in units], "locked": locked,
               "primary_select": pu, "artifacts": tr.artifacts,
               "resources": {"timing_s": {kk: round(v, 2) for kk, v in tr.timing.items()},
                             "stage_s": round(time.perf_counter() - t_all, 2), "peak_rss_bytes": peak_rss_bytes()},
               "failures": fails[["unit", "method", "error"]].to_dict("records")}
    p = rd / "m6_summary.json"
    atomic_write_json(p, summary)
    outputs.append(p)
    exc = [f"{r['unit']}/{r['method']} 失败：{r['error']}" for r in summary["failures"]]
    spa = ok[ok["single_paid_arm"] == True]  # noqa: E712
    if len(spa):
        exc.append(f"{len(spa)} 份名单只用一个付费臂（SINGLE_PAID_ARM），见 experiment_matrix.csv")
    pr = plan["contrasts"][plan["primary"]]
    return StageResult(checks, outputs,
                       research_status=(f"主单元 Select（非证据）：D1−B4 {pr['point_per_1000']:+.2f}/千人，SE {pr['se_per_1000']:.2f}"
                                        if pr["se_per_1000"] is not None else "规划重抽样未完成"),
                       summary=f"{len(units)} 个单元，{len(ok)} 份 OK 名单，{len(fails)} 个失败",
                       exceptions=exc)
