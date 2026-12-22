"""V4 M5 · 开发选择、先导、资源与冻结准备。

dev：开发块 0 的 G1/S0（seed 42）按 Select 两档平均硬 DR 选择并锁定 → candidate_lock.json（Hillstrom 单列诊断）。
pilot（消费 dev 锁）：M3 / M4 已在先导块按锁重训；此处每块解码 Eval 12 / 35% 名单并先冻结（哈希），再由独立进程只读这些块的
真值，输出配对差标准差；据此算 R₀ = ceil[(2.802 s / Δ)²]（Δ 为精度规划示例）、敏感性与推荐 R，并估算资源。
smoke：在同一运行里依次做 dev 选择与微型先导（内部模拟签收）。
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v3.errors import AcceptanceError, WaitUser
from src.v3.run import StageResult, atomic_write_json, load_json, sha256_file, verify_stage
from src.v4 import data as D
from src.v4 import formal as FM
from src.v4 import methods as MS
from src.v4.access import LabelGateV4, journal_summary
from src.v4.lock import build_lock, load_lock
from src.v4.run import REPO_ROOT, RunContext
from src.v4.stage_m3 import dev_units

PRIMARY = ("MB-Gap", "B4-Neural")


def parent_lock_path(ctx: RunContext) -> Path:
    par = ctx.identity.get("parent")
    if not par:
        raise AcceptanceError("pilot 必须用 --parent-id 指向 dev 运行（消费其候选锁）")
    rd = ctx.home / "artifacts" / "v4" / par["mode"] / par["run_id"]
    if par["mode"] != "dev":
        raise AcceptanceError("pilot 的父运行必须是 dev")
    for st in ("M0", "M1", "M2", "M3", "M4", "M5"):
        s, prob = verify_stage(rd, st)
        if s != "PASS" or prob:
            raise AcceptanceError(f"dev 父运行 {st} 未通过或证据损坏：{s} {prob}")
    return rd / "candidate_lock.json"


def pilot_units(ctx: RunContext) -> list[dict[str, Any]]:
    cfg = ctx.cfg
    blocks = set(cfg.raw["data"]["semi"]["blocks"]["pilot"][:cfg.raw["pilot"]["n_blocks"]])
    w = cfg.raw["simulation"]["primary_world"]
    return [it for it in D.catalog(ctx.run_dir, cfg) if it["dataset"] in ("semi", "syn5") and it["block"] in blocks
            and w in it["worlds"]]


def dev_select(ctx: RunContext) -> tuple[dict[str, Any], list[dict]]:
    units = dev_units(ctx)
    prim = [f"{it['dataset']}/b{it['block']}/{w}" for it, w in units if it["dataset"] in ("semi", "syn5")]
    diag = [f"{it['dataset']}/b{it['block']}/{w}" for it, w in units if it["dataset"] not in ("semi", "syn5")]
    if len(prim) != 1:
        raise AcceptanceError(f"开发选择只能基于一个半合成开发单元，得到 {prim}")
    lock = build_lock(ctx.cfg, ctx.run_dir, ctx.run_id, prim[0], diag)
    return lock, units


def run_m5(ctx: RunContext) -> StageResult:
    cfg, rd, seed = ctx.cfg, ctx.run_dir, ctx.cfg.primary_seed
    checks, outputs, exc, dec = [], [], [], []
    t0 = time.perf_counter()
    if ctx.mode in ("dev", "smoke"):
        lock, _ = dev_select(ctx)
        p = rd / "candidate_lock.json"
        atomic_write_json(p, lock)
        outputs.append(p)
        L = lock["methods"]
        ok = all(m in L for m in ("B4-Tree", "P1-30", "D1-30", "D1-30-Stop", "MB", "MB-Stop", "MB-Gap", "B4-Neural-single",
                                  "MB-Gap-single")) and L["MB-Gap"]["T"] == L["MB"]["T"] and L["MB-Gap"]["alpha"] == L["MB"]["alpha"]
        checks.append(ctx.check("M5.lock", "开发块 0 的 G1/S0、seed 42 按 Select 12 / 35% 平均硬 DR 选择；Stop 成对继承；MB-Gap 继承 MB 的 T、α"
                                "（ε=0）；单付费臂锁定；B4-Tree 两头都报；Hillstrom 单列诊断",
                                {"unit": lock["selection_unit"], "B4-Tree": L["B4-Tree"]["head"], "P1": L["P1-30"]["config"],
                                 "D1": L["D1-30"]["config"], "MB": L["MB"]["config"], "MB-Gap": L["MB-Gap"]["config"],
                                 "single": [L["B4-Neural-single"]["arm"], L["MB-Gap-single"]["arm"]], "sha": lock["sha256"][:16]},
                                ok, t0=t0, evidence=p))
        if ctx.mode == "dev":
            return StageResult(checks, outputs, summary=f"候选已锁定（{lock['sha256'][:12]}）；下一步：pilot 消费此锁",
                               decisions=[])
    else:
        lock = load_lock(parent_lock_path(ctx))
        p = rd / "lock_ref.json"
        atomic_write_json(p, {"dev_run": lock["dev_run"], "lock_sha256": lock["sha256"]})
        outputs.append(p)
        checks.append(ctx.check("M5.lock", "消费 dev 候选锁（哈希核验）", lock["sha256"][:16], True, t0=t0))

    # ---------------- 先导
    units = pilot_units(ctx)
    if not units:
        raise AcceptanceError("没有先导块")
    vq = list(cfg.raw["budgets"]["valid_q"])
    t1 = time.perf_counter()
    lists, rows, timing = [], [], {}
    locked: dict[str, Any] = {}
    for name in ("locked_M3.json", "locked_M4.json"):
        if (rd / name).is_file():
            for key, u in load_json(rd / name)["units"].items():
                d_ = locked.setdefault(key, {"scores": {}, "timing": {}})
                d_["scores"] |= u["scores"]
                d_["timing"] |= u["timing"]
    for it in units:
        w = cfg.raw["simulation"]["primary_world"]
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, "M5", log_path=rd / "access.jsonl")
        bl = MS.load_block(rd, cfg, it, w, gate)
        if ctx.mode == "smoke":                                    # smoke：在此按锁重训（pilot 模式已在 M3 / M4 完成）
            res = FM.train_locked(bl, lock, seed, parts=("eval",), methods=(*FM.M3_METHODS, *FM.MB_METHODS))
            scores, timing[bl.key] = res["scores"], res["timing"]
        else:
            u = locked[bl.key]
            scores = {m: {"eval": (None if v["eval"] is None else pd.read_parquet(rd / v["eval"])[[f"s_A{j}" for j in range(bl.k)]]
                                   .to_numpy())} for m, v in u["scores"].items()}
            timing[bl.key] = u["timing"]
        r, l = FM.decode_all(bl, lock, scores, "eval", vq)
        rows += r
        for x in l:
            x.insert(0, "unit", bl.key)
        lists += l
    lp = rd / "pilot_lists.parquet"
    allL = pd.concat(lists, ignore_index=True)
    D.write_parquet(lp, allL)
    outputs.append(lp)
    over = sum(int(r["spend"] > r["budget"]) for r in rows)
    contrasts = [list(PRIMARY), *[list(x) for x in cfg.raw["inference"]["secondary"]]]
    man = {"lists_file": "pilot_lists.parquet", "lists_sha256": sha256_file(lp), "lock_sha256": lock["sha256"], "q": vq,
           "blocks": sorted({it["block"] for it in units}), "contrasts": contrasts,
           "units": [{"key": f"{it['dataset']}/b{it['block']}/{cfg.raw['simulation']['primary_world']}", "dataset": it["dataset"],
                      "block": it["block"], "world": cfg.raw["simulation"]["primary_world"], "k": it["k"], "gate": it["gate"]}
                     for it in units], "overspend": over}
    mp = rd / "pilot_lists_manifest.json"
    atomic_write_json(mp, man)
    outputs.append(mp)
    checks.append(ctx.check("M5.pilot_lists", "每块先冻结 Eval 名单（12 / 35%，零超支）再读该块真值", {"blocks": man["blocks"], "overspend": over,
                            "lists": len(rows)}, over == 0, t0=t1, evidence=mp))
    t2 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "src.v4.pilot_eval", "--run-dir", str(rd)], cwd=REPO_ROOT, env=os.environ.copy(),
                       capture_output=True, text=True)
    ctx.log(f"先导解封进程退出码 {r.returncode}：{(r.stdout + r.stderr)[-1500:]}")
    if r.returncode != 0:
        raise AcceptanceError(f"先导解封进程失败（{r.returncode}）")
    pv = load_json(rd / "pilot_variance.json")
    outputs.append(rd / "pilot_variance.json")
    checks.append(ctx.check("M5.pilot_isolated", "独立进程核验名单哈希后才接入真值；只输出配对差标准差（不含均值）",
                            {k: v["sd_per_1000"] for k, v in pv["contrasts"].items()}, "mean" not in str(pv["contrasts"]), t0=t2))

    # ---------------- 功效规划
    s = pv["contrasts"][f"{PRIMARY[0]} − {PRIMARY[1]}"]["sd_per_1000"]
    P = cfg.raw["pilot"]
    f = P["mde_factor"]
    rr = lambda sd, dl: int(math.ceil((f * sd / dl) ** 2)) if sd else 0  # noqa: E731
    R0 = {str(dl): rr(s, dl) for dl in P["delta_examples"]}
    R0_double = {str(dl): rr(2 * s, dl) for dl in P["delta_examples"]}
    base_R = R0[str(0.1)] if str(0.1) in R0 else max(R0.values())
    rec = max(P["r_min"], base_R)
    breach = base_R > P["r_max"]
    achievable = {"R": P["r_max"], "mde_per_1000": f * s / math.sqrt(P["r_max"])} if s else None
    power = {"s_per_1000": s, "n_pilot_blocks": len(units), "delta_examples": P["delta_examples"], "R0": R0,
             "R0_if_s_doubled": R0_double, "recommended_R": min(rec, P["r_max"]) if not breach else None,
             "r_min": P["r_min"], "r_max": P["r_max"], "breach": breach, "achievable_at_r_max": achievable,
             "secondary_sd": {k: v["sd_per_1000"] for k, v in pv["contrasts"].items()},
             "note": "Δ=0.10/千人为精度规划示例，不代表商业门槛；先导仅 6 块且预算不同，不能保证正式功效；s=0 须查名单退化与代码"}
    if s == 0:
        exc.append("s=0：先导配对差无方差，需检查名单退化与代码")
    p = rd / "power.json"
    atomic_write_json(p, power)
    outputs.append(p)
    # ---------------- 资源
    per_block = {}
    for key, tm in timing.items():
        per_block[key] = sum(v for v in tm.values())
    gm = load_json(rd / "gen_manifest.json")
    gen_s = gm.get("timing", {}).get("seconds", 0.0) / max(1, len(gm.get("items", [])))
    ev = load_json(rd / "evaluator.json")
    cf_s = ev.get("fit_seconds", 0.0) / max(1, len(ev.get("fits", {})))
    peak = max(load_json(rd / "manifest" / f"{st}.json")["peak_rss"] for st in ("M0", "M1", "M2", "M3", "M4")
               if (rd / "manifest" / f"{st}.json").is_file())
    disk = sum(f.stat().st_size for f in rd.rglob("*") if f.is_file()) / max(1, len(units))
    train_s = float(np.mean(list(per_block.values()))) if per_block else 0.0
    unit_s = gen_s + cf_s + train_s
    diag = cfg.raw["diagnostics"]
    nb = diag["first_blocks"]
    R = power["recommended_R"] or P["r_max"]
    est = {"main_blocks_s": R * unit_s, "seed_diagnostics_s": nb * len(diag["seeds"]) * train_s,
           "world_diagnostics_s": nb * len(diag["worlds"]) * (gen_s + cf_s + train_s * 0.6),
           "engineering_single_q_s": 4 * (timing and max(next(iter(timing.values())).get("D1-30", 0), 1) or 1)}
    est["total_s"] = sum(est.values())
    res = {"per_block": {"generation_s": gen_s, "crossfit_s": cf_s, "training_s": train_s, "unit_total_s": unit_s,
                         "by_method_s": next(iter(timing.values())) if timing else {}},
           "peak_rss_gb": peak / 1e9, "disk_per_block_gb": disk / 1e9, "R": R, "estimate": est,
           "estimated_total_hours": est["total_s"] / 3600, "estimated_disk_gb": disk * (R + nb * 4) / 1e9,
           "bounds": {"peak_rss_gb_max": 8, "compute_hours_max": None},
           "downgrade_loss": "删减只可在冻结前登记；优先保主矩阵与配对消融，诊断层可在资源不足时降配并披露"}
    p = rd / "resource_plan.json"
    atomic_write_json(p, res)
    outputs.append(p)
    checks.append(ctx.check("M5.power", "R₀ = ceil[(2.802 s/Δ)²]（Δ=0.05/0.10/0.20，s 加倍敏感性），推荐 R≥20；R₀>60 或超资源须呈报",
                            {"s": s, "R0": R0, "recommended_R": power["recommended_R"], "breach": breach,
                             "est_hours": round(res["estimated_total_hours"], 2), "peak_gb": round(res["peak_rss_gb"], 2)},
                            True, evidence=rd / "power.json"))
    if breach or res["peak_rss_gb"] > 8:
        dec.append(f"H2：R₀={base_R} 超过上限 {P['r_max']} 或峰值内存 {res['peak_rss_gb']:.1f} GB 超限；R=60 时可达 MDE≈"
                   f"{achievable['mde_per_1000'] if achievable else '—'}/千人")
    s2 = journal_summary(rd / "access.jsonl")
    tr = [x for x in s2["_intents"].values() if x["kind"] == "truth"]
    ok = all(x["stage"] == "M5" and x["partition"] == "eval" for x in tr) and not s2["uncertain"]
    checks.append(ctx.check("M5.isolation", "真值只在 M5 由先导独立进程按块读取 Eval；无悬空意图", {"truth_reads": len(tr)}, ok))
    if dec and ctx.mode == "pilot":
        checks.append(ctx.check("M5.h2", "先导推荐 R 与资源在预授权边界内", "；".join(dec), "WAIT_USER"))
    return StageResult(checks, outputs, summary=f"先导 {len(units)} 块，s={s}，推荐 R={power['recommended_R']}", exceptions=exc,
                       decisions=dec)
