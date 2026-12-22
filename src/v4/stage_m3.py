"""V4 M3 · 统一分配器和强对照（开发块；先导 / 正式块在 M5 / M6 用锁定配置重训）。

方法：A0、uniform、segment、B4-Tree（概率头与 DR 回归头都报）、B4-Neural（固定主基线）、B4-Neural 单付费臂（逐臂）、
P1-30（T × η 搜索；另记原生与仅修复）、D1-30 与 D1-30-Stop（T × α 搜索，成对）。各方法从同一份预训练状态复制并重置优化器。
Select 上只解码训练档与验证档（正式 8 / 22 / 40% 与外推 65% 冻结前不碰）。
产出：solver_checks.json、baselines.csv、arm_usage.csv、allocation.parquet、scores/…、models/v4/…、m3_index.json。
"""
from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
import pandas as pd

from src.v3 import direct as P1
from src.v3 import neural as NN
from src.v3.errors import AcceptanceError
from src.v3.run import StageResult, atomic_write_bytes, atomic_write_json, sha256_file
from src.v4 import allocator as AV
from src.v4 import data as D
from src.v4 import methods as MS
from src.v4 import train as TR
from src.v4.access import LabelGateV4, journal_summary
from src.v4.run import RunContext

PRIMARY_WORLD = {"syn3": "T3", "hillstrom": "REAL"}


def dev_units(ctx: RunContext) -> list[tuple[dict[str, Any], str]]:
    """开发单元：smoke 为 syn3/b0 与 syn5/b0；dev 为 semi/b0 与 Hillstrom 开发分区。"""
    cfg = ctx.cfg
    dev_blocks = set(cfg.raw["data"]["semi"]["blocks"]["dev"])
    out = []
    for it in D.catalog(ctx.run_dir, cfg):
        if it["dataset"] in ("syn3", "hillstrom") or (it["block"] in dev_blocks and it["dataset"] in ("syn5", "semi")):
            w = PRIMARY_WORLD.get(it["dataset"], cfg.raw["simulation"]["primary_world"])
            if w in it["worlds"]:
                out.append((it, w))
    return out


def eval_qs(cfg: Any) -> list[int]:
    return sorted({*cfg.raw["budgets"]["train_q"], *cfg.raw["budgets"]["valid_q"]})


def grid(cfg: Any, route: str) -> list[dict[str, float]]:
    s = cfg.raw["search"][route]
    a, b = ("T", "eta") if route == "p1" else ("T", "alpha")
    return [{a: x, b: y} for x, y in itertools.product(s[a], s[b])]


def cfg_name(c: dict[str, float]) -> str:
    return "_".join(f"{k}{v:g}" for k, v in c.items())


def save_scores(ctx: RunContext, bl: MS.Block, method: str, config: str, part: str, s: np.ndarray) -> str:
    df = pd.DataFrame(s, columns=[f"s_A{j}" for j in range(bl.k)])
    df.insert(0, "row_id", bl.ids[part])
    p = D.write_parquet(ctx.run_dir / "scores" / bl.key / f"{method}__{config}" / f"{part}.parquet", df)
    return str(p.relative_to(ctx.run_dir))


def run_m3(ctx: RunContext) -> StageResult:
    if ctx.mode == "pilot":
        from src.v4 import formal as FM
        from src.v4.stage_locked import run_locked
        return run_locked(ctx, FM.M3_METHODS, "M3")
    cfg, rd, seed = ctx.cfg, ctx.run_dir, ctx.cfg.primary_seed
    checks, outputs, exc = [], [], []
    units = dev_units(ctx)
    if not units:
        raise AcceptanceError("没有开发单元（先完成 M1–M2）")
    qs = eval_qs(cfg)
    rows, lists, d1_trace, index = [], [], [], {}
    t_all = time.perf_counter()
    for it, w in units:
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, "M3", log_path=rd / "access.jsonl")
        bl = MS.load_block(rd, cfg, it, w, gate)
        t0 = time.perf_counter()
        init = MS.pretrain(bl, seed)
        ip = rd / "models" / "v4" / bl.key / f"s{seed}" / "init.pt"
        NN.save_init(ip, init)
        index[f"{bl.key}/init"] = {"path": str(ip.relative_to(rd)), "sha256": sha256_file(ip)}
        outputs.append(ip)

        def add(method: str, config: str, s: np.ndarray | None, *, arm: int | None = None, T_soft: float | None = None,
                model: Any = None, extra: dict | None = None) -> None:
            r, l = MS.decode(bl, "select", s, scenario="S0", qs=qs, method=method, config=config, arm=arm, T_soft=T_soft)
            rows.extend(r)
            lists.extend(l)
            if s is not None and arm is None:
                index[f"{bl.key}/{method}/{config}"] = {"scores_select": save_scores(ctx, bl, method, config, "select", s),
                                                        **(extra or {})}
            if model is not None:
                mp = MS.save(rd / "models" / "v4" / bl.key / f"s{seed}" / method / f"{config}.pt", MS.model_bytes(model))
                index[f"{bl.key}/{method}/{config}"]["model"] = {"path": str(mp.relative_to(rd)), "sha256": sha256_file(mp)}
                outputs.append(mp)

        add("A0", "-", None)
        for name, s in MS.baseline_scores(bl, "select").items():
            add(name, "-", s)
        for head, h in MS.fit_trees(bl, seed).items():
            add("B4-Tree", head, h.scores(bl.X["select"]))
            for j, ms in enumerate(h.model_strings()):
                mp = rd / "models" / "v4" / bl.key / f"s{seed}" / "B4-Tree" / head / f"model_{j}.txt"
                atomic_write_bytes(mp, ms.encode())
                outputs.append(mp)
        b4 = MS.fit_b4_neural(bl, init, seed)
        s_b4 = NN.scores(b4, init["std"], bl.X["select"])
        add("B4-Neural", "-", s_b4, model=b4)
        for arm in range(1, bl.k):
            add("B4-Neural-single", f"A{arm}", s_b4, arm=arm)
        for c in grid(cfg, "p1"):
            res = MS.fit_p1(bl, init, seed, T=c["T"], eta=c["eta"])
            add("P1-30", cfg_name(c), P1.preference_scores(res["model"], init["std"], bl.X["select"]), T_soft=c["T"],
                model=res["model"], extra={"nu_final": res["nu"]})
        for c in grid(cfg, "d1"):
            for method, imp in (("D1-30", True), ("D1-30-Stop", False)):
                res = MS.fit_decision(bl, init, seed, Q=[cfg.raw["budgets"]["fixed_train_q"]], T=c["T"], alpha=c["alpha"],
                                      beta=0.0, epsilon=0.0, implicit=imp)
                add(method, cfg_name(c), TR.scores(res["model"], init["std"], bl.X["select"]), model=res["model"],
                    extra={"train_seconds": res["seconds"]})
                d1_trace += [{"item": bl.key, "method": method, "config": cfg_name(c), **t} for t in res["trace"]]
        ctx.log(f"{bl.key}: M3 方法训练完成 {time.perf_counter() - t0:.1f}s")
    secs = time.perf_counter() - t_all

    bl_df = pd.DataFrame(rows)
    p = rd / "baselines.csv"
    atomic_write_bytes(p, bl_df.to_csv(index=False).encode())
    outputs.append(p)
    p = rd / "arm_usage.csv"
    atomic_write_bytes(p, bl_df[["item", "method", "config", "q", "budget", "spend", "slack", "category", "sends",
                                 *[c for c in bl_df.columns if c.startswith("n_A")]]].to_csv(index=False).encode())
    outputs.append(p)
    p = rd / "allocation.parquet"
    outputs.append(D.write_parquet(p, pd.concat(lists, ignore_index=True)))
    p = rd / "d1_trace.parquet"
    outputs.append(D.write_parquet(p, pd.DataFrame(d1_trace)))

    t0 = time.perf_counter()
    chain = AV.small_chain_checks(seed=31, n=48)
    recon = {}
    for it, w in units[:1]:
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, "M3", log_path=rd / "access.jsonl")
        key = f"{it['dataset']}/b{it['block']}/{w}"
        sc = pd.read_parquet(rd / index[f"{key}/B4-Neural/-"]["scores_select"])
        s = sc[[c for c in sc.columns if c.startswith("s_A")]].to_numpy()
        C = pd.read_parquet(rd / "costs" / it["dataset"] / f"b{it['block']}" / "S0" / "select.parquet")
        Cm = C[[c for c in C.columns if c.startswith("c_A")]].to_numpy(np.int64)
        for q in cfg.raw["budgets"]["valid_q"]:
            recon[f"{key}/B4-Neural/q{q}"] = AV.reconcile_exact(s, Cm, np.ones_like(Cm, bool), q, sc["row_id"].to_numpy(),
                                                                seed=seed)
    claims = bl_df[bl_df.method != "A0"]["claim"].value_counts().to_dict()
    sol = {"small_instances": chain, "reconcile_exact": recon, "claims": claims,
           "max_rel_gap": float(bl_df["rel_gap"].max()), "note": "证书只说明该分数的求解质量；HEURISTIC 不称最优"}
    p = rd / "solver_checks.json"
    atomic_write_json(p, sol)
    outputs.append(p)
    ok = chain["chain_holds"] and chain["n"] >= 40 and chain["hand"] == {"actions": [1, 1], "objective": 11.0}
    checks.append(ctx.check("M3.solver", "手算 [1,1] 值 11；≥40 组小例 L≤穷举=MILP≤LP≤U（零预算、全负、并列、禁用、非法输入、行置换、同倍缩放）；"
                            "预设小批精确对账",
                            {"n": chain["n"], "covered": chain["covered"], "claims": claims,
                             "recon_max_gap": max((v["max_gap_per_person"] for v in recon.values()), default=0.0)},
                            ok and set(chain["covered"]) >= {"zero_budget", "all_negative", "ties", "disabled", "permutation",
                                                             "scaling", "illegal_rejected"}, t0=t0, evidence=p))
    over = int((bl_df["spend"] > bl_df["budget"]).sum())
    leak = sorted(set(bl_df["q"]) - set(eval_qs(cfg)))
    checks.append(ctx.check("M3.budget", "所有名单经独立整数复算：ID 全覆盖、动作合法、零超支；冻结前只解码训练档与验证档",
                            {"lists": int(len(bl_df)), "overspend": over, "qs": sorted(set(bl_df["q"])), "formal_leak": leak},
                            over == 0 and not leak, evidence=rd / "baselines.csv"))
    need = {"A0", "uniform", "segment", "B4-Tree", "B4-Neural", "B4-Neural-single", "P1-30", "D1-30", "D1-30-Stop"}
    have = set(bl_df["method"])
    checks.append(ctx.check("M3.methods", f"强对照齐全：{sorted(need)}；B4-Tree 两头都报；P1 另记原生与仅修复；D1 与 Stop 成对",
                            {"units": [f"{i['dataset']}/b{i['block']}/{w}" for i, w in units], "methods": sorted(have),
                             "p1_configs": len(grid(cfg, "p1")), "d1_configs": len(grid(cfg, "d1"))},
                            need <= have and {"probability", "dr_regression"} <= set(bl_df[bl_df.method == "B4-Tree"]["config"])))
    zero = bl_df[(bl_df.category == "ZERO_PAID") & (bl_df.method != "A0")]
    if len(zero):
        exc.append(f"{len(zero)} 份名单零投放（{', '.join(sorted(set(zero.method)))}），已分层记录软期望 / 原生 / 仅修复 / 最终")
    p = rd / "m3_index.json"
    atomic_write_json(p, {"seed": seed, "units": [f"{i['dataset']}/b{i['block']}/{w}" for i, w in units], "index": index,
                          "seconds": round(secs, 1)})
    outputs.append(p)
    s = journal_summary(rd / "access.jsonl")
    bad = [r for r in s["_intents"].values() if r["stage"] == "M3" and (r["partition"] == "eval" or r["kind"] == "truth")]
    checks.append(ctx.check("M3.isolation", "只读可见分区事实标签；Eval 标签与真值从不打开", {"bad_reads": len(bad)}, not bad))
    return StageResult(checks, outputs, summary=f"{len(units)} 个开发单元，训练 {secs:.0f}s", exceptions=exc)
