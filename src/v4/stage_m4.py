"""V4 M4 · 多预算训练 MB / MB-Stop / MB-Gap 与验收（开发单元）。

一组权重覆盖多档预算：训练 Q = {5, 15, 30, 50}，每批同一组用户、同一网络前向，四档等权；验证 12、35 只用于 Select 选择。
MB、MB-Stop 搜 T × α（成对）；MB 按开发选择规则（Select 12 / 35 两档平均硬 DR，平局更低平均花费 → 名称序）定 T、α，
MB-Gap 继承之并搜 β ∈ {0.25, 1, 4, 16}（ε=0）；MB-Gap 单付费臂逐臂解码。
主动证伪：逐预算记录触发率、反向比例、S、H、S−H、软 / 硬成本、λ、D、修复率与梯度范数；若相对 MB 只是 S 下滑而 H 未改善，判机制不成立。
对账：α=0 ≡ B4-Neural、单档 MB ≡ 同配置 D1-30、β=0 ≡ MB（逐位）。
产出：gradcheck.json、loss_trace.parquet、gap_by_q.csv、paired_init.json、weight_index.json、mb_results.csv 等。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.v3 import neural as NN
from src.v3.errors import AcceptanceError
from src.v3.implicit import gradient_suite, soft_policy
from src.v3.run import StageResult, atomic_write_bytes, atomic_write_json, load_json, sha256_file
from src.v4 import data as D
from src.v4 import losses as LS
from src.v4 import methods as MS
from src.v4 import train as TR
from src.v4.access import LabelGateV4, journal_summary
from src.v4.run import RunContext
from src.v4.stage_m3 import cfg_name, dev_units, eval_qs, grid, save_scores


def pick(rows: pd.DataFrame, method: str, valid_q: list[int]) -> str:
    """开发选择规则：Select 上验证档平均硬 DR 最大；平局取更低平均花费，再按配置名字典序。"""
    r = rows[(rows.method == method) & rows.q.isin(valid_q) & (rows.partition == "select")]
    agg = r.groupby("config").agg(dr=("dr", "mean"), spend=("spend", "mean")).reset_index()
    agg = agg.sort_values(["dr", "spend", "config"], ascending=[False, True, True])
    return str(agg.iloc[0]["config"])


def _soft_hard(bl: MS.Block, s: np.ndarray, T: float, qs: list[int], h_by_q: dict[int, np.ndarray]) -> list[dict[str, Any]]:
    C, M = bl.cost("S0", "select")
    d = bl.d("S0")
    g = bl.G["select"] - bl.G["select"][:, [0]]
    out = []
    for q in qs:
        from src.v4.allocator import budget
        B = budget(C, M, q)
        P, lams = soft_policy(s, C / d, M, B / d, T)
        Pb, _ = soft_policy(s, C / d, M, B / d, T, batch=MS.neural_cfg(bl.cfg, bl.k)["batch_size"])
        S, H = LS.soft_hard_values(P, h_by_q[q], g)
        out.append({"q": q, "S_soft": S, "H_hard": H, "gap": S - H, "bound": LS.gap_bound(P, h_by_q[q], g, M),
                    "S_soft_batched": float((Pb * g).sum(1).mean()), "lambda_full": lams[0],
                    "soft_cost": float((P * C).sum()), "budget": B})
    return out


def run_m4(ctx: RunContext) -> StageResult:
    if ctx.mode == "pilot":
        from src.v4 import formal as FM
        from src.v4.stage_locked import run_locked
        return run_locked(ctx, FM.MB_METHODS, "M4")
    cfg, rd, seed = ctx.cfg, ctx.run_dir, ctx.cfg.primary_seed
    checks, outputs, exc = [], [], []
    units = dev_units(ctx)
    m3 = load_json(rd / "m3_index.json")["index"]
    base_rows = pd.read_csv(rd / "baselines.csv")
    qs, Qtr, vq = eval_qs(cfg), list(cfg.raw["budgets"]["train_q"]), list(cfg.raw["budgets"]["valid_q"])
    gap_cfg = cfg.raw["search"]["mb_gap"]
    rows, lists, trace, gaps, widx, paired, recon, falsify = [], [], [], [], {}, {}, {}, []
    t_all = time.perf_counter()
    for it, w in units:
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, "M4", log_path=rd / "access.jsonl")
        bl = MS.load_block(rd, cfg, it, w, gate)
        ip = rd / m3[f"{bl.key}/init"]["path"]
        if sha256_file(ip) != m3[f"{bl.key}/init"]["sha256"]:
            raise AcceptanceError(f"{bl.key} 共享起点与 M3 登记不符")
        init = NN.load_init(ip)
        paired[bl.key] = {"init": m3[f"{bl.key}/init"], "batch_order": f"NN.batch_order(n, {MS.neural_cfg(cfg, bl.k)['batch_size']}, "
                          f"seed={seed}, epoch)", "optimizer": "每方法从该起点复制并重置 AdamW",
                          "methods": ["B4-Neural", "P1-30", "D1-30", "D1-30-Stop", "MB", "MB-Stop", "MB-Gap"]}

        def run(method: str, conf: dict[str, float], Q: list[int], beta: float, implicit: bool) -> np.ndarray:
            res = MS.fit_decision(bl, init, seed, Q=Q, T=conf["T"], alpha=conf["alpha"], beta=beta,
                                  epsilon=gap_cfg["epsilon"], implicit=implicit)
            name = cfg_name(conf) + (f"_beta{beta:g}" if method.startswith("MB-Gap") else "")
            s = TR.scores(res["model"], init["std"], bl.X["select"])
            r, l = MS.decode(bl, "select", s, scenario="S0", qs=qs, method=method, config=name)
            rows.extend(r)
            lists.extend(l)
            trace.extend({"item": bl.key, "method": method, "config": name, **t} for t in res["trace"])
            mp = MS.save(rd / "models" / "v4" / bl.key / f"s{seed}" / method / f"{name}.pt", MS.model_bytes(res["model"]))
            outputs.append(mp)
            sp = save_scores(ctx, bl, method, name, "select", s)
            widx[f"{bl.key}/{method}/{name}"] = {"model": str(mp.relative_to(rd)), "model_sha256": sha256_file(mp),
                                                 "scores_select": sp, "scores_sha256": sha256_file(rd / sp),
                                                 "train_seconds": res["seconds"], "Q": Q, "beta": beta, "implicit": implicit}
            hq = {x["q"]: x["action"].to_numpy() for x in [{"q": q, "action": li["action"]} for q, li in zip(qs, l)]}
            for gq in _soft_hard(bl, s, conf["T"], qs, hq):
                gaps.append({"item": bl.key, "method": method, "config": name, **gq})
            return s

        for c in grid(cfg, "mb"):
            run("MB", c, Qtr, 0.0, True)
            run("MB-Stop", c, Qtr, 0.0, False)
        allr = pd.concat([base_rows, pd.DataFrame(rows)], ignore_index=True)
        allr = allr[allr["item"] == bl.key]
        mb_best = pick(allr, "MB", vq)
        conf = {k: float(v) for k, v in (("T", mb_best.split("_")[0][1:]), ("alpha", mb_best.split("_")[1][5:]))}
        for beta in gap_cfg["beta"]:
            run("MB-Gap", conf, Qtr, float(beta), True)
        allr = pd.concat([base_rows, pd.DataFrame(rows)], ignore_index=True)
        allr = allr[allr["item"] == bl.key]
        gap_best = pick(allr, "MB-Gap", vq)
        sg = pd.read_parquet(rd / widx[f"{bl.key}/MB-Gap/{gap_best}"]["scores_select"])
        sg = sg[[f"s_A{j}" for j in range(bl.k)]].to_numpy()
        for arm in range(1, bl.k):
            r, l = MS.decode(bl, "select", sg, scenario="S0", qs=qs, method="MB-Gap-single", config=f"{gap_best}_A{arm}", arm=arm)
            rows.extend(r)
            lists.extend(l)
        # 主动证伪：相对 MB（同 T、α，β=0）逐档比较软 / 硬价值
        gdf = pd.DataFrame(gaps)
        ref = gdf[(gdf.item == bl.key) & (gdf.method == "MB") & (gdf.config == mb_best)].set_index("q")
        for _, gr in gdf[(gdf.item == bl.key) & (gdf.method == "MB-Gap")].iterrows():
            dS = gr["S_soft"] - ref.loc[gr["q"], "S_soft"]
            dH = gr["H_hard"] - ref.loc[gr["q"], "H_hard"]
            falsify.append({"item": bl.key, "config": gr["config"], "q": gr["q"], "dS": dS, "dH": dH,
                            "identity_err": abs(dH - (dS - (gr["gap"] - ref.loc[gr["q"], "gap"]))),
                            "mechanism_fails": bool(dS < 0 and dH <= 0)})
        # 逐位对账
        t0 = time.perf_counter()
        s_b4 = pd.read_parquet(rd / m3[f"{bl.key}/B4-Neural/-"]["scores_select"])[[f"s_A{j}" for j in range(bl.k)]].to_numpy()
        a0 = MS.fit_decision(bl, init, seed, Q=Qtr, T=conf["T"], alpha=0.0, beta=4.0, epsilon=0.0, implicit=True)
        d1c = grid(cfg, "d1")[0]
        d1n = cfg_name(d1c)
        s_d1 = pd.read_parquet(rd / m3[f"{bl.key}/D1-30/{d1n}"]["scores_select"])[[f"s_A{j}" for j in range(bl.k)]].to_numpy()
        st = MS.fit_decision(bl, init, seed, Q=[cfg.raw["budgets"]["fixed_train_q"]], T=d1c["T"], alpha=d1c["alpha"], beta=0.0,
                             epsilon=0.0, implicit=True)
        s_mb = pd.read_parquet(rd / widx[f"{bl.key}/MB/{mb_best}"]["scores_select"])[[f"s_A{j}" for j in range(bl.k)]].to_numpy()
        b0 = MS.fit_decision(bl, init, seed, Q=Qtr, T=conf["T"], alpha=conf["alpha"], beta=0.0, epsilon=0.0, implicit=True)
        recon[bl.key] = {
            "alpha0_vs_b4_neural": bool(np.array_equal(TR.scores(a0["model"], init["std"], bl.X["select"]), s_b4)),
            "single_tier_mb_vs_d1": bool(np.array_equal(TR.scores(st["model"], init["std"], bl.X["select"]), s_d1)),
            "beta0_vs_mb": bool(np.array_equal(TR.scores(b0["model"], init["std"], bl.X["select"]), s_mb)),
            "mb_selected": mb_best, "mb_gap_selected": gap_best, "seconds": round(time.perf_counter() - t0, 1)}
    secs = time.perf_counter() - t_all

    res = pd.DataFrame(rows)
    p = rd / "mb_results.csv"
    atomic_write_bytes(p, res.to_csv(index=False).encode())
    outputs.append(p)
    p = rd / "mb_allocation.parquet"
    outputs.append(D.write_parquet(p, pd.concat(lists, ignore_index=True)))
    tr = pd.DataFrame(trace)
    p = rd / "loss_trace.parquet"
    outputs.append(D.write_parquet(p, tr))
    gdf = pd.DataFrame(gaps)
    trig = tr.groupby(["item", "method", "config", "q"]).agg(trigger_rate=("triggered", "mean"), reverse_share=("reverse", "mean"),
                                                             lam_median=("lam0", "median"), repair_rate=("repair_rate", "mean"),
                                                             grad_norm=("grad_norm", "median")).reset_index()
    gdf = gdf.merge(trig, on=["item", "method", "config", "q"], how="left")
    p = rd / "gap_by_q.csv"
    atomic_write_bytes(p, gdf.to_csv(index=False).encode())
    outputs.append(p)
    p = rd / "falsification.csv"
    fz = pd.DataFrame(falsify)
    atomic_write_bytes(p, fz.to_csv(index=False).encode())
    outputs.append(p)

    t0 = time.perf_counter()
    gs = gradient_suite(seed)
    reg = {"spec_case_plus_0_6": abs(LS.dS_coefficient(0.5, 0.3, 1.0, 4.0, 0.0) - 0.6) < 1e-12}
    worst = 0.0
    for S, H, beta in ((0.5, 0.3, 4.0), (0.4, 0.38, 1.0), (0.2, 0.25, 16.0)):
        h = 1e-5
        num = (LS.gap_term(S + h, H, beta, 0.0) - LS.gap_term(S - h, H, beta, 0.0)) / (2 * h)
        worst = max(worst, abs(num - LS.dS_coefficient(S, H, 1.0, beta, 0.0)) / (1e-6 + 1e-4 * abs(num)))
    reg["regularizer_numeric_worst_over_bound"] = worst
    bound_ok = bool((gdf["gap"].abs() <= gdf["bound"] + 1e-12).all())
    rc = {k: all(v[k] for v in recon.values()) for k in ("alpha0_vs_b4_neural", "single_tier_mb_vs_d1", "beta0_vs_mb")}
    gc = {**{k: v for k, v in gs.items()}, "regularizer": reg, "gap_bound_on_select_dr": bound_ok,
          "identity_max_err": float(fz["identity_err"].max()) if len(fz) else 0.0, "reconcile": rc, "reconcile_detail": recon}
    gc["all_pass"] = bool(gs["all_pass"] and reg["spec_case_plus_0_6"] and worst <= 1 and bound_ok and all(rc.values())
                          and gc["identity_max_err"] < 1e-9)
    p = rd / "gradcheck.json"
    atomic_write_json(p, gc)
    outputs.append(p)
    checks.append(ctx.check("M4.gradcheck", "V3 预算层梯度验收（手算反例、数值梯度 24+24、切换点、极端输入）；β=4、ε=0、S−H=0.2 括号导数 +0.6；"
                            "|S−H| 界成立；ΔH=ΔS−Δ(S−H)；α=0≡B4-Neural、单档 MB≡D1-30、β=0≡MB（逐位）",
                            {"layer": gs["all_pass"], "reg": reg["spec_case_plus_0_6"], "bound": bound_ok, "reconcile": rc},
                            gc["all_pass"], t0=t0, evidence=p))
    act = tr[tr.status == "active"]
    resid = float((act["residual"].abs() / act["B"].clip(lower=1)).max()) if len(act) else 0.0
    checks.append(ctx.check("M4.residual", "所有活跃批预算残差 ≤1e−6×max(1,B′)；非有限值即停", {"active": int(len(act)), "max": resid},
                            resid <= 1e-6, evidence=rd / "loss_trace.parquet"))
    p = rd / "paired_init.json"
    atomic_write_json(p, paired)
    outputs.append(p)
    p = rd / "weight_index.json"
    atomic_write_json(p, {"m3": m3, "m4": widx, "note": "每个方法每块每种子一份主权重，各档共用；预测指纹为 Select 分数哈希"})
    outputs.append(p)
    over = int((res["spend"] > res["budget"]).sum())
    checks.append(ctx.check("M4.budget", "MB 系列名单零超支；冻结前只解码训练档与验证档",
                            {"lists": int(len(res)), "overspend": over, "qs": sorted(set(res["q"]))},
                            over == 0 and set(res["q"]) <= set(qs)))
    fails = fz[fz.mechanism_fails] if len(fz) else fz
    if len(fails):
        exc.append(f"主动证伪：{len(fails)} 个（配置 × 档）MB-Gap 相对 MB 只是 S 下滑而 H 未改善（机制在该处不成立）")
    checks.append(ctx.check("M4.falsification", "逐档记录 MB-Gap 相对 MB 的 ΔS、ΔH 与触发 / 反向比例（负结果照实保留）",
                            {"rows": int(len(fz)), "mechanism_fails": int(len(fails))}, True, evidence=rd / "falsification.csv"))
    s = journal_summary(rd / "access.jsonl")
    bad = [r for r in s["_intents"].values() if r["stage"] == "M4" and (r["partition"] == "eval" or r["kind"] == "truth")]
    checks.append(ctx.check("M4.isolation", "只读可见分区事实标签；Eval 标签与真值从不打开", {"bad_reads": len(bad)}, not bad))
    return StageResult(checks, outputs, summary=f"{len(units)} 个开发单元，训练 {secs:.0f}s；选定 "
                       + "；".join(f"{k}: MB {v['mb_selected']} / MB-Gap {v['mb_gap_selected']}" for k, v in recon.items()),
                       exceptions=exc)
