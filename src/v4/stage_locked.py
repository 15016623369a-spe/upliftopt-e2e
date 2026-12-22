"""pilot 模式的 M3 / M4：消费 dev 候选锁，在每个先导块按锁重训（M3：A0 / uniform / segment / B4-Tree / B4-Neural / P1-30 /
D1-30 / D1-30-Stop；M4：MB / MB-Stop / MB-Gap），缓存 Select 与 Eval（只用 X）的分数；不选超参、臂、轮数或阈值。"""
from __future__ import annotations

import time

import pandas as pd

from src.v3 import neural as NN
from src.v3.errors import AcceptanceError
from src.v3.run import StageResult, atomic_write_json, load_json, sha256_file
from src.v4 import data as D
from src.v4 import formal as FM
from src.v4 import methods as MS
from src.v4.access import LabelGateV4, journal_summary
from src.v4.lock import load_lock
from src.v4.run import RunContext


def run_locked(ctx: RunContext, methods: tuple[str, ...], stage: str) -> StageResult:
    from src.v4.stage_m5 import parent_lock_path, pilot_units
    cfg, rd, seed = ctx.cfg, ctx.run_dir, ctx.cfg.primary_seed
    lock = load_lock(parent_lock_path(ctx))
    units = pilot_units(ctx)
    if not units:
        raise AcceptanceError("没有先导块")
    prev = load_json(rd / "locked_M3.json")["units"] if stage == "M4" else {}
    out, outputs, traces = {}, [], []
    t0 = time.perf_counter()
    for it in units:
        w = cfg.raw["simulation"]["primary_world"]
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, stage, log_path=rd / "access.jsonl")
        bl = MS.load_block(rd, cfg, it, w, gate)
        ip = rd / "models" / "v4" / bl.key / f"s{seed}" / "init.pt"
        tp = time.perf_counter()
        if stage == "M3":
            init = MS.pretrain(bl, seed)
            NN.save_init(ip, init)
        else:
            if sha256_file(ip) != prev[bl.key]["init"]["sha256"]:
                raise AcceptanceError(f"{bl.key} 共享起点与 M3 登记不符")
            init = NN.load_init(ip)
        pre_s = round(time.perf_counter() - tp, 2)
        res = FM.train_locked(bl, lock, seed, parts=("select", "eval"), methods=methods, init=init)
        res["timing"]["pretrain"] = pre_s if stage == "M3" else 0.0
        sc = {}
        for m, by in res["scores"].items():
            sc[m] = {}
            for part, s in by.items():
                if s is None:
                    sc[m][part] = None
                    continue
                df = pd.DataFrame(s, columns=[f"s_A{j}" for j in range(bl.k)])
                df.insert(0, "row_id", bl.ids[part])
                p = D.write_parquet(rd / "scores" / bl.key / f"{m}__locked" / f"{part}.parquet", df)
                outputs.append(p)
                sc[m][part] = str(p.relative_to(rd))
        for m, model in res["models"].items():
            if hasattr(model, "state_dict"):
                outputs.append(MS.save(rd / "models" / "v4" / bl.key / f"s{seed}" / m / "locked.pt", MS.model_bytes(model)))
        for m, tr in res["traces"].items():
            traces += [{"item": bl.key, "method": m, **t} for t in tr]
        out[bl.key] = {"init": {"path": str(ip.relative_to(rd)), "sha256": sha256_file(ip)}, "scores": sc, "timing": res["timing"]}
    p = rd / f"locked_{stage}.json"
    atomic_write_json(p, {"lock_sha256": lock["sha256"], "methods": list(methods), "units": out})
    outputs.append(p)
    checks = [ctx.check(f"{stage}.locked", f"按 dev 候选锁在 {len(units)} 个先导块重训 {list(methods)}（不选超参、臂、轮数或阈值）",
                        {"lock": lock["sha256"][:16], "units": list(out)}, all(set(methods) <= set(u["scores"]) for u in out.values()),
                        t0=t0, evidence=p)]
    if traces:
        tr = pd.DataFrame(traces)
        tp = rd / f"locked_trace_{stage}.parquet"
        outputs.append(D.write_parquet(tp, tr))
        act = tr[tr.status == "active"]
        resid = float((act["residual"].abs() / act["B"].clip(lower=1)).max()) if len(act) else 0.0
        checks.append(ctx.check(f"{stage}.residual", "活跃批预算残差 ≤1e−6×max(1,B′)", resid, resid <= 1e-6, evidence=tp))
    s = journal_summary(rd / "access.jsonl")
    bad = [r for r in s["_intents"].values() if r["stage"] == stage and (r["partition"] == "eval" or r["kind"] == "truth")]
    checks.append(ctx.check(f"{stage}.isolation", "只读可见分区事实标签；Eval 只用 X", {"bad_reads": len(bad)}, not bad))
    return StageResult(checks, outputs, summary=f"{len(units)} 个先导块按锁重训，{time.perf_counter() - t0:.0f}s")
