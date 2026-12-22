"""V4 M6 · 正式评价与统计裁决（两步）。

第一步（本进程，只用 ID、X 与冻结配方）：按冻结协议逐块执行 M1–M4——生成正式块（独立生成进程）、公共交叉拟合与成本表、
按候选锁在每个正式块重训全部方法（每方法每块每种子一份主权重，各档共用）、缓存分数、解码 8/22/40/65 的硬名单与软分配；
前 3 块做种子、成本、世界诊断；开发块做单预算 D1 工程对照。全矩阵写哈希、单元状态与预算审计后封存。
第二步（独立进程 `python -m src.v4.formal_eval`）：核验签收、权重与名单哈希后才接入正式 Eval 的 A、Y 与 μ*，
输出 policy_value / oracle / paired_reps / contrasts / mechanism / action_switch / access_log；标签与真值不回传本进程。

full：`--freeze` 生成冻结文件与签收（预授权满足时）；`--resume --approval F --evaluate` 才执行本阶段；`--through` 不得跨过 M6。
smoke：同一运行内冻结 + 内部模拟签收 + 评价（不能解锁真实路径）。
"""
from __future__ import annotations

import io
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.v3.errors import AcceptanceError, DependencyError, WaitUser
from src.v3.implicit import soft_policy
from src.v3.run import StageResult, atomic_write_bytes, atomic_write_json, load_json, sha256_file, verify_stage
from src.v4 import data as D
from src.v4 import formal as FM
from src.v4 import methods as MS
from src.v4 import protocol as PR
from src.v4 import train as TR
from src.v4.access import LabelGateV4, journal_summary
from src.v4.ledger import array_sha
from src.v4.run import REPO_ROOT, RunContext


# ---------------------------------------------------------------- 冻结入口
def run_freeze(ctx: RunContext) -> int:
    from src.v4.run import EXIT_OK, EXIT_WAIT, _run_through, environment_fingerprint
    if ctx.mode != "full":
        raise AcceptanceError("--freeze 只用于 full")
    rc = _run_through(ctx, "M0", environment_fingerprint(ctx.runtime))
    if rc != EXIT_OK:
        return rc
    prd, lock, power, res, lock_ref = PR.parent_pilot(ctx.home, ctx.identity)
    R = power.get("recommended_R")
    if R is None or power.get("breach") or (res.get("peak_rss_gb") or 99) > 8:
        ctx.log(f"H2：先导越界（R₀={power.get('R0')}，峰值 {res.get('peak_rss_gb')} GB），停在 H2，不缩矩阵", "runner")
        print("[freeze] H2：先导越界，停在 H2 等负责人（不缩矩阵）")
        return EXIT_WAIT
    parents = {"pilot": prd.name, "dev": load_json(prd / "lock_ref.json")["dev_run"]}
    out = PR.write_freeze(ctx.run_dir, ctx.home, ctx.cfg, ctx.run_id, R=int(R), lock=lock, parents=parents, power=power,
                          res=res, lock_ref=lock_ref)
    ctx.log(f"冻结完成：协议 {out['manifest']['protocol_sha256'][:12]}、冻结 {out['manifest']['frozen_sha256'][:12]}、"
            f"{out['manifest']['n_cells']} 个单元；预授权条件 {'全部满足，已生成签收文件' if out['ok'] else '未全部满足'}", "runner")
    print(json.dumps({"frozen": True, "R": R, "cells": out["manifest"]["n_cells"], "signoff": PR.SIGNOFF_REL if out["ok"] else None,
                      "conditions": {k: v["ok"] for k, v in out["conditions"].items()}}, ensure_ascii=False))
    return EXIT_OK if out["ok"] else EXIT_WAIT


def run_evaluate(ctx: RunContext) -> int:
    from src.v4.run import EXIT_OK, EXIT_WAIT, execute_stage
    if ctx.mode != "full":
        raise AcceptanceError("--evaluate 只用于 full")
    if ctx.approval is None:
        raise WaitUser("H2：--evaluate 需要签收文件（--approval）")
    PR.verify_signoff(ctx.run_dir, Path(ctx.approval), ctx.run_id, home=ctx.home, allow_simulated=False)
    refuse_second_evaluation(ctx.run_dir)
    st = execute_stage(ctx, "M6")
    print(f"[run_v4] M6 → {st}")
    return EXIT_OK if st == "PASS" else EXIT_WAIT if st == "WAIT_USER" else 4


def refuse_second_evaluation(rd: Path) -> None:
    """正式评价只做一次：M6 已通过即拒绝再次解封（中途崩溃、未形成通过清单的续算不受影响）。"""
    if verify_stage(rd, "M6")[0] == "PASS":
        raise AcceptanceError("M6 已通过：正式评价只做一次，不得重复解封；改动须新运行并由负责人决定")


def run_m6(ctx: RunContext) -> StageResult:
    if ctx.mode == "full":
        if ctx.approval is None:
            raise DependencyError("full 未评价不得跨过 M6：先 --freeze，签收后 --resume --approval F --evaluate")
        ver = PR.verify_signoff(ctx.run_dir, Path(ctx.approval), ctx.run_id, home=ctx.home, allow_simulated=False)
        return evaluate_core(ctx, ver, Path(ctx.approval))
    if ctx.mode != "smoke":
        raise AcceptanceError(f"{ctx.mode} 不含 M6")
    # smoke：同运行内冻结（以本运行 M5 的先导为输入）+ 内部模拟签收
    lock = load_json(ctx.run_dir / "candidate_lock.json")
    power, res = load_json(ctx.run_dir / "power.json"), load_json(ctx.run_dir / "resource_plan.json")
    if not (ctx.run_dir / "freeze_manifest.json").is_file():
        fz = ctx.run_dir / "freeze"
        fz.mkdir(exist_ok=True)
        PR.write_freeze(fz, ctx.home, ctx.cfg, ctx.run_id, R=int(power["recommended_R"] or ctx.cfg.raw["pilot"]["r_min"]), lock=lock,
                        parents={"pilot": ctx.run_id, "dev": ctx.run_id}, power=power, res=res, lock_ref=lock["sha256"],
                        simulated=True)
    fz = ctx.run_dir / "freeze"
    ap = fz / PR.SIGNOFF_REL
    ver = PR.verify_signoff(fz, ap, ctx.run_id, home=ctx.home, allow_simulated=True)
    return evaluate_core(ctx, ver, ap, freeze_dir=fz)


# ---------------------------------------------------------------- 第一步：名单
def _model_bytes(model: Any) -> bytes:
    if hasattr(model, "state_dict"):
        return MS.model_bytes(model)
    return pickle.dumps(model, protocol=4)


def formal_items(ctx: RunContext, P: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg, rd = ctx.cfg, ctx.run_dir
    D_ = P["diagnostics"]
    ds = "syn5" if ctx.mode == "smoke" else "semi"
    dev_b = cfg.raw["data"]["semi"]["blocks"]["dev"][0]
    if ctx.mode == "full":
        plan = [{"dataset": ds, "block": b, "worlds": [P["primary_world"], *(D_["worlds"] if i < D_["first_blocks"] else [])], "k": 5}
                for i, b in enumerate(P["blocks"])]
        plan.append({"dataset": ds, "block": dev_b, "worlds": [P["primary_world"]], "k": 5})
        if not (rd / "formal_gen_manifest.json").is_file():
            pp = rd / "formal_plan.json"
            atomic_write_json(pp, plan)
            r = subprocess.run([sys.executable, "-m", "src.v4.datagen", "--run-dir", str(rd), "--plan", str(pp), "--manifest",
                                "formal_gen_manifest.json"], cwd=REPO_ROOT, env=os.environ.copy(), capture_output=True, text=True)
            ctx.log(f"正式块生成进程退出码 {r.returncode}：{(r.stdout + r.stderr)[-600:]}")
            if r.returncode != 0:
                raise AcceptanceError(f"正式块生成失败（{r.returncode}）")
        items = [it for it in D.catalog(rd, cfg) if it.get("formal")]
        if not (rd / "evaluator_formal.json").is_file():
            from src.v4.stage_m2 import crossfit_stage
            cf = crossfit_stage(ctx, items, "M6", suffix="_formal")
            bad = [c for c in cf.checks if c["status"] != "PASS"]
            if bad:
                raise AcceptanceError(f"正式块交叉拟合未通过：{[c['check_id'] for c in bad]}")
    else:
        items = [it for it in D.catalog(rd, cfg) if it["dataset"] == ds]
    by = {(it["dataset"], it["block"]): it for it in items}
    miss = [b for b in [*P["blocks"], dev_b] if (ds, b) not in by]
    if miss:
        raise AcceptanceError(f"正式块数据缺失：{miss}")
    return items, {b: by[(ds, b)] for b in [*P["blocks"], dev_b]}


def _seal_scores(rd: Path, key: str, seed: int, scores: dict[str, dict[str, Any]], part: str) -> tuple[Path, dict[str, str | None]]:
    arrs = {m: s[part] for m, s in scores.items() if s[part] is not None}
    buf = io.BytesIO()
    np.savez(buf, **{m.replace("-", "_"): a for m, a in arrs.items()})
    p = rd / "formal" / "scores" / key / f"s{seed}_{part}.npz"
    atomic_write_bytes(p, buf.getvalue())
    return p, {m: (array_sha(a) if (a := scores[m][part]) is not None else None) for m in scores}


def evaluate_core(ctx: RunContext, ver: dict[str, Any], approval: Path, freeze_dir: Path | None = None) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    fz = freeze_dir or rd
    P = yaml.safe_load((fz / "protocol.yaml").read_text(encoding="utf-8"))
    lock = load_json(fz / "frozen_config.json")["lock"]
    if lock["sha256"] != P["lock_sha256"]:
        raise AcceptanceError("冻结配置中的候选锁与协议不符")
    planned = pd.read_csv(fz / "matrix.csv")
    t0 = time.perf_counter()
    checks, outputs, exc = [], [], []
    items, blocks = formal_items(ctx, P)
    Dg = P["diagnostics"]
    qs_main = [*P["formal_q"], *P["extrapolation_q"]]
    qd = list(P["formal_q"])
    mins = tuple(Dg["methods_min"])
    allm = tuple(m for m in P["methods"] if m not in ("B4-Neural-single", "MB-Gap-single"))
    cells: list[dict[str, Any]] = []
    models_idx: dict[str, Any] = {}
    scores_idx: dict[str, Any] = {}
    soft_idx: dict[str, Any] = {}
    lists_idx: dict[str, Any] = {}
    nuis_idx: dict[str, Any] = {}
    timing: dict[str, Any] = {}
    peak_cells = 0

    def add(block: int, world: str, seed: int, scen: str, mode: str, rows: list[dict], lists: list[pd.DataFrame], mats: list,
            layer: str, ssha: dict[str, str | None]) -> None:
        for r, l in zip(rows, lists):
            m = r["method"]
            base = {"B4-Neural-single": "B4-Neural", "MB-Gap-single": "MB-Gap"}.get(m, m)
            cells.append({"run_id": ctx.run_id, "block": block, "world": world, "seed": seed, "scenario": scen, "budget_mode": mode,
                          "q": int(r["q"]), "method": m, "outcome": "y", "layer": layer, "row": len(mats), "budget": int(r["budget"]),
                          "spend": int(r["spend"]), "slack": int(r["slack"]), "claim": r["claim"], "rel_gap": r["rel_gap"],
                          "score_sha": ssha.get(base), "status": "OVERSPEND" if r["spend"] > r["budget"] else "OK"})
            mats.append(l["action"].to_numpy(np.int8))

    first = set(P["blocks"][:Dg["first_blocks"]])
    for bi, b in enumerate(P["blocks"]):
        tb = time.perf_counter()
        it = blocks[b]
        mats: list[np.ndarray] = []
        gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, "M6", log_path=rd / "access.jsonl")
        bl = MS.load_block(rd, cfg, it, P["primary_world"], gate)
        ids = bl.ids["eval"]
        res = FM.train_locked(bl, lock, P["seed"], parts=("eval",), methods=allm)
        timing[bl.key] = res["timing"]
        sp, ssha = _seal_scores(rd, bl.key, P["seed"], res["scores"], "eval")
        scores_idx[f"{bl.key}/s{P['seed']}"] = {"path": str(sp.relative_to(rd)), "sha256": sha256_file(sp), "scores": ssha}
        again = {m: array_sha(TR.scores(res["models"][m], res["init"]["std"], bl.X["eval"]))
                 for m in ("MB", "MB-Gap", "D1-30") if m in res["models"]}
        for m, mod in res["models"].items():
            by = _model_bytes(mod)
            p = rd / "formal" / "models" / bl.key / f"s{P['seed']}" / f"{m}.bin"
            atomic_write_bytes(p, by)
            models_idx[f"{bl.key}/s{P['seed']}/{m}"] = {"path": str(p.relative_to(rd)), "sha256": sha256_file(p)}
        fp_ok = all(again[m] == ssha[m] for m in again)
        # 主矩阵：S0，8/22/40/65，全部方法（含单付费臂）
        rows, lists = FM.decode_all(bl, lock, res["scores"], "eval", qs_main)
        add(b, P["primary_world"], P["seed"], "S0", "q", rows, lists, mats, "main", ssha)
        # 软分配（MB / MB-Gap / D1-30 / MB-Stop），供软、硬价值分开报
        C0, M0 = bl.cost("S0", "eval")
        d0 = bl.d("S0")
        soft = {}
        for m in ("MB", "MB-Gap", "MB-Stop", "D1-30"):
            s = res["scores"][m]["eval"]
            for q in qs_main:
                Pq, _ = soft_policy(s, C0 / d0, M0, MS.AV.budget(C0, M0, q) / d0, float(lock["methods"][m]["T"]))
                soft[f"{m.replace('-', '_')}__q{q}"] = Pq.astype(np.float32)
        buf = io.BytesIO()
        np.savez(buf, **soft)
        spp = rd / "formal" / "soft" / bl.key / f"s{P['seed']}.npz"
        atomic_write_bytes(spp, buf.getvalue())
        soft_idx[f"{bl.key}/s{P['seed']}"] = {"path": str(spp.relative_to(rd)), "sha256": sha256_file(spp)}
        if b in first:
            # 成本诊断：复用 S0 模型，只换成本重算；同 q 与同 S0 绝对预算
            B0 = {q: MS.AV.budget(C0, M0, q) for q in qd}
            for sc in Dg["scenarios"]:
                r1, l1 = FM.decode_all(bl, lock, res["scores"], "eval", qd, scenario=sc, only=mins)
                add(b, P["primary_world"], P["seed"], sc, "q", r1, l1, mats, "diag_cost", ssha)
                r2, l2 = FM.decode_all(bl, lock, res["scores"], "eval", qd, scenario=sc, budgets=B0, only=mins)
                add(b, P["primary_world"], P["seed"], sc, "s0_abs", r2, l2, mats, "diag_cost", ssha)
            # 种子诊断
            for sd in Dg["seeds"]:
                rs = FM.train_locked(bl, lock, int(sd), parts=("eval",), methods=tuple(m for m in mins))
                sp_, sh = _seal_scores(rd, bl.key, int(sd), rs["scores"], "eval")
                scores_idx[f"{bl.key}/s{sd}"] = {"path": str(sp_.relative_to(rd)), "sha256": sha256_file(sp_), "scores": sh}
                r3, l3 = FM.decode_all(bl, lock, rs["scores"], "eval", qd, only=mins)
                add(b, P["primary_world"], int(sd), "S0", "q", r3, l3, mats, "diag_seed", sh)
            # 世界诊断：按各自事实日志重训，S0 评价
            for w in Dg["worlds"]:
                blw = MS.load_block(rd, cfg, it, w, gate)
                if not np.array_equal(blw.ids["eval"], ids):
                    raise AcceptanceError(f"{blw.key} 与主世界 Eval 行序不一致")
                rw = FM.train_locked(blw, lock, P["seed"], parts=("eval",), methods=tuple(m for m in mins))
                sp_, sh = _seal_scores(rd, blw.key, P["seed"], rw["scores"], "eval")
                scores_idx[f"{blw.key}/s{P['seed']}"] = {"path": str(sp_.relative_to(rd)), "sha256": sha256_file(sp_), "scores": sh}
                r4, l4 = FM.decode_all(blw, lock, rw["scores"], "eval", qd, only=mins)
                add(b, w, P["seed"], "S0", "q", r4, l4, mats, "diag_world", sh)
        for w in dict.fromkeys([P["primary_world"], *([*Dg["worlds"], "Gneg"] if b in first else [])]):
            np_ = rd / "nuisance" / it["dataset"] / f"b{b}" / w / "y" / "eval.parquet"
            nuis_idx[f"{it['dataset']}/b{b}/{w}"] = {"path": str(np_.relative_to(rd)), "sha256": sha256_file(np_), "block": int(b)}
        buf = io.BytesIO()
        np.savez(buf, ids=ids, actions=np.stack(mats))
        lp = rd / "formal" / "lists" / f"b{b}.npz"
        atomic_write_bytes(lp, buf.getvalue())
        lists_idx[str(b)] = {"path": str(lp.relative_to(rd)), "sha256": sha256_file(lp), "n": int(ids.size), "cells": len(mats),
                             "fingerprint_recomputed_equal": fp_ok, "dataset": it["dataset"]}
        peak_cells = max(peak_cells, len(mats))
        ctx.log(f"正式块 {b}（{bi + 1}/{len(P['blocks'])}）名单 {len(mats)} 个单元，{time.perf_counter() - tb:.0f}s")
    # 工程成本对照：开发块，单预算 D1（5/15/30/50）对一份 MB；只用开发块 Select（DR），不接触正式留出预算
    eng = engineering(ctx, blocks[cfg.raw["data"]["semi"]["blocks"]["dev"][0]], lock, P)
    ep = rd / "engineering.csv"
    pd.DataFrame(eng).to_csv(ep, index=False)
    outputs.append(ep)
    cdf = pd.DataFrame(cells)
    key = ["run_id", "block", "world", "seed", "scenario", "budget_mode", "q", "method", "outcome"]
    dup = int(cdf.duplicated(key).sum())
    m_ = planned.merge(cdf[key + ["status"]], on=key, how="left", suffixes=("_plan", ""))
    missing = int(m_["status"].isna().sum())
    extra = int(len(cdf) - (len(m_) - missing))
    over = int((cdf.status == "OVERSPEND").sum())
    cp = rd / "formal" / "cells.csv"
    cdf.to_csv(cp, index=False)
    same_score = cdf[cdf.layer.isin(["main", "extrapolation"])].groupby(["block", "method"])["score_sha"].nunique().max()
    lm = {"schema": "upliftopt-v4.0/lists_manifest", "run_id": ctx.run_id, "cells_file": str(cp.relative_to(rd)),
          "cells_sha256": sha256_file(cp), "lists": lists_idx, "models": models_idx, "scores": scores_idx, "soft": soft_idx,
          "nuisance": nuis_idx,
          "protocol_sha256": ver["freeze"]["protocol_sha256"], "frozen_sha256": ver["freeze"]["frozen_sha256"],
          "approval": str(approval), "approval_sha256": ver["signoff_sha256"], "freeze_dir": str(fz.relative_to(rd)) if fz != rd else ".",
          "lock_sha256": lock["sha256"], "costs_manifest": "costs_manifest_formal.json" if ctx.mode == "full" else "costs_manifest.json",
          "integrity": {"planned": int(len(planned)), "built": int(len(cdf)), "missing": missing, "extra": extra, "duplicates": dup,
                        "overspend": over, "one_score_per_method_block": bool(same_score == 1)},
          "valid": missing == 0 and dup == 0 and over == 0 and extra == 0}
    lmp = rd / "formal" / "lists_manifest.json"
    atomic_write_json(lmp, lm)
    outputs += [cp, lmp]
    checks.append(ctx.check("M6.lists", "全矩阵名单先封存（哈希、单元状态、预算审计）后才解封；与冻结矩阵逐键一致、唯一、零超支；"
                            "每方法每块每种子一份主权重，各档共用（预测指纹一致）",
                            {**lm["integrity"], "fingerprint_recomputed": all(v["fingerprint_recomputed_equal"] for v in lists_idx.values())},
                            lm["valid"] and lm["integrity"]["one_score_per_method_block"]
                            and all(v["fingerprint_recomputed_equal"] for v in lists_idx.values()), t0=t0, evidence=lmp))
    if not lm["valid"]:
        exc.append("名单不完整、重复或超支：正式结论无效（不做完整案例筛选）")
    # ---------------- 第二步：独立进程解封
    t2 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "src.v4.formal_eval", "--run-dir", str(rd)], cwd=REPO_ROOT, env=os.environ.copy(),
                       capture_output=True, text=True)
    ctx.log(f"正式解封进程退出码 {r.returncode}：{(r.stdout + r.stderr)[-2000:]}")
    if r.returncode != 0:
        raise AcceptanceError(f"正式解封进程失败（{r.returncode}）：{r.stderr[-400:]}")
    names = ("policy_value.csv", "oracle.csv", "paired_reps.csv", "contrasts.json", "mechanism.csv", "action_switch.csv",
             "access_log.jsonl", "diagnostics.csv", "eval_summary.json")
    outputs += [rd / n for n in names]
    es = load_json(rd / "eval_summary.json")
    C = load_json(rd / "contrasts.json")
    checks.append(ctx.check("M6.isolated", "独立进程先核验签收、权重、分数、公共预测、成本表与名单（含 ID 一致），之后才接入 Eval 的 A、Y 与 μ*；按 ID 一对一 join；只回传汇总",
                            es["verification"], all(es["verification"].values()), t0=t2, evidence=rd / "eval_summary.json"))
    pr = C["primary"]
    checks.append(ctx.check("M6.primary", f"主比较 {P['primary']['contrast'][0]} − {P['primary']['contrast'][1]}（q 8/22/40 等权，"
                            "配对 t 区间；重抽仅作敏感性）", {k: pr[k] for k in ("R", "mean", "sd", "ci", "conclusion", "resample_ci")},
                            pr["R"] == P["R"], evidence=rd / "contrasts.json"))
    checks.append(ctx.check("M6.oracle", "真值分配同掩码、成本与 B；U ≥ W（容差内）；20 个 40 人小批精确遗憾", es["oracle"],
                            es["oracle"]["u_lt_w_failures"] == 0, evidence=rd / "oracle.csv"))
    checks.append(ctx.check("M6.switch", "动作切换对角贡献为零；人数、消耗差、真值与 DR 贡献各自加总对齐", es["switch"],
                            all(es["switch"].values()), evidence=rd / "action_switch.csv"))
    dg = es["diagnostics"]
    checks.append(ctx.check("M6.worlds", "零效应下全策略真值差与遗憾为零；负效应下 A0 最优、真值分配不强迫用完预算", dg,
                            dg["g0_all_zero"] and dg["gneg_oracle_all_a0"], evidence=rd / "diagnostics.csv"))
    from src.v4.access import UNSEAL_STAGE
    s = journal_summary(rd / "access.jsonl")
    sens = [x for x in s["_intents"].values() if x["kind"] == "truth" or x["partition"] == "eval"]
    tr = [x for x in sens if x["stage"] == "M6"]
    bad = [x for x in sens if x["stage"] not in UNSEAL_STAGE.get(ctx.mode, ())]
    off = [x for x in tr if x.get("block") not in P["blocks"]]
    lm_time = es["lists_sealed_before_unseal"]
    checks.append(ctx.check("M6.access", "真值与 Eval 事实标签只在 M6 独立解封进程中、名单封存之后、且只读正式块；无悬空意图",
                            {"reads": len(tr), "outside_unseal_stage": len(bad), "outside_formal_blocks": len(off), "sealed_first": lm_time},
                            bool(tr) and not bad and not off and not s["uncertain"] and lm_time, evidence=rd / "access_log.jsonl"))
    if not es["valid"]:
        exc.append("正式结论无效：" + "；".join(es.get("invalid_reasons", [])))
    exc += es.get("negative_results", [])
    ctx.log(f"M6 用时 {time.perf_counter() - t0:.0f}s；主结论：{pr['conclusion']}；均值 {pr['mean']:+.4f}/千人，区间 {pr['ci']}")
    return StageResult(checks, outputs, summary=f"主比较 {pr['conclusion']}（{pr['mean']:+.4f}/千人，95% 区间 "
                       f"[{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}]，R={pr['R']}）", exceptions=exc,
                       research_status=pr["conclusion"])


def engineering(ctx: RunContext, it: dict[str, Any], lock: dict[str, Any], P: dict[str, Any]) -> list[dict[str, Any]]:
    """开发块：四份单预算 D1（训练档 5/15/30/50）对一份 MB；比较训练耗时、存储、对应档 Select 硬 DR 与重算成本。"""
    cfg, rd = ctx.cfg, ctx.run_dir
    gate = LabelGateV4(it["gate"], ctx.mode, ctx.run_id, "M6", log_path=rd / "access.jsonl")
    bl = MS.load_block(rd, cfg, it, P["primary_world"], gate)
    init = MS.pretrain(bl, P["seed"])
    L = lock["methods"]
    rows = []
    t = time.perf_counter()
    mb = MS.fit_decision(bl, init, P["seed"], Q=list(cfg.raw["budgets"]["train_q"]), T=L["MB"]["T"], alpha=L["MB"]["alpha"],
                         beta=0.0, epsilon=0.0, implicit=True)
    mb_s = time.perf_counter() - t
    s_mb = TR.scores(mb["model"], init["std"], bl.X["select"])
    mb_bytes = len(MS.model_bytes(mb["model"]))
    for q in P["diagnostics"]["engineering_single_q"]:
        t = time.perf_counter()
        d1 = MS.fit_decision(bl, init, P["seed"], Q=[int(q)], T=L["D1-30"]["T"], alpha=L["D1-30"]["alpha"], beta=0.0, epsilon=0.0,
                             implicit=True)
        tr_s = time.perf_counter() - t
        s1 = TR.scores(d1["model"], init["std"], bl.X["select"])
        t = time.perf_counter()
        r1, _ = MS.decode(bl, "select", s1, scenario="S0", qs=[int(q)], method=f"D1-{q}", config="single")
        dec1 = time.perf_counter() - t
        t = time.perf_counter()
        r2, _ = MS.decode(bl, "select", s_mb, scenario="S0", qs=[int(q)], method="MB", config="shared")
        dec2 = time.perf_counter() - t
        rows.append({"q": int(q), "d1_train_s": round(tr_s, 2), "d1_bytes": len(MS.model_bytes(d1["model"])),
                     "d1_select_hard_dr_per_1000": 1000 * r1[0]["dr"], "d1_decode_s": round(dec1, 4),
                     "mb_select_hard_dr_per_1000": 1000 * r2[0]["dr"], "mb_decode_s": round(dec2, 4),
                     "mb_train_s_once": round(mb_s, 2), "mb_bytes_once": mb_bytes,
                     "new_budget_recompute": "D1：未见预算须重训（≈训练耗时）；MB：仅重算名单（≈解码耗时）",
                     "label": "开发块 Select（DR）；工程成本对照，不是正式比较"})
    tot = sum(r["d1_train_s"] for r in rows)
    for r in rows:
        r["d1_train_s_total_4"] = round(tot, 2)
        r["d1_bytes_total_4"] = sum(x["d1_bytes"] for x in rows)
    return rows
