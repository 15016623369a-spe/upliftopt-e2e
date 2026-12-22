"""V4 M1 · 修复审计与隔离数据。

1. 独立进程生成数据块与世界（src.v4.datagen），再在第二个独立进程内存重算第一块核对逐位一致（同种重现）；
2. 半合成：只读 row_id 列打乱后重算块成员，核对与生成清单一致；块内 / 块间交集为零；Eval 只导出 ID 与 X；
3. dev：Hillstrom 只读 train / model_valid / policy_valid，经数据权限读取标签，核对 V2 切分成员，按 V3 规则拆 Cal / Select；
4. 审计（访问事件日志 access.jsonl）、真值与 Eval 标签拒绝自检、三个缺陷的夹具自检；
5. errata.md：从 V3.1 原树只读核对历史包（缺失标 HISTORY_UNAVAILABLE，不伪造复现）。
产出：source.json、splits.json、worlds.json、data_audit.json、access.jsonl、errata.md、gen_manifest.json 与数据文件。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from src.v3.config import load_config as load_v3
from src.v3.data import max_abs_smd, read_columns, split_cal_select, srm_test, v2_array_sha256, v2_set_sha256
from src.v3.errors import AccessDenied, AcceptanceError
from src.v3.run import StageResult, atomic_write_json, atomic_write_text, load_json, sha256_file
from src.v4 import data as D
from src.v4 import metrics as MT
from src.v4.access import AccessJournal, LabelGateV4, UnsealCredential, journal_summary
from src.v4.run import REPO_ROOT, RunContext
from src.v4.simulation import world_spec

SMD_LIMIT, SRM_P = 0.10, 0.001


def _ds_kind(ds: str) -> str:
    return "semi" if ds == "semi" else "synthetic"


def _gen(ctx: RunContext, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "src.v4.datagen", "--run-dir", str(ctx.run_dir), *extra], cwd=REPO_ROOT,
                          env=os.environ.copy(), capture_output=True, text=True)


# ---------------------------------------------------------------- Hillstrom 开发分区（dev）
def _stage_hillstrom(ctx: RunContext, gate: LabelGateV4) -> dict[str, Any]:
    v3 = load_v3("hillstrom")
    feats = v3.raw["features"]
    man = load_json(REPO_ROOT / v3.raw["data"]["v2_split_manifest"])["hillstrom"]["splits"]
    frames, member = {}, {}
    for part in D.HILLSTROM_ALLOWED:
        path = D.hillstrom_partition_path(ctx.data_root, v3, part)
        X = read_columns(path, ["row_id", *feats])
        L = gate.read(part, lambda p=path: read_columns(p, ["row_id", "arm", "visit", "conversion"]),
                      expected_ids=X["row_id"].to_numpy())
        ids = X["row_id"].to_numpy(np.int64)
        member[part] = (v2_set_sha256(ids) == man[part]["row_id_set_sha256"] and
                        v2_array_sha256(ids) == man[part]["row_order_sha256"])
        frames[part] = pd.concat([X, L.drop(columns="row_id")], axis=1)
    cs = ctx.cfg.raw["data"]["hillstrom"]["cal_select"]
    pv = frames.pop("policy_valid")
    cal, sel = split_cal_select(pv["row_id"].to_numpy(), pv["arm"].to_numpy(), cs["cal"], cs["seed"], 3)
    pvi = pv.set_index("row_id")
    frames["cal"], frames["select"] = pvi.loc[cal].reset_index(), pvi.loc[sel].reset_index()
    files = []
    for part, f in frames.items():
        f = f.sort_values("row_id").reset_index(drop=True)
        files.append(D.write_parquet(ctx.run_dir / "data" / "hillstrom" / "b0" / "features" / f"{part}.parquet",
                                     f[["row_id", *feats]].astype({c: np.float64 for c in feats})))
        lab = pd.DataFrame({"row_id": f["row_id"].to_numpy(np.int64), "a": f["arm"].to_numpy(np.int64),
                            "e": np.full(len(f), 1 / 3), "y": f["visit"].to_numpy(np.int8), "y2": f["conversion"].to_numpy(np.int8)})
        files.append(D.write_parquet(ctx.run_dir / "data" / "hillstrom" / "b0" / "REAL" / "labels" / f"{part}.parquet", lab))
    sizes = {p: len(f) for p, f in frames.items()}
    return {"files": files, "membership": member, "sizes": sizes, "cal_select": [int(cal.size), int(sel.size)],
            "frames": frames, "feats": feats}


# ---------------------------------------------------------------- V3 历史勘误（只读原树）
def _errata(ctx: RunContext) -> tuple[str, dict[str, Any]]:
    inv_p = REPO_ROOT / ctx.cfg.raw["v3"]["inventory"]
    v3tree = REPO_ROOT.parent / load_json(inv_p)["v3_tree"]["name"] if inv_p.is_file() else None
    facts: dict[str, Any] = {"available": bool(v3tree and v3tree.is_dir())}
    if facts["available"]:
        import datetime as dt
        lag = {}
        for h in ctx.cfg.raw["v3"]["history_runs"]:
            d = v3tree / "artifacts" / "v3" / h
            la, acc = d / "eval" / "label_access.json", d / "access" / "M7.jsonl"
            if la.is_file() and acc.is_file():
                rows = [json.loads(x) for x in acc.read_text().splitlines()]
                first = [r for r in rows if r["granted"] and (r["partition"] == "test" or r["kind"] == "truth")][0]["time"]
                t = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
                lag[h] = (t(load_json(la)["first_access_utc"]) - t(first)).total_seconds()
            else:
                lag[h] = "HISTORY_UNAVAILABLE"
        facts["first_access_lag_s"] = lag
        sd = v3tree / "artifacts" / "v3" / "semi_synthetic" / "full" / "simF01" / "eval"
        if (sd / "mechanism.csv").is_file():
            m = pd.read_csv(sd / "mechanism.csv").set_index("unit")
            o = pd.read_csv(sd / "oracle.csv")
            pick = {}
            for u in ("budget__G1__S0__q20__s42__y", "primary__G1__S0__q30__s42__y"):
                oo = o[o.unit == u].set_index("method")["true_value"]
                pick[u] = {"D1_minus_StopGrad_dr": float(m.loc[u, "D1_minus_StopGrad_per_1000"]),
                           "D1_minus_StopGrad_truth": float(1000 * (oo["D1-Implicit"] - oo["D1-StopGrad"]))}
            facts["dr_vs_truth"] = pick
        hd = v3tree / "artifacts" / "v3" / "hillstrom" / "full" / "hsF01"
        if (hd / "experiment_matrix.csv").is_file():
            mx = pd.read_csv(hd / "experiment_matrix.csv")
            z = mx[(mx.status == "OK") & (mx.share_A0 >= 1.0)]
            facts["zero_reach_select"] = z[["unit", "method", "spend", "budget"]].to_dict("records")
            try:
                facts["q10_soft"] = _p1_soft(hd)
            except Exception as e:                                       # 历史权重不可用：不伪造
                facts["q10_soft"] = f"HISTORY_UNAVAILABLE: {type(e).__name__}"
    lines = ["# V3.1 历史包勘误（V4 M1 只读核对；历史包保持只读，修复在 V4 适配层）", ""]
    if not facts["available"]:
        lines += ["V3.1 原树不可用：HISTORY_UNAVAILABLE。以下修复由确定性夹具测试覆盖，不伪造复现。", ""]
    lag = facts.get("first_access_lag_s", {})
    lines += ["## 1. 首次访问时间写晚了",
              f"V3 `label_access.json` 的 `first_access_utc` 在评价末尾写入，比访问日志中首次成功读取 Test / 真值晚 "
              f"{'、'.join(f'{k} {v:.0f} 秒' if isinstance(v, float) else f'{k} {v}' for k, v in lag.items()) or '（不可用）'}。"
              "V4：每次读取前先持久化意图（fsync），对齐成功立即追加 read_ok；首读取 = 最早成功事件；评价完成单独记 complete；"
              "恢复只追加不覆盖；读取后断电的悬空意图标不确定，重试显式记录 retry_of。", ""]
    dvt = facts.get("dr_vs_truth", {})
    lines += ["## 2. DR 与真值差值混用",
              "V3 `mechanism.csv` 的 `D1_minus_StopGrad_per_1000` 是 DR 口径但未标注。" +
              "".join(f" `{u}`：DR {v['D1_minus_StopGrad_dr']:+.3f}、真值 {v['D1_minus_StopGrad_truth']:+.4f}/千人。" for u, v in dvt.items()) +
              " V4：差值列一律以 `*_dr` 与 `*_truth` 区分，符号冲突单独标记；半合成不做 Bootstrap 时也列出真值负结果。", ""]
    zr = facts.get("zero_reach_select", [])
    q10 = facts.get("q10_soft")
    lines += ["## 3. 零投放未被标出",
              f"hsF01 Select 上 {len(zr)} 份名单零投放：" + "；".join(f"{r['unit'].split('__s42')[0]}/{r['method']}" for r in zr) + "。"
              + (f" S0、10% 的 P1：软策略平均发信概率 {q10['mean_send_prob']:.3%}，最高付费相对分 {q10['max_paid_rel']:.4f}，"
                 f"原生 argmax / 仅修复 / 最终名单发信人数 {q10['native_sends']} / {q10['repair_sends']} / {q10['final_sends']}。"
                 if isinstance(q10, dict) else f" 10% 软概率复算：{q10}。")
              + " V3 的 `single_paid_arm` 只认恰好一个付费臂，零投放落在“否”。各档 P1 权重不同（每单元重训），不能互相替代。"
              "V4：付费臂使用分零个 / 一个 / 多个；软期望、原生 argmax、仅修复、最终名单分层报告。P1 的零投放不能直接证明 D1 有同一缺陷。"]
    return "\n".join(lines) + "\n", facts


def _p1_soft(hd: Path) -> dict[str, Any]:
    import torch

    from src.v3 import allocation as AL
    from src.v3 import direct as P1
    from src.v3 import neural as NN
    feats = load_v3("hillstrom").raw["features"]
    pol = load_json(hd / "p1_policy.json")
    T = pol["configs"][pol["selected"]]["T"]
    init = NN.load_init(hd / "shared_init.pt")
    xs = read_columns(hd / "data" / "features" / "select.parquet", ["row_id", *feats])
    X, ids = xs[feats].to_numpy(float), xs["row_id"].to_numpy(np.int64)
    C = read_columns(hd / "costs" / "S0" / "select.parquet", ["c_A0", "c_A1", "c_A2"]).to_numpy(np.int64)
    m = P1.load_model(hd / "models" / "m6" / "p1" / "budget__REAL__S0__q10__s42__y.pt", init)
    z = P1.logits(m, init["std"], X)
    s = z - z[:, [0]]
    p = torch.softmax(torch.tensor(z / T), 1).numpy()
    M = np.ones_like(C, bool)
    B = int(C.max(1).sum()) * 10 // 100
    nat = s.argmax(1)
    rep = AL.repair_overspend(s, C, M, B, ids, nat)
    fin = AL.allocate(s, C, M, B, ids).actions
    return {"mean_send_prob": float((1 - p[:, 0]).mean()), "max_paid_rel": float(s[:, 1:].max()), "T": T,
            "native_sends": int((nat > 0).sum()), "repair_sends": int((rep > 0).sum()), "final_sends": int((fin > 0).sum())}


# ---------------------------------------------------------------- 夹具自检（三个缺陷）
def _fixture_selfcheck() -> dict[str, bool]:
    out = {}
    with tempfile.TemporaryDirectory() as td:
        j = Path(td) / "a.jsonl"
        cred = UnsealCredential("r", "smoke", (0,), "a" * 64, "b" * 64, _verified=True)
        g = LabelGateV4("semi", "smoke", "r", "M6", unseal=cred, log_path=j)
        lab = pd.DataFrame({"row_id": np.array([1], np.int64), "y": [0]})
        g.read("eval", lambda: lab, expected_ids=np.array([1]), kind="truth", block=0)
        g.read("eval", lambda: lab, expected_ids=np.array([1]), kind="truth", block=0)
        AccessJournal(j).complete("evaluation")
        s = journal_summary(j)
        out["journal"] = s["recoveries"] == 1 and s["first_success_utc"] < s["completed_utc"] and not s["uncertain"]
    fx = pd.DataFrame([{"unit": "u", "method": "a", "value_dr": 0.1500, "value_truth": 0.1600},
                       {"unit": "u", "method": "b", "value_dr": 0.1505, "value_truth": 0.1599}])
    t = MT.contrast_table(fx, [("a", "b")])
    out["dr_truth_split"] = bool(t["sign_conflict"].iloc[0]) and len(MT.negative_results(t)) == 1
    s = np.zeros((100, 2))
    s[:, 1] = np.log(0.3 / 0.7)
    C = np.tile([0, 5], (100, 1))
    r = MT.reach_layers(s, C, np.ones_like(C, bool), B=250, row_id=np.arange(100), T=1.0)
    out["zero_reach_layers"] = abs(r["soft_send_prob"] - 0.3) < 1e-12 and r["final"]["category"] == "ZERO_PAID"
    return out


# ---------------------------------------------------------------- 阶段入口
def run_m1(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    checks, outputs, exc = [], [], []
    gate = LabelGateV4("semi", ctx.mode, ctx.run_id, "M1", log_path=rd / "access.jsonl")
    plan = D.generation_plan(cfg)

    t0 = time.perf_counter()
    gm: dict[str, Any] = {"files": {}, "items": [], "source": {"kind": "none"}}
    if plan:
        r = _gen(ctx)
        ctx.log(f"生成器退出码 {r.returncode}：{(r.stdout + r.stderr)[-1500:]}")
        if r.returncode != 0:
            raise AcceptanceError(f"数据生成器（独立进程）失败，退出码 {r.returncode}；重跑会从头原子重写，产物逐位一致")
        gm = load_json(rd / "gen_manifest.json")
        bad = [f for f, s in gm["files"].items() if sha256_file(rd / f) != s]
        outputs += [rd / f for f in gm["files"]] + [rd / "gen_manifest.json"]
        checks.append(ctx.check("M1.generator", "生成器独立进程完成；清单最后写，所有文件哈希一致",
                                {"files": len(gm["files"]), "items": len(gm["items"]), "bad": bad[:3]}, not bad, t0=t0,
                                evidence=rd / "gen_manifest.json"))
        t0 = time.perf_counter()
        v = _gen(ctx, "--verify")
        rep = json.loads(v.stdout.strip().splitlines()[-1]) if v.stdout.strip() else {"reproduced": False}
        checks.append(ctx.check("M1.reproduce", "第二个独立进程按同种重算第一块，文件逐位一致（换块换流由单测覆盖）",
                                rep, v.returncode == 0 and rep.get("reproduced"), t0=t0))

    hs = None
    if not cfg.synthetic and ctx.mode == "dev":
        t0 = time.perf_counter()
        hg = LabelGateV4("hillstrom", ctx.mode, ctx.run_id, "M1", log_path=rd / "access.jsonl")
        hs = _stage_hillstrom(ctx, hg)
        outputs += hs["files"]
        want = cfg.raw["data"]["hillstrom"]["partitions"]
        ok = all(hs["membership"].values()) and {p: hs["sizes"][p] for p in ("train", "model_valid")} == \
            {p: want[p] for p in ("train", "model_valid")} and hs["cal_select"] == [3200, 3200]
        checks.append(ctx.check("M1.hillstrom", "只读 train / model_valid / policy_valid（成员与顺序哈希等于 V2 清单），"
                                "policy_valid 按动作分层 seed 3101 拆 Cal / Select 各 3,200；旧 Test 无可达路径",
                                {"membership": hs["membership"], "sizes": hs["sizes"]}, ok, t0=t0))
        try:
            D.hillstrom_partition_path(ctx.data_root, load_v3("hillstrom"), "test")
            test_blocked = False
        except AccessDenied:
            test_blocked = True
        checks.append(ctx.check("M1.no_old_test", "Hillstrom 旧 Test 路径请求被拒绝；不读原始全表、不扫描目录",
                                test_blocked, test_blocked))

    # 切分与块
    t0 = time.perf_counter()
    splits = {"label": cfg.data_label, "items": {}}
    ok_parts, all_ids = True, []
    for it in gm["items"]:
        key = f"{it['dataset']}/b{it['block']}"
        sizes = it["partitions"]
        n = sum(sizes.values())
        want = {p: n * cfg.raw["data"]["semi"]["split_pct"][p] // 100 for p in D.PARTS[:-1]}
        ok_parts &= all(sizes[p] == want[p] for p in want)
        feats = {p: read_columns(rd / "data" / it["dataset"] / f"b{it['block']}" / "features" / f"{p}.parquet", ["row_id"])["row_id"]
                 .to_numpy(np.int64) for p in D.PARTS}
        allb = np.concatenate(list(feats.values()))
        ok_parts &= np.unique(allb).size == allb.size == n
        if it["dataset"] != "syn3":
            all_ids.append(allb)
        splits["items"][key] = {"n": n, "partitions": sizes, "sets_sha256": it["partition_sets_sha256"]}
    cross = np.concatenate(all_ids) if all_ids else np.array([], np.int64)
    cross_ok = np.unique(cross).size == cross.size
    p = rd / "splits.json"
    atomic_write_json(p, splits | {"blocks_disjoint": bool(cross_ok)})
    outputs.append(p)
    checks.append(ctx.check("M1.splits", "块内 Train / MV / Cal / Select / Eval = 60/10/5/5/20%，块内与块间交集为零",
                            {"items": len(gm["items"]), "within": bool(ok_parts), "across": bool(cross_ok)},
                            ok_parts and cross_ok, t0=t0, evidence=p))

    # 重排复算（只读 row_id 列）
    t0 = time.perf_counter()
    src = dict(gm["source"])
    if src.get("kind") != "synthetic_only" and src.get("kind") != "none":
        semi = cfg.raw["data"]["semi"]
        import pyarrow.parquet as pq
        ids = pq.read_table(ctx.data_root / semi["source_file"], columns=["row_id"]).column(0).to_numpy()
        perm = np.random.default_rng(cfg.primary_seed).permutation(ids)
        blocks = D.pool_blocks(perm, semi, src["blocks"])
        import hashlib
        same = all(hashlib.sha256(v.tobytes()).hexdigest() == src["block_sets_sha256"][str(b)] for b, v in blocks.items())
        try:
            D.check_pool_columns([*semi["columns"], "visit"])
            guard = False
        except AcceptanceError:
            guard = True
        checks.append(ctx.check("M1.source", f"投影读取 {semi['pool_rows']} 行源池（ID 唯一、只含 row_id + f0…f11），排除 V3 已用头部；"
                                "打乱输入重算块成员一致；禁止列读取被拦截",
                                {"pool_rows": src["pool_rows"], "blocks": src["blocks"], "reorder_same": bool(same),
                                 "forbidden_guard": guard, "dup_share": round(src["feature_row_duplicate_share"], 5)},
                                same and guard and src["ids_unique"] and src["blocks_disjoint"], t0=t0))
    else:
        checks.append(ctx.check("M1.source", "纯合成：不读真实路径，协变量由固定种子派生", src.get("kind"), ctx.data_root is None, t0=t0))
    if hs:
        src["hillstrom"] = {"membership": hs["membership"], "sizes": hs["sizes"]}
    p = rd / "source.json"
    atomic_write_json(p, src)
    outputs.append(p)

    # 世界与审计（可见标签经数据权限读取）
    t0 = time.perf_counter()
    sim = cfg.raw["simulation"]
    worlds = {"label": cfg.data_label, "definitions": {**{w: dict(v) for w, v in sim["worlds"].items()},
                                                     "T3": {"id": 9, "effects": "linear(三臂合成)", "propensity": ["1/3"] * 3}},
              "seed_rule": "SeedSequence((410, 模式码, 世界号, 块号, 流号))；动作流 1、结果流 2；模型种子与世界独立",
              "mode_code": sim["mode_codes"][ctx.mode], "blocks": {}}
    audit: dict[str, Any] = {"label": cfg.data_label, "items": {}}
    gate_ok = True
    for it in gm["items"]:
        b = it["block"]
        worlds["blocks"][str(b) if it["dataset"] != "syn3" else f"syn3/{b}"] = {"dataset": it["dataset"], "worlds": it["worlds"]}
        base = rd / "data" / it["dataset"] / f"b{b}"
        Xv = {pp: read_columns(base / "features" / f"{pp}.parquet", ["row_id", *D.FEATS]) for pp in D.VISIBLE}
        g = LabelGateV4(_ds_kind(it["dataset"]), ctx.mode, ctx.run_id, "M1", log_path=rd / "access.jsonl")
        for w in it["worlds"]:
            e = np.array([float(Fraction(x)) for x in world_spec(sim, w)["propensity"]])
            labs = [g.read(pp, lambda q=base / w / "labels" / f"{pp}.parquet": read_columns(q, ["row_id", "a", "y"]),
                           expected_ids=Xv[pp]["row_id"].to_numpy(), block=b) for pp in D.VISIBLE]
            lab = pd.concat(labs)
            X = pd.concat([Xv[pp] for pp in D.VISIBLE])[D.FEATS]
            srm = srm_test(np.bincount(lab["a"], minlength=it["k"]), e)
            smd = max_abs_smd(X, lab["a"].to_numpy(), it["k"])
            small = cfg.synthetic or len(lab) < 50_000
            w_ok = srm["p_value"] >= SRM_P and (small or smd["max_abs_smd"] <= SMD_LIMIT) and not X.isna().any().any()
            gate_ok &= w_ok
            audit["items"][f"{it['dataset']}/b{b}/{w}"] = {"n_visible": len(lab), "arm_share": (np.bincount(lab["a"], minlength=it["k"])
                                                                                               / len(lab)).tolist(),
                                                           "srm_p": srm["p_value"], "max_smd": smd["max_abs_smd"],
                                                           "y_rate": float(lab["y"].mean()), "smd_gate": not small}
    if hs:
        fr = pd.concat([hs["frames"][pp] for pp in ("train", "model_valid", "cal", "select")])
        srm = srm_test(np.bincount(fr["arm"], minlength=3), [1 / 3] * 3)
        smd = max_abs_smd(fr[hs["feats"]], fr["arm"].to_numpy(), 3)
        gate_ok &= srm["p_value"] >= SRM_P and smd["max_abs_smd"] <= SMD_LIMIT
        audit["items"]["hillstrom/b0/REAL"] = {"n_visible": len(fr), "srm_p": srm["p_value"], "max_smd": smd["max_abs_smd"],
                                              "label": cfg.raw["labels"]["hillstrom"]}
    for name, obj in (("worlds.json", worlds), ("data_audit.json", audit)):
        atomic_write_json(rd / name, obj)
        outputs.append(rd / name)
    checks.append(ctx.check("M1.audit", f"各块各世界可见行 SRM p≥{SRM_P}、无缺失（大样本另要求 SMD≤{SMD_LIMIT}）",
                            {k: round(v["srm_p"], 3) for k, v in list(audit["items"].items())[:6]}, gate_ok, t0=t0,
                            evidence=rd / "data_audit.json"))

    # 封存：训练进程读真值或 Eval 标签一律拒绝，底层读取 0 次；Eval 特征只含 ID 与 X
    t0 = time.perf_counter()
    calls, denied = 0, 0
    for part, kind in (("eval", "factual"), ("train", "truth"), ("eval", "truth"), ("select", "truth")):
        reader = mock.Mock()
        try:
            gate.read(part, reader, expected_ids=np.array([1]), kind=kind, block=0)
        except AccessDenied:
            denied += 1
        calls += reader.call_count
    eval_cols = {tuple(pd.read_parquet(q).columns) for q in rd.glob("data/**/features/eval.parquet")}
    leaked = [str(q.relative_to(rd)) for q in rd.glob("data/**/*.parquet") if q.stem == "eval" and "labels" in q.parts]
    ok = denied == 4 and calls == 0 and not leaked and all(c == ("row_id", *D.FEATS) for c in eval_cols)
    checks.append(ctx.check("M1.sealed", "μ* 与 Eval 的 A、Y 只在 sealed/；训练侧读取被拒绝且底层读取 0 次；Eval 只导出 ID 与 X",
                            {"denied": denied, "reader_calls": calls, "leaked": leaked, "eval_cols": [list(c) for c in eval_cols]},
                            ok, t0=t0))

    # 三个缺陷的夹具自检与勘误
    t0 = time.perf_counter()
    fx = _fixture_selfcheck()
    checks.append(ctx.check("M1.fixes", "访问事件日志（意图先落盘 / 恢复不覆盖）、*_dr 与 *_truth 分列、零 / 一 / 多付费臂与四层触达",
                            fx, all(fx.values()), t0=t0))
    t0 = time.perf_counter()
    text, facts = _errata(ctx)
    p = rd / "errata.md"
    atomic_write_text(p, text)
    outputs.append(p)
    if not facts["available"]:
        exc.append("V3.1 原树不可用：历史勘误标 HISTORY_UNAVAILABLE，只用夹具覆盖")
    checks.append(ctx.check("M1.errata", "V3 历史包只读核对并附勘误（首次访问时间、DR / 真值混用、零投放）",
                            {"available": facts["available"], "lag_s": facts.get("first_access_lag_s")}, True, t0=t0, evidence=p))
    p = rd / "access.jsonl"
    s = journal_summary(p) if p.exists() else {}
    checks.append(ctx.check("M1.access_log", "访问事件日志：意图与结果成对，无悬空意图",
                            {k: s.get(k) for k in ("n_intents", "n_success", "n_failed", "uncertain")},
                            bool(s) and not s["uncertain"] and s["n_intents"] == s["n_success"] + s["n_failed"], evidence=p if p.exists() else None))
    return StageResult(checks, outputs, summary=f"{len(gm['items'])} 个数据块 × 世界" + ("，Hillstrom 开发分区" if hs else ""),
                       exceptions=exc)
