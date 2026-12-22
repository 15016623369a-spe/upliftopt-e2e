"""M7 · 独立评价（--evaluate）。

阶段 A（本进程，持运行锁）：先验冻结签名；dev 不评价；Hillstrom 真实 Test 未经 H3 签收则等待判断（退出码 5）。
  只读 Test 的 ID 与 X，生成全部 Test 成本、公共评价器预测与各单元硬名单，另在 Select 上用重载的冻结模型重解名单
  （供复现核对），写 eval/ 并落哈希。禁止调整校准器、候选、预算或种子。
阶段 B（独立子进程 `python -m src.v3.evaluation attach`，核对父进程持锁）：再验冻结与名单哈希，经标签守卫接入
  A、Y 或仿真真值，计算 Test DR 价值、动作切换、机制差、Hillstrom Bootstrap 或半合成真值评分，并登记首次接入与恢复。
旧 Hillstrom Test 始终属于回顾性分析。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.v3 import allocation as AL
from src.v3 import baselines as BL
from src.v3 import bootstrap as BS
from src.v3 import costs as K
from src.v3 import direct as P1
from src.v3 import dr
from src.v3 import neural as NN
from src.v3 import oracle as OR
from src.v3.access import LabelGate
from src.v3.config import V3Config, load_config
from src.v3.crossfit import BoosterModel, ConstantModel
from src.v3.data import read_columns, v2_set_sha256
from src.v3.errors import AccessDenied, AcceptanceError, DependencyError, WaitUser
from src.v3.freeze import verify_freeze
from src.v3.matrix import enumerate_units, load_tree_head, primary_world
from src.v3.run import (REPO_ROOT, STAGES, RunContext, atomic_write_bytes, atomic_write_json, load_json, sha256_file,
                        utc_now, verify_stage)
from src.v3.stage_m1 import write_parquet

EVAL = "eval"
PRIMARY = ("D1-Implicit", "B4")
SECONDARY = [("P1", "B4"), ("D1-Implicit", "P1"), ("D1-Implicit", "D1-StopGrad")]
SMALL_BATCHES, BATCH_ROWS = 20, 40


# ---------------------------------------------------------------- 公共
def cfg_for_run(rd: Path) -> V3Config:
    rec = load_json(rd / "run.json")
    p = Path(rec["config"]["path"])
    p = p if p.is_absolute() else REPO_ROOT / p
    return load_config(rec["dataset"], p.parent)


def _real(cfg: V3Config, mode: str) -> bool:
    return cfg.mode_cfg(mode)["source"] == "real"


def _model_from_str(s: str):
    if s.startswith("{"):
        return ConstantModel(json.loads(s)["constant"])
    import lightgbm as lgb
    b = lgb.Booster(model_str=s)
    return BoosterModel(b, b.current_iteration())


def common_predict(rd: Path, world: str, outcome: str, k: int, X: np.ndarray) -> np.ndarray:
    files = sorted((rd / "models" / "common" / world / outcome).glob("fold*_A*.txt"))
    folds = {int(f.stem.split("_")[0][4:]) for f in files}
    m = np.zeros((X.shape[0], k))
    for f in files:
        arm = int(f.stem.split("_A")[1])
        m[:, arm] += _model_from_str(f.read_text()).predict(X)
    return m / len(folds)


def _test_features(rd: Path, cfg: V3Config, mode: str, data_root: str | None) -> pd.DataFrame:
    feats = cfg.raw["features"]
    if cfg.dataset == "hillstrom" and _real(cfg, mode):
        df = read_columns(Path(data_root) / cfg.raw["data"]["processed"]["test"], ["row_id", *feats])
    else:
        df = read_columns(rd / "sealed" / "features" / "test.parquet", ["row_id", *feats])
    df = df.sort_values("row_id").reset_index(drop=True)
    if v2_set_sha256(df["row_id"].to_numpy(np.int64)) != load_json(rd / "splits.json")["partitions"]["test"]["row_id_set_sha256"]:
        raise AcceptanceError("Test 成员与冻结切分清单不符")
    return df


class _Scorer:
    def __init__(self, rd: Path, locked: dict[str, Any]):
        self.rd, self.locked, self._init = rd, locked, {}

    def init(self, path: str) -> dict[str, Any]:
        if path not in self._init:
            self._init[path] = NN.load_init(self.rd / path)
        return self._init[path]

    def scores(self, row: pd.Series, X: np.ndarray) -> np.ndarray:
        m, files = row["method"], str(row["model_files"]).split(";")
        tree = m == "B4-Tree" or (m == "B4" and self.locked["B4"] != "B4-Neural")
        if tree:
            return load_tree_head(self.rd, files, self.locked["B4_Tree"].split("/")[1]).scores(X)
        init = self.init(row["init"])
        model = NN.model_from_init(init)
        model.load_state_dict(torch.load(self.rd / files[0], weights_only=True))
        model.eval()
        return P1.preference_scores(model, init["std"], X) if m == "P1" else NN.scores(model, init["std"], X)


def _costs(cfg: V3Config, scen: str, world: str, ids: np.ndarray, m_by_world: dict[str, np.ndarray]):
    t = cfg.raw["costs"]["tiered"].get(scen)
    proxy = None
    if t is not None and t["order"].startswith("proxy"):
        m = m_by_world[world]
        proxy = (m[:, 1:] - m[:, [0]]).max(1)
    return K.cost_matrix(cfg, scen, ids, proxy=proxy)


def _select_costs(rd: Path, cfg: V3Config, scen: str, world: str, k: int):
    from src.v3.matrix import cost_path, load_costs
    return load_costs(cost_path(rd, cfg, scen, world, "select"), k)


# ---------------------------------------------------------------- 阶段 A：只读 ID 与 X
def lists_phase(ctx: RunContext, cred) -> dict[str, Any]:
    cfg, rd, k = ctx.cfg, ctx.run_dir, ctx.cfg.n_actions
    ev = rd / EVAL
    fp = load_json(rd / "freeze" / "frozen_policy.json")
    locked = fp["hashed"]["decision_rules"]["locked"]
    feat = _test_features(rd, cfg, ctx.mode, ctx.identity.get("data_root"))
    ids = feat["row_id"].to_numpy(np.int64)
    X = feat[cfg.raw["features"]].to_numpy(np.float64)
    sel_feat = read_columns(rd / "data" / "features" / "select.parquet", ["row_id", *cfg.raw["features"]])
    sel_ids, Xs = sel_feat["row_id"].to_numpy(np.int64), sel_feat[cfg.raw["features"]].to_numpy(np.float64)
    mx = pd.read_csv(rd / "experiment_matrix.csv")
    ok = mx[mx["status"] == "OK"]
    worlds = sorted(set(ok["world"]))
    outcomes = ["y"] + (["y2"] if cfg.dataset == "hillstrom" else [])
    m_test, written = {}, {}
    for w in worlds:
        for out in outcomes:
            m = common_predict(rd, w, out, k, X)
            if out == "y":
                m_test[w] = m
            # 公共评价器一致性：重载模型在 Select 上必须复现 M2 的预测
            ms = common_predict(rd, w, out, k, Xs)
            ref = read_columns(rd / "nuisance" / w / out / "select.parquet", [f"m_A{j}" for j in range(k)]).to_numpy()
            if not np.allclose(ms, ref, rtol=0, atol=1e-9):
                raise AcceptanceError(f"公共评价器重载后与 M2 预测不一致：{w}/{out}")
            df = pd.DataFrame(m, columns=[f"m_A{j}" for j in range(k)])
            df.insert(0, "row_id", ids)
            written[f"nuisance_test/{w}_{out}.parquet"] = write_parquet(ev / "nuisance_test" / f"{w}_{out}.parquet", df)
    scorer = _Scorer(rd, locked)
    lists, sel_lists, solver, units, prim_scores = [], [], [], {}, {}
    batches = None
    batch_rows = []
    cost_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for unit, g in ok.groupby("unit", sort=True):
        r0 = g.iloc[0]
        scen, w, q = r0["scenario"], r0["world"], int(r0["q_pct"])
        if (scen, w) not in cost_cache:
            C, M = _costs(cfg, scen, w, ids, m_test)
            cost_cache[(scen, w)] = (C, M)
            tab = pd.DataFrame(C, columns=[f"c_A{j}" for j in range(k)])
            tab.insert(0, "row_id", ids)
            written[f"test_costs/{scen}__{w}.parquet"] = write_parquet(ev / "test_costs" / f"{scen}__{w}.parquet", tab)
        C, M = cost_cache[(scen, w)]
        B = K.budget_points(K.bmax(C, M), q)
        sid, Cs, Ms = _select_costs(rd, cfg, scen, w, k)
        Bs = K.budget_points(K.bmax(Cs, Ms), q)
        units[unit] = {"scenario": scen, "world": w, "q_pct": q, "seed": int(r0["seed"]), "layer": r0["layer"],
                       "budget": B, "bmax": K.bmax(C, M), "is_primary": bool(r0["is_primary"])}
        if batches is None:
            batches = OR.small_batch_rows(ids.size, SMALL_BATCHES, BATCH_ROWS, ctx.seed)
        for _, row in g.iterrows():
            s = scorer.scores(row, X)
            r = AL.allocate(s, C, M, B, ids)
            if r.status != "FEASIBLE":
                raise AcceptanceError(f"{unit}/{row['method']} Test 名单不可行")
            AL.recompute(r.actions, s, C, M)
            lists.append(pd.DataFrame({"unit": unit, "method": row["method"], "row_id": ids, "action": r.actions,
                                       "cost": C[np.arange(ids.size), r.actions]}))
            solver.append({"unit": unit, "method": row["method"], **r.summary()})
            rs = AL.allocate(scorer.scores(row, Xs), Cs, Ms, Bs, sid)
            sel_lists.append(pd.DataFrame({"unit": unit, "method": row["method"], "row_id": sid, "action": rs.actions}))
            if r0["is_primary"]:
                prim_scores[row["method"]] = s
            for j, idx in enumerate(batches):
                batch_rows.append(pd.DataFrame({"unit": unit, "method": row["method"], "batch": j, "row_id": ids[idx],
                                                **{f"s_A{a}": s[idx, a] for a in range(k)}}))
    # 主单元诊断：A0 全不投、统一组合、分群（Hillstrom）、B4 最佳单动作（同一绝对 B）
    pu = next(u for u, v in units.items() if v["is_primary"])
    w0 = units[pu]["world"]
    C, M = cost_cache[(units[pu]["scenario"], w0)]
    B = units[pu]["budget"]
    gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M7", log_path=rd / "access" / "M7.jsonl")
    tr_ids = read_columns(rd / "data" / "features" / "train.parquet", ["row_id"])["row_id"].to_numpy(np.int64)
    tl = gate.read("train", lambda: read_columns(rd / "data" / w0 / "labels" / "train.parquet", ["row_id", "a", "y"]),
                   expected_ids=tr_ids)
    diag = {"A0_none": np.zeros(ids.size, np.int64)}
    uni = BL.uniform_scores(tl["a"].to_numpy(), tl["y"].to_numpy(), k=k, n=ids.size)
    diag["uniform"] = AL.allocate(uni, C, M, B, ids).actions
    if cfg.dataset == "hillstrom":
        fi = {f: i for i, f in enumerate(cfg.raw["features"])}
        Xtr = read_columns(rd / "data" / "features" / "train.parquet", cfg.raw["features"]).to_numpy(np.float64)
        seg = BL.segment_scores(BL.segment_groups(Xtr[:, fi["mens"]], Xtr[:, fi["womens"]]), tl["a"].to_numpy(),
                                tl["y"].to_numpy(), BL.segment_groups(X[:, fi["mens"]], X[:, fi["womens"]]), k=k)
        diag["segment"] = AL.allocate(seg, C, M, B, ids).actions
    var = load_json(rd / "m3_summary.json")["B4_best_single"]
    diag["B4_best_single"] = AL.allocate(prim_scores["B4"], C, BL.restrict(M, [0, int(var.split("A")[-1])]), B, ids).actions
    for name, a in diag.items():
        lists.append(pd.DataFrame({"unit": pu, "method": f"diag:{name}", "row_id": ids, "action": a,
                                   "cost": C[np.arange(ids.size), a]}))
    lists_df = pd.concat(lists, ignore_index=True)
    written["lists.parquet"] = write_parquet(ev / "lists.parquet", lists_df)
    written["select_lists.parquet"] = write_parquet(ev / "select_lists.parquet", pd.concat(sel_lists, ignore_index=True))
    ps = pd.DataFrame({"row_id": ids})
    for m, s in prim_scores.items():
        for a in range(k):
            ps[f"{m}|s_A{a}"] = s[:, a]
    written["primary_scores.parquet"] = write_parquet(ev / "primary_scores.parquet", ps)
    written["oracle_batches.parquet"] = write_parquet(ev / "oracle_batches.parquet", pd.concat(batch_rows, ignore_index=True))
    spent = lists_df.groupby(["unit", "method"])["cost"].sum()
    over = int(sum(int(v) > units[u]["budget"] for (u, _), v in spent.items()))
    man = {"created_utc": utc_now(), "frozen_sha256": cred.frozen_policy_sha256, "protocol_sha256": cred.protocol_sha256,
           "n_test": int(ids.size), "test_ids_set_sha256": v2_set_sha256(ids), "units": units, "primary_unit": pu,
           "overspend_lists": over, "solver": solver, "files": {k_: sha256_file(v) for k_, v in written.items()},
           "lists_sha256": sha256_file(ev / "lists.parquet"), "phase": "A：只读 Test 的 ID 与 X"}
    return man


# ---------------------------------------------------------------- 入口（父进程）
def run_evaluate(ctx: RunContext) -> int:
    cfg, rd = ctx.cfg, ctx.run_dir
    if ctx.mode == "dev":
        raise AccessDenied("dev 只用开发数据，禁止访问 Test；评价只在 smoke（合成）或 full 运行")
    for s in STAGES[:7]:
        st, problems = verify_stage(rd, s)
        if st != "PASS" or problems:
            raise AcceptanceError(f"评价前 M0–M6 必须全部 PASS：{s} {st} {problems}")
    cred = verify_freeze(rd, cfg)
    fp = load_json(rd / "freeze" / "frozen_policy.json")
    if fp["h3_required"] and not cred.signoff:
        raise WaitUser("H3：Hillstrom 旧 Test 本轮首次回放前需负责人确认冻结单（scripts/v3_signoff.py），评价未开始")
    ev = rd / EVAL
    prev = load_json(ev / "lists_manifest.json") if (ev / "lists_manifest.json").exists() else None
    man = lists_phase(ctx, cred)
    if prev is not None and prev["lists_sha256"] != man["lists_sha256"]:
        raise AcceptanceError("恢复评价时重新生成的名单与首次评价不一致，拒绝；须封存原运行并新建运行")
    if prev is not None:
        man["created_utc"] = prev["created_utc"]
    atomic_write_json(ev / "lists_manifest.json", man)
    ctx.log(f"评价阶段 A 完成：名单 {man['lists_sha256'][:16]}，超支名单 {man['overspend_lists']}", "runner")
    cmd = [sys.executable, "-m", "src.v3.evaluation", "attach", "--run-dir", str(rd)]
    r = subprocess.run(cmd, cwd=REPO_ROOT, env=os.environ.copy(), capture_output=True, text=True)
    ctx.log(f"评价阶段 B 退出码 {r.returncode}：{(r.stdout + r.stderr)[-2000:]}", "runner")
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise AcceptanceError(f"接标签的独立进程失败（退出码 {r.returncode}）")
    print(r.stdout.strip())
    return 0


# ---------------------------------------------------------------- 阶段 B：独立进程接入标签
def _gamma(m, lab, e_vec, outcome):
    A = lab["a"].to_numpy(np.int64)
    return dr.gamma(m, A, lab[outcome].to_numpy(np.float64), np.tile(e_vec, (A.size, 1))), A


def attach(rd: Path) -> int:
    rd = Path(rd)
    rec = load_json(rd / "run.json")
    holder = json.loads((rd / ".lock").read_text())["pid"] if (rd / ".lock").exists() else None
    if holder != os.getppid():
        raise AcceptanceError("接标签进程必须由持有运行锁的评价进程启动")
    cfg = cfg_for_run(rd)
    mode, run_id, k = rec["mode"], rec["run_id"], cfg.n_actions
    cred = verify_freeze(rd, cfg)
    ev = rd / EVAL
    man = load_json(ev / "lists_manifest.json")
    for name, sha in man["files"].items():
        if sha256_file(ev / name) != sha:
            raise AcceptanceError(f"评价名单文件被改动：{name}")
    gate = LabelGate(cfg.dataset, mode, run_id, "M7", freeze=cred, log_path=rd / "access" / "M7.jsonl",
                     data_root=Path(rec["data_root"]) if rec["data_root"] else None)
    lists = read_columns(ev / "lists.parquet", ["unit", "method", "row_id", "action", "cost"])
    amap = load_json(rd / "action_map.json")
    units = man["units"]
    pu = man["primary_unit"]
    worlds = sorted({u["world"] for u in units.values()})
    outcomes = ["y"] + (["y2"] if cfg.dataset == "hillstrom" else [])
    ids = read_columns(ev / f"nuisance_test/{worlds[0]}_y.parquet", ["row_id"])["row_id"].to_numpy(np.int64)
    real = cfg.dataset == "hillstrom" and _real(cfg, mode)
    G, A_by, mu = {}, {}, {}
    for w in worlds:
        if real:
            path = Path(rec["data_root"]) / cfg.raw["data"]["processed"]["test"]
            lab = gate.read("test", lambda: read_columns(path, ["row_id", "arm", "visit", "conversion"]).rename(
                columns={"arm": "a", "visit": "y", "conversion": "y2"}), expected_ids=ids)
        else:
            cols = ["row_id", "a", "y"] + (["y2"] if "y2" in outcomes else [])
            lab = gate.read("test", lambda w_=w: read_columns(rd / "sealed" / w_ / "labels" / "test.parquet", cols),
                            expected_ids=ids)
        e_vec = np.array([float(Fraction(p)) for p in amap["propensity_by_world"][w]])
        for out in outcomes:
            m = read_columns(ev / f"nuisance_test/{w}_{out}.parquet", [f"m_A{j}" for j in range(k)]).to_numpy()
            G[(w, out)], A_by[w] = _gamma(m, lab, e_vec, out)
            G[(w, out, "m")] = m
            G[(w, out, "y")] = lab[out].to_numpy(np.float64)
        if cfg.dataset != "hillstrom":
            tr = gate.read("test", lambda w_=w: read_columns(rd / "sealed" / w_ / "truth" / "test.parquet",
                                                             ["row_id", *[f"mu_A{j}" for j in range(k)]]),
                           expected_ids=ids, kind="truth")
            mu[w] = tr[[f"mu_A{j}" for j in range(k)]].to_numpy(np.float64)
    rows = np.arange(ids.size)

    # Select 复现：重载冻结模型在 Select 上的名单，硬 DR 必须等于 M6 记录
    mx = pd.read_csv(rd / "experiment_matrix.csv").set_index(["unit", "method"])
    sl = read_columns(ev / "select_lists.parquet", ["unit", "method", "row_id", "action"])
    sel_ids = read_columns(rd / "data" / "features" / "select.parquet", ["row_id"])["row_id"].to_numpy(np.int64)
    Gsel, worst = {}, 0.0
    for w in worlds:
        lab = gate.read("select", lambda w_=w: read_columns(rd / "data" / w_ / "labels" / "select.parquet", ["row_id", "a", "y"]),
                        expected_ids=sel_ids)
        e_vec = np.array([float(Fraction(p)) for p in amap["propensity_by_world"][w]])
        m = read_columns(rd / "nuisance" / w / "y" / "select.parquet", [f"m_A{j}" for j in range(k)]).to_numpy()
        Gsel[w] = _gamma(m, lab, e_vec, "y")[0]
    for (unit, method), g in sl.groupby(["unit", "method"]):
        a = g.set_index("row_id").loc[sel_ids, "action"].to_numpy()
        v = float(Gsel[units[unit]["world"]][np.arange(sel_ids.size), a].mean())
        worst = max(worst, abs(v - float(mx.loc[(unit, method), "select_dr"])))
    if worst > 1e-9:
        raise AcceptanceError(f"重载的冻结模型未复现 M6 的 Select 结果（最大差 {worst:.3g}）")

    # Test 策略价值
    pv, acts = [], {}
    for (unit, method), g in lists.groupby(["unit", "method"], sort=True):
        u = units[unit]
        a = g.set_index("row_id").loc[ids, "action"].to_numpy()
        acts[(unit, method)] = a
        for out in (["y"] if unit != pu else outcomes):
            Gw = G[(u["world"], out)]
            P = dr.onehot(a, k)
            E = np.tile(np.array([float(Fraction(p)) for p in amap["propensity_by_world"][u["world"]]]), (ids.size, 1))
            est = dr.estimates(P, G[(u["world"], out, "m")], A_by[u["world"]], G[(u["world"], out, "y")], E)
            dg = dr.diagnostics(P, A_by[u["world"]], G[(u["world"], out, "y")], E)
            spend = int(g["cost"].sum())
            pv.append({"unit": unit, "layer": u["layer"], "world": u["world"], "scenario": u["scenario"], "q_pct": u["q_pct"],
                       "seed": u["seed"], "outcome": out, "method": method, "n": int(ids.size), "budget": u["budget"],
                       "spend": spend, "slack": u["budget"] - spend, "overspend": spend > u["budget"],
                       "dr_value": est["dr"], "dm_value": est["dm"], "ipw_value": est["ipw"], "matches": dg["matches"],
                       "ess": dg["ess"], "single_paid_arm": BL.single_paid_arm(a),
                       **{f"share_A{j}": float(np.mean(a == j)) for j in range(k)}})
    pv_df = pd.DataFrame(pv)
    atomic_write_bytes(ev / "policy_value.csv", pv_df.to_csv(index=False).encode())

    # 动作切换（主单元 B4 → D1-Implicit）与机制差（各单元描述性）
    w0 = units[pu]["world"]
    Cp = read_columns(ev / f"test_costs/{units[pu]['scenario']}__{w0}.parquet", [f"c_A{j}" for j in range(k)]).to_numpy(np.int64)
    sw = BL.switch_table(acts[(pu, "B4")], acts[(pu, "D1-Implicit")], Cp, G[(w0, "y")], k=k)
    atomic_write_bytes(ev / "action_switch.csv", sw.to_csv(index=False).encode())
    mrows = []
    for unit, u in units.items():
        Gw = G[(u["world"], "y")]
        val = {m: float(Gw[rows, acts[(unit, m)]].mean()) for m in ("B4", "P1", "D1-StopGrad", "D1-Implicit")
               if (unit, m) in acts}
        act_rate = mx.loc[(unit, "D1-Implicit"), "activation_rate"] if (unit, "D1-Implicit") in mx.index else None
        mrows.append({"unit": unit, "layer": u["layer"], "world": u["world"], "scenario": u["scenario"], "q_pct": u["q_pct"],
                      "seed": u["seed"], "D1_minus_StopGrad_per_1000": 1000 * (val["D1-Implicit"] - val["D1-StopGrad"]),
                      "D1_minus_B4_per_1000": 1000 * (val["D1-Implicit"] - val["B4"]),
                      "P1_minus_B4_per_1000": 1000 * (val["P1"] - val["B4"]),
                      "D1_minus_P1_per_1000": 1000 * (val["D1-Implicit"] - val["P1"]),
                      "list_differs_share": float(np.mean(acts[(unit, "D1-Implicit")] != acts[(unit, "D1-StopGrad")])),
                      "train_activation_rate": act_rate, "inference": "primary" if unit == pu else "descriptive"})
    atomic_write_bytes(ev / "mechanism.csv", pd.DataFrame(mrows).to_csv(index=False).encode())

    # Hillstrom：主单元四个预登记差的配对 Bootstrap；半合成：真值评分
    reps = int(cfg.mode_cfg(mode)["bootstrap_reps"])
    if cfg.dataset == "hillstrom":
        ps = read_columns(ev / "primary_scores.parquet",
                          ["row_id", *[f"{m}|s_A{a}" for m in ("B4", "P1", "D1-StopGrad", "D1-Implicit") for a in range(k)]])
        sc = {m: ps[[f"{m}|s_A{a}" for a in range(k)]].to_numpy() for m in ("B4", "P1", "D1-StopGrad", "D1-Implicit")}
        Mp = np.ones_like(Cp, bool)
        bs = BS.paired_bootstrap(G[(w0, "y")], sc, Cp, Mp, ids, q=units[pu]["q_pct"], contrasts=[PRIMARY, *SECONDARY],
                                 reps=reps, seed=units[pu]["seed"])
        draws = bs.pop("_draws")
        sec = [f"{a}-{b}" for a, b in SECONDARY]
        adj = BS.holm([bs["contrasts"][c]["p_value"] for c in sec])
        for c, p in zip(sec, adj):
            bs["contrasts"][c]["p_holm"] = p
        bs |= {"applicable": True, "primary": f"{PRIMARY[0]}-{PRIMARY[1]}", "secondary_family": sec, "unit": pu}
        atomic_write_json(ev / "bootstrap.json", bs)
        atomic_write_bytes(ev / "bootstrap_draws.csv", pd.DataFrame(draws, columns=list(bs["contrasts"])).to_csv(index=False).encode())
    else:
        atomic_write_json(ev / "bootstrap.json", {"applicable": False, "reason": "半合成以已知真值评价（oracle.csv）；配对 Bootstrap 只用于 Hillstrom 主场景主种子"})
        ob = read_columns(ev / "oracle_batches.parquet", ["unit", "method", "batch", "row_id", *[f"s_A{a}" for a in range(k)]])
        batches = OR.small_batch_rows(ids.size, SMALL_BATCHES, BATCH_ROWS, cfg.primary_seed)
        orows = []
        for (unit, method), a in acts.items():
            if method.startswith("diag:"):
                continue
            u = units[unit]
            C = read_columns(ev / f"test_costs/{u['scenario']}__{u['world']}.parquet", [f"c_A{j}" for j in range(k)]).to_numpy(np.int64)
            g = ob[(ob.unit == unit) & (ob.method == method)]
            bsc = [g[g.batch == j][[f"s_A{x}" for x in range(k)]].to_numpy() for j in range(len(batches))]
            r = OR.oracle_unit(mu[u["world"]], None, G[(u["world"], "y")], C, np.ones_like(C, bool), ids, q=u["q_pct"],
                               actions=a, batches=batches, batch_scores=bsc, seed=cfg.primary_seed)
            r.pop("_actions")
            orows.append({"unit": unit, "layer": u["layer"], "world": u["world"], "scenario": u["scenario"],
                          "q_pct": u["q_pct"], "seed": u["seed"], "method": method, **r})
        od = pd.DataFrame(orows)
        zero = od[od.world == "G0"]
        if len(zero) and (zero["true_minus_reference_per_1000"].abs().max() > 1e-9 or zero["regret_high_per_1000"].abs().max() > 1e-9):
            raise AcceptanceError("G0 零效应世界的真值差或遗憾不为零")
        atomic_write_bytes(ev / "oracle.csv", od.to_csv(index=False).encode())

    la_path = ev / "label_access.json"
    la = load_json(la_path) if la_path.exists() else {"first_access_utc": utc_now(), "recoveries": []}
    if la_path.exists():
        la["recoveries"].append({"time_utc": utc_now(), "lists_sha256": man["lists_sha256"]})
    atomic_write_json(la_path, la)
    outs = ["policy_value.csv", "action_switch.csv", "mechanism.csv", "bootstrap.json"] + \
        (["bootstrap_draws.csv"] if cfg.dataset == "hillstrom" else ["oracle.csv"])
    atomic_write_json(ev / "eval_manifest.json", {"lists_sha256": man["lists_sha256"], "frozen_sha256": cred.frozen_policy_sha256,
                                                  "files": {**{f: sha256_file(ev / f) for f in outs},
                                                            **{f: s for f, s in man["files"].items()},
                                                            "lists_manifest.json": sha256_file(ev / "lists_manifest.json")},
                                                  "select_reproduction_max_diff": worst, "phase": "B：独立进程接入标签"})
    print(f"[evaluate] 完成：{len(pv_df)} 行策略价值，Select 复现最大差 {worst:.2e}")
    return 0


def _main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["attach"])
    p.add_argument("--run-dir", required=True)
    ns = p.parse_args()
    try:
        return attach(Path(ns.run_dir))
    except (AcceptanceError, DependencyError) as e:
        print(f"[attach] {type(e).__name__}: {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(_main())
