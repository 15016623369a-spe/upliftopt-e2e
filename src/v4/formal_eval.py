"""正式解封（独立进程）：`python -m src.v4.formal_eval --run-dir <运行目录>`

先核验（verify_before_unseal，早于任何标签读取）：父进程持有运行锁；冻结文件、签收文件（绑定 run_id / 协议哈希 / 冻结哈希 /
负责人答复）、名单、分数、权重、软分配、公共预测与成本表哈希，以及三者 ID 序列一致；
全部通过才构造解封凭据，按块接入正式 Eval 的 A、Y 与 μ*（按 ID 严格一对一 join）。只写汇总表，不回传标签或真值。
V = 1000 × meanᵢ μ*ᵢ,hᵢ；主差 d_r = mean_q(V_MB-Gap − V_B4-Neural)，q ∈ {8, 22, 40}；配对 t 区间；10,000 次整行重抽（seed 4107）只作敏感性；
次要族四项双侧配对 t + Holm；真值分配下界 L、上界 U 与策略 W 的遗憾界；20 个 40 人小批 MILP 精确遗憾；动作切换分解。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.v3 import allocation as AL3
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError, V3Error
from src.v3.run import atomic_write_json, load_json, sha256_file
from src.v4 import allocator as AV
from src.v4 import baselines as BV
from src.v4 import protocol as PR
from src.v4.access import AccessJournal, LabelGateV4, UnsealCredential
from src.v4.methods import e_vec
from src.v4.nuisance import gamma_g

TOL = 1e-9
SINGLE = {"B4-Neural-single": "B4-Neural", "MB-Gap-single": "MB-Gap"}


def _cfg(rd: Path) -> Any:
    from src.v4.datagen import _cfg as c
    return c(rd)


def clean(o: Any) -> Any:
    """JSON 不接受 NaN / Inf：一律写成 null。"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def paired(d: np.ndarray) -> dict[str, Any]:
    d = np.asarray(d, float)
    R = int(d.size)
    mean = float(d.mean()) if R else float("nan")
    sd = float(d.std(ddof=1)) if R > 1 else float("nan")
    if R < 2 or not np.isfinite(sd) or sd == 0.0:
        return {"R": R, "mean": mean, "sd": sd, "se": None, "t_crit": None, "ci": [mean, mean], "t": None, "p": None,
                "degenerate": True}
    se = sd / np.sqrt(R)
    tc = float(stats.t.ppf(0.975, R - 1))
    tt = mean / se
    return {"R": R, "mean": mean, "sd": sd, "se": float(se), "t_crit": tc, "ci": [mean - tc * se, mean + tc * se], "t": float(tt),
            "p": float(2 * stats.t.sf(abs(tt), R - 1)), "degenerate": False}


def resample(d: np.ndarray, reps: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(reps, d.size))
    m = d[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm(ps: list[float | None]) -> list[float]:
    p = np.array([1.0 if x is None else float(x) for x in ps])
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = p.size
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj.tolist()


def conclusion(r: dict[str, Any]) -> str:
    if r["degenerate"]:
        return "退化（配对差方差为零）"
    lo, hi = r["ci"]
    if hi < 0:
        return "退化"
    if lo > 0:
        return "仅支持该仿真环境平均改善"
    return "证据不足"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    rd = Path(ap.parse_args().run_dir)
    lockf = rd / ".lock"
    if not lockf.exists() or json.loads(lockf.read_text())["pid"] != os.getppid():
        print("[formal_eval] 必须由持有运行锁的进程启动", file=sys.stderr)
        return 4
    try:
        evaluate(rd)
        return 0
    except V3Error as e:
        print(f"[formal_eval] {type(e).__name__}: {e}", file=sys.stderr)
        return e.exit_code


def cost_rel(cfg: Any, ds: str, b: int, sc: str, w: str) -> str:
    """成本表在 costs/ 下的相对键；代理情景（S2 / S3）按世界分表。"""
    proxy = cfg.raw["costs"]["tiered"].get(sc, "").startswith("proxy")
    return f"{ds}/b{b}/{sc}/{w}/eval" if proxy else f"{ds}/b{b}/{sc}/eval"


def verify_before_unseal(rd: Path) -> dict[str, Any]:
    """读取任何 Eval 标签或真值之前的全部核验；任一项失败即抛 AcceptanceError，不构造解封凭据。

    覆盖：签收与冻结、协议与候选锁、单元表、名单、权重、分数、软分配、公共预测、成本表的哈希，
    以及名单、成本表、公共预测三者的 ID 序列逐块一致且唯一。
    """
    run = load_json(rd / "run.json")
    cfg = _cfg(rd)
    lm = load_json(rd / "formal" / "lists_manifest.json")
    fz = rd / lm["freeze_dir"]
    ver = PR.verify_signoff(fz, Path(lm["approval"]), run["run_id"], home=rd.parents[3], allow_simulated=run["mode"] == "smoke")

    def hashed(entries: dict[str, Any]) -> bool:
        return bool(entries) and all((rd / v["path"]).is_file() and sha256_file(rd / v["path"]) == v["sha256"] for v in entries.values())

    P = yaml.safe_load((fz / "protocol.yaml").read_text(encoding="utf-8"))
    chk: dict[str, bool] = {"signoff_and_freeze": True}
    chk["signoff_matches_lists_manifest"] = ver["signoff_sha256"] == lm["approval_sha256"] and \
        ver["freeze"]["protocol_sha256"] == lm["protocol_sha256"] and ver["freeze"]["frozen_sha256"] == lm["frozen_sha256"]
    chk["protocol_lock"] = P["lock_sha256"] == lm["lock_sha256"]
    chk["cells_hash"] = sha256_file(rd / lm["cells_file"]) == lm["cells_sha256"]
    for name in ("lists", "models", "scores", "soft", "nuisance"):
        chk[f"{name}_hash"] = hashed(lm.get(name, {}))
    cman = load_json(rd / lm["costs_manifest"])["entries"]
    need: dict[int, set[str]] = {}
    if chk["cells_hash"]:
        cells = pd.read_csv(rd / lm["cells_file"])
        for b, sc, w in cells[["block", "scenario", "world"]].drop_duplicates().itertuples(index=False):
            need.setdefault(int(b), set()).add(cost_rel(cfg, lm["lists"][str(b)]["dataset"], int(b), sc, w))
    rels = sorted(r for v in need.values() for r in v)
    chk["costs_hash"] = bool(rels) and all(r in cman and (rd / "costs" / f"{r}.parquet").is_file()
                                           and sha256_file(rd / "costs" / f"{r}.parquet") == cman[r]["sha256"] for r in rels)
    chk["ids_consistent"] = False
    if all(chk[k] for k in ("lists_hash", "nuisance_hash", "costs_hash")):
        same = True
        for b, rs in need.items():
            ids = np.load(rd / lm["lists"][str(b)]["path"])["ids"]
            same &= np.unique(ids).size == ids.size
            paths = [rd / "costs" / f"{r}.parquet" for r in rs] + [rd / v["path"] for v in lm["nuisance"].values() if int(v["block"]) == b]
            same &= all(np.array_equal(read_columns(p, ["row_id"])["row_id"].to_numpy(np.int64), ids) for p in paths)
        chk["ids_consistent"] = bool(same)
    if not all(chk.values()):
        raise AcceptanceError(f"解封前核验失败：{[k for k, v in chk.items() if not v]}，拒绝解封")
    return {"run": run, "cfg": cfg, "lm": lm, "fz": fz, "P": P, "checks": chk}


def evaluate(rd: Path) -> None:
    t0 = time.perf_counter()
    pre = verify_before_unseal(rd)
    run, cfg, lm, fz, P, vchk = (pre[k] for k in ("run", "cfg", "lm", "fz", "P", "checks"))
    sealed_at = dt.datetime.fromtimestamp((rd / "formal" / "lists_manifest.json").stat().st_mtime, dt.timezone.utc)
    cred = UnsealCredential(run["run_id"], run["mode"], tuple(int(b) for b in P["blocks"]), lm["protocol_sha256"],
                            lm["frozen_sha256"], lm["approval_sha256"], _verified=True)
    cells = pd.read_csv(rd / lm["cells_file"])
    k = 5
    Dg = P["diagnostics"]
    first = P["blocks"][:Dg["first_blocks"]]
    pv_rows, orc_rows, sw_rows, small_rows, stress_rows = [], [], [], [], []
    join_ok = True

    def costs(ds: str, b: int, sc: str, w: str, ids: np.ndarray) -> np.ndarray:
        rel = cost_rel(cfg, ds, b, sc, w)                                # 哈希已在解封前核验
        t = read_columns(rd / "costs" / f"{rel}.parquet", ["row_id", *[f"c_A{j}" for j in range(k)]])
        if not np.array_equal(t["row_id"].to_numpy(np.int64), ids):
            raise AcceptanceError(f"成本表 {rel} 与名单行序不一致")
        return t[[f"c_A{j}" for j in range(k)]].to_numpy(np.int64)

    for b in P["blocks"]:
        L = lm["lists"][str(b)]
        ds = L["dataset"]
        z = np.load(rd / L["path"])
        ids, acts = z["ids"], z["actions"].astype(np.int64)
        gate = LabelGateV4("synthetic" if ds.startswith("syn") else "semi", run["mode"], run["run_id"], "M6", unseal=cred,
                           log_path=rd / "access.jsonl")
        cb = cells[cells.block == b]
        worlds = sorted(set(cb.world) | ({"Gneg"} if b in first else set()))
        W: dict[str, dict[str, np.ndarray]] = {}
        for w in worlds:
            tru = gate.read("eval", lambda w_=w: read_columns(rd / "sealed" / ds / f"b{b}" / w_ / "truth" / "eval.parquet",
                                                               ["row_id", *[f"mu_A{j}" for j in range(k)]]),
                            expected_ids=ids, kind="truth", block=b)
            lab = gate.read("eval", lambda w_=w: read_columns(rd / "sealed" / ds / f"b{b}" / w_ / "labels" / "eval.parquet",
                                                               ["row_id", "a", "y"]), expected_ids=ids, kind="factual", block=b)
            join_ok &= np.array_equal(tru["row_id"].to_numpy(np.int64), ids) and np.array_equal(lab["row_id"].to_numpy(np.int64), ids)
            nu = read_columns(rd / "nuisance" / ds / f"b{b}" / w / "y" / "eval.parquet", ["row_id", *[f"m_A{j}" for j in range(k)]])
            if not np.array_equal(nu["row_id"].to_numpy(np.int64), ids):
                raise AcceptanceError("公共预测与名单行序不一致")
            mu = tru[[f"mu_A{j}" for j in range(k)]].to_numpy(float)
            A, Y = lab["a"].to_numpy(np.int64), lab["y"].to_numpy(float)
            m = nu[[f"m_A{j}" for j in range(k)]].to_numpy(float)
            E = np.tile(e_vec(cfg, w, k), (ids.size, 1))
            G, _ = gamma_g(m, A, Y, E)
            W[w] = {"mu": mu, "A": A, "Y": Y, "m": m, "E": E, "G": G}
        n = ids.size
        rows_ = np.arange(n)
        Cc: dict[tuple[str, str], np.ndarray] = {}
        oracle_cache: dict[tuple, dict[str, Any]] = {}

        def V(w: str, a: np.ndarray) -> dict[str, float]:
            x = W[w]
            hit = x["A"] == a
            return {"v_truth": 1000 * float(x["mu"][rows_, a].mean()), "v_dr": 1000 * float(x["G"][rows_, a].mean()),
                    "v_dm": 1000 * float(x["m"][rows_, a].mean()),
                    "v_ipw": 1000 * float((hit * x["Y"] / x["E"][rows_, x["A"]]).mean())}

        a0 = np.zeros(n, dtype=np.int64)
        for c in cb.itertuples(index=False):
            a = acts[c.row]
            if a.size != n:
                join_ok = False
            if (c.scenario, c.world) not in Cc:
                Cc[(c.scenario, c.world)] = costs(ds, b, c.scenario, c.world, ids)
            C = Cc[(c.scenario, c.world)]
            spend = int(C[rows_, a].sum())
            v = V(c.world, a)
            v0 = V(c.world, a0)
            arms = np.bincount(a, minlength=k)
            pv_rows.append({**c._asdict(), "n": n, "spend_recomputed": spend, **v, "v_truth_minus_a0": v["v_truth"] - v0["v_truth"],
                            "v_dr_minus_a0": v["v_dr"] - v0["v_dr"], "dr_minus_truth": v["v_dr"] - v["v_truth"],
                            **{f"n_A{j}": int(arms[j]) for j in range(k)}, "idle_share": c.slack / max(1, c.budget)})
            if c.layer in ("main", "extrapolation", "diag_world"):
                okey = (c.world, c.scenario, c.budget)
                if okey not in oracle_cache:
                    sol = AV.solve(W[c.world]["mu"], C, np.ones_like(C, bool), int(c.budget), ids)
                    oracle_cache[okey] = {"L": sol["objective"], "U": sol["upper"], "claim": sol["claim"], "spend": sol["spend"],
                                          "a0_all": bool((sol["actions"] == 0).all())}
                o = oracle_cache[okey]
                Wv = float(W[c.world]["mu"][rows_, a].sum())
                orc_rows.append({"block": b, "world": c.world, "scenario": c.scenario, "q": c.q, "method": c.method, "layer": c.layer,
                                 "budget": c.budget, "N": n, "W": Wv, "L": o["L"], "U": o["U"], "oracle_claim": o["claim"],
                                 "oracle_spend": o["spend"], "oracle_all_a0": o["a0_all"],
                                 "regret_lo_per_1000": 1000 * max(0.0, o["L"] - Wv) / n, "regret_hi_per_1000": 1000 * (o["U"] - Wv) / n,
                                 "u_lt_w": bool(o["U"] < Wv - TOL * max(1.0, abs(Wv)))})
            if b in first and c.layer == "main" and c.q in P["formal_q"] and c.method in Dg["methods_min"]:
                vs = V("Gneg", a)
                stress_rows.append({"block": b, "q": c.q, "method": c.method, "v_truth_gneg": vs["v_truth"],
                                    "v_truth_gneg_minus_a0": vs["v_truth"] - V("Gneg", a0)["v_truth"], "spend": spend})
        # 动作切换（主矩阵：MB-Gap 对 B4-Neural）
        mainc = cb[(cb.layer.isin(["main", "extrapolation"])) & (cb.world == P["primary_world"])]
        C0 = Cc[("S0", P["primary_world"])]
        x = W[P["primary_world"]]
        for q in [*P["formal_q"], *P["extrapolation_q"]]:
            rg = int(mainc[(mainc.method == "MB-Gap") & (mainc.q == q)].row.iloc[0])
            rb = int(mainc[(mainc.method == "B4-Neural") & (mainc.q == q)].row.iloc[0])
            ag, ab = acts[rg], acts[rb]
            for i_ in range(k):
                for j_ in range(k):
                    sel = (ab == i_) & (ag == j_)
                    if not sel.any():
                        continue
                    sw_rows.append({"block": b, "q": q, "from_B4": i_, "to_Gap": j_, "n": int(sel.sum()),
                                    "cost_diff": int((C0[sel, j_] - C0[sel, i_]).sum()),
                                    "truth_contrib_per_1000": 1000 * float((x["mu"][sel, j_] - x["mu"][sel, i_]).sum()) / n,
                                    "dr_contrib_per_1000": 1000 * float((x["G"][sel, j_] - x["G"][sel, i_]).sum()) / n})
        # 小批精确遗憾：固定 20 个 40 人小批，按自身 Bmax 重算，MILP 与策略都重新分配
        sc_z = np.load(rd / lm["scores"][f"{ds}/b{b}/{P['primary_world']}/s{P['seed']}"]["path"])
        rng = np.random.default_rng(np.random.SeedSequence((9101, int(b))))
        nb, nr = int(P["oracle"]["small_batches"]), int(P["oracle"]["batch_rows"])
        batches = [np.sort(rng.choice(n, nr, replace=False)) for _ in range(nb)]
        lock = load_json(fz / "frozen_config.json")["lock"]
        for q in [*P["formal_q"], *P["extrapolation_q"]]:
            opt = []
            for idx in batches:
                Cb, Mb = C0[idx], np.ones((nr, k), bool)
                Bb = AV.budget(Cb, Mb, q)
                opt.append((idx, Cb, Mb, Bb, AL3.solve_milp(x["mu"][idx], Cb, Mb, Bb)[0]))
            for meth in P["methods"]:
                base = SINGLE.get(meth, meth)
                key_ = base.replace("-", "_")
                regs = []
                for idx, Cb, Mb, Bb, o in opt:
                    if meth == "A0":
                        ab_ = np.zeros(nr, dtype=np.int64)
                    else:
                        Mu = BV.restrict(Mb, int(lock["methods"][meth]["arm"])) if meth in SINGLE else Mb
                        ab_ = AV.solve(sc_z[key_][idx], Cb, Mu, Bb, ids[idx])["actions"]
                    regs.append(1000 * (o - float(x["mu"][idx][np.arange(nr), ab_].sum())) / nr)
                small_rows.append({"block": b, "q": q, "method": meth, "exact_regret_per_1000_mean": float(np.mean(regs)),
                                   "exact_regret_per_1000_max": float(np.max(regs)), "min_regret": float(np.min(regs))})
    pv = pd.DataFrame(pv_rows)
    pv.to_csv(rd / "policy_value.csv", index=False)
    orc = pd.DataFrame(orc_rows)
    sm = pd.DataFrame(small_rows)
    sm["layer"] = np.where(sm.q.isin(P["formal_q"]), "main", "extrapolation")
    sm["world"] = P["primary_world"]
    orc = orc.merge(sm, on=["block", "q", "method", "layer", "world"], how="left")   # 小批精确遗憾只属于主矩阵（G1/S0）
    orc.to_csv(rd / "oracle.csv", index=False)
    sw = pd.DataFrame(sw_rows)
    sw.to_csv(rd / "action_switch.csv", index=False)
    # ---------------- 重复级配对差
    main = pv[(pv.layer.isin(["main", "extrapolation"])) & (pv.world == P["primary_world"]) & (pv.scenario == "S0")]
    piv = main.pivot_table(index=["block", "q"], columns="method", values="v_truth")
    pivdr = main.pivot_table(index=["block", "q"], columns="method", values="v_dr")
    fq = P["formal_q"]
    ga, gb = P["primary"]["contrast"]
    contr = [(ga, gb), *[tuple(x) for x in P["secondary"]["family"]]]
    reps = []
    for b in P["blocks"]:
        r: dict[str, Any] = {"block": b}
        for a_, b_ in contr:
            per = [piv.loc[(b, q), a_] - piv.loc[(b, q), b_] for q in fq]
            r[f"d__{a_}__{b_}"] = float(np.mean(per))
        per = [piv.loc[(b, q), ga] - piv.loc[(b, q), gb] for q in fq]
        r["d_dr"] = float(np.mean([pivdr.loc[(b, q), ga] - pivdr.loc[(b, q), gb] for q in fq]))
        r["worst_q_diff"] = float(np.min(per))
        r["worst_q"] = int(fq[int(np.argmin(per))])
        for q in fq:
            r[f"d_q{q}"] = float(piv.loc[(b, q), ga] - piv.loc[(b, q), gb])
        for q in P["extrapolation_q"]:
            r[f"d_extrap_q{q}"] = float(piv.loc[(b, q), ga] - piv.loc[(b, q), gb])
        s_ = sw[(sw.block == b) & sw.q.isin(fq)]
        r["switch_rate"] = float(s_[s_.from_B4 != s_.to_Gap].n.sum() / s_.n.sum()) if len(s_) else None
        mi = main[(main.block == b) & main.q.isin(fq)]
        for meth in (ga, gb):
            r[f"idle_share__{meth}"] = float(mi[mi.method == meth].idle_share.mean())
            r[f"paid_share__{meth}"] = float(1 - mi[mi.method == meth].n_A0.sum() / mi[mi.method == meth].n.sum())
        reps.append(r)
    rp = pd.DataFrame(reps)
    rp.to_csv(rd / "paired_reps.csv", index=False)
    inf = P["primary"]
    d = rp[f"d__{ga}__{gb}"].to_numpy()
    prim = paired(d)
    prim["resample_ci"] = resample(d, int(P["primary"]["sensitivity"]["resample_reps"]), int(P["primary"]["sensitivity"]["seed"]))
    prim["conclusion"] = conclusion(prim)
    prim["contrast"] = [ga, gb]
    prim["q"] = fq
    prim["dr_based"] = paired(rp["d_dr"].to_numpy())
    prim["extrapolation"] = {f"q{q}": paired(rp[f"d_extrap_q{q}"].to_numpy()) for q in P["extrapolation_q"]}
    prim["worst_q_diff_min"] = float(rp.worst_q_diff.min())
    prim["per_q"] = {f"q{q}": paired(rp[f"d_q{q}"].to_numpy()) for q in fq}
    sec = []
    for a_, b_ in [tuple(x) for x in P["secondary"]["family"]]:
        rr = paired(rp[f"d__{a_}__{b_}"].to_numpy())
        rr["contrast"] = [a_, b_]
        sec.append(rr)
    adj = holm([s["p"] for s in sec])
    mech = []
    for s, pa in zip(sec, adj):
        s["p_holm"] = pa
        s["supported"] = bool((not s["degenerate"]) and s["mean"] > 0 and s["ci"][0] > 0 and pa < P["secondary"]["alpha"])
        mech.append({"contrast": f"{s['contrast'][0]} − {s['contrast'][1]}", "R": s["R"], "mean_per_1000": s["mean"], "sd": s["sd"],
                     "ci_lo": s["ci"][0], "ci_hi": s["ci"][1], "p": s["p"], "p_holm": pa, "degenerate": s["degenerate"],
                     "supported": s["supported"]})
    # 软、硬价值分开报（MB-Gap 与同初始化、同超参、β=0 的 MB）
    soft_rows = []
    for b in P["blocks"]:
        ds = lm["lists"][str(b)]["dataset"]
        sz = np.load(rd / lm["soft"][f"{ds}/b{b}/{P['primary_world']}/s{P['seed']}"]["path"])
        gate = LabelGateV4("synthetic" if ds.startswith("syn") else "semi", run["mode"], run["run_id"], "M6", unseal=cred,
                           log_path=rd / "access.jsonl")
        ids = np.load(rd / lm["lists"][str(b)]["path"])["ids"]
        mu = gate.read("eval", lambda: read_columns(rd / "sealed" / ds / f"b{b}" / P["primary_world"] / "truth" / "eval.parquet",
                                                    ["row_id", *[f"mu_A{j}" for j in range(k)]]), expected_ids=ids, kind="truth",
                       block=b)[[f"mu_A{j}" for j in range(k)]].to_numpy(float)
        for meth in ("MB-Gap", "MB", "MB-Stop", "D1-30"):
            for q in fq:
                Pq = sz[f"{meth.replace('-', '_')}__q{q}"].astype(float)
                soft_rows.append({"block": b, "method": meth, "q": q, "v_soft_truth": 1000 * float((Pq * mu).sum(1).mean()),
                                  "v_hard_truth": float(piv.loc[(b, q), meth])})
    so = pd.DataFrame(soft_rows)
    sg = so.groupby("method")[["v_soft_truth", "v_hard_truth"]].mean()
    for meth in ("MB-Gap", "MB", "MB-Stop", "D1-30"):
        mech.append({"contrast": f"{meth}：软 / 硬真值（每千人，跨重复与三档平均）", "R": len(P["blocks"]),
                     "mean_per_1000": float(sg.loc[meth, "v_soft_truth"] - sg.loc[meth, "v_hard_truth"]),
                     "soft_value_per_1000": float(sg.loc[meth, "v_soft_truth"]), "hard_value_per_1000": float(sg.loc[meth, "v_hard_truth"]),
                     "supported": None})
    pd.DataFrame(mech).to_csv(rd / "mechanism.csv", index=False)
    # ---------------- 诊断
    diag_rows = []
    dsd = pv[pv.layer == "diag_seed"]
    for (b, sd), g in dsd.groupby(["block", "seed"]):
        pp = g.pivot_table(index="q", columns="method", values="v_truth")
        diag_rows.append({"layer": "diag_seed", "block": b, "seed": sd, "scenario": "S0", "budget_mode": "q", "world": P["primary_world"],
                          "d_gap_minus_b4": float((pp[ga] - pp[gb]).mean())})
    for (b, sc, mo), g in pv[pv.layer == "diag_cost"].groupby(["block", "scenario", "budget_mode"]):
        pp = g.pivot_table(index="q", columns="method", values="v_truth")
        diag_rows.append({"layer": "diag_cost", "block": b, "seed": P["seed"], "scenario": sc, "budget_mode": mo,
                          "world": P["primary_world"], "d_gap_minus_b4": float((pp[ga] - pp[gb]).mean())})
    for (b, w), g in pv[pv.layer == "diag_world"].groupby(["block", "world"]):
        pp = g.pivot_table(index="q", columns="method", values="v_truth")
        diag_rows.append({"layer": "diag_world", "block": b, "seed": P["seed"], "scenario": "S0", "budget_mode": "q", "world": w,
                          "d_gap_minus_b4": float((pp[ga] - pp[gb]).mean()),
                          "max_abs_v_minus_a0": float((pp.sub(pp["A0"], axis=0)).abs().max().max())})
    st = pd.DataFrame(stress_rows)
    for (b, q), g in st.groupby(["block", "q"]):
        for r_ in g.itertuples(index=False):
            diag_rows.append({"layer": "stress_gneg_on_G1_lists", "block": b, "seed": P["seed"], "scenario": "S0", "budget_mode": "q",
                              "world": "G1→Gneg", "q": q, "method": r_.method, "v_truth": r_.v_truth_gneg,
                              "v_minus_a0": r_.v_truth_gneg_minus_a0, "spend": r_.spend})
    dg = pd.DataFrame(diag_rows)
    dg.to_csv(rd / "diagnostics.csv", index=False)
    g0 = pv[(pv.layer == "diag_world") & (pv.world == "G0")]
    og0 = orc[(orc.layer == "diag_world") & (orc.world == "G0")]
    ogn = orc[(orc.layer == "diag_world") & (orc.world == "Gneg")]
    g0_zero = bool(len(g0) and g0.v_truth_minus_a0.abs().max() <= 1e-6 and og0.regret_hi_per_1000.abs().max() <= 1e-6)
    gneg_a0 = bool(len(ogn) and ogn.oracle_all_a0.all() and (ogn.oracle_spend == 0).all())
    # 切换分解对齐
    sw_ok = {"diagonal_zero": bool(sw[sw.from_B4 == sw.to_Gap][["cost_diff", "truth_contrib_per_1000", "dr_contrib_per_1000"]]
                                   .abs().max().max() <= 1e-9) if len(sw) else True}
    al_n, al_c, al_t, al_d = True, True, True, True
    for (b, q), g in sw.groupby(["block", "q"]):
        mg = main[(main.block == b) & (main.q == q)].set_index("method")
        al_n &= int(g.n.sum()) == int(mg.loc["MB-Gap", "n"])
        al_c &= int(g.cost_diff.sum()) == int(mg.loc["MB-Gap", "spend_recomputed"] - mg.loc["B4-Neural", "spend_recomputed"])
        al_t &= abs(g.truth_contrib_per_1000.sum() - (mg.loc["MB-Gap", "v_truth"] - mg.loc["B4-Neural", "v_truth"])) <= 1e-7
        al_d &= abs(g.dr_contrib_per_1000.sum() - (mg.loc["MB-Gap", "v_dr"] - mg.loc["B4-Neural", "v_dr"])) <= 1e-7
    sw_ok |= {"people_sum": al_n, "cost_sum": al_c, "truth_sum": al_t, "dr_sum": al_d}
    invalid = []
    if not lm["valid"]:
        invalid.append(f"名单完整性：{lm['integrity']}")
    if (pv.spend_recomputed != pv.spend).any():
        invalid.append("复算花费与名单登记不一致")
    if (pv.spend_recomputed > pv.budget).any():
        invalid.append("复算发现超支")
    if not join_ok:
        invalid.append("ID join 不是一对一")
    u_fail = int(orc.u_lt_w.sum())
    if u_fail:
        invalid.append(f"U < W 失败 {u_fail} 处")
    negs = []
    if prim["conclusion"] != "仅支持该仿真环境平均改善":
        negs.append(f"主比较 {ga} − {gb}：{prim['conclusion']}（均值 {prim['mean']:+.4f}/千人，95% 区间 "
                    f"[{prim['ci'][0]:+.4f}, {prim['ci'][1]:+.4f}]）；不显著不等于等效")
    if prim["worst_q_diff_min"] < 0:
        negs.append(f"最差档恶化：某重复某档 {ga} 比 {gb} 低 {prim['worst_q_diff_min']:+.4f}/千人")
    for s in sec:
        if not s["supported"]:
            negs.append(f"次要 {s['contrast'][0]} − {s['contrast'][1]} 未获机制支持（均值 {s['mean']:+.4f}，Holm p {s['p_holm']:.3g}）")
    if not next(s for s in sec if s["contrast"] == ["MB-Gap", "MB"])["supported"]:
        negs.append("MB-Gap 未胜 β=0 的 MB：改善（若有）不归功于一致性正则项")
    C_ = {"label": "SEMI_SYNTHETIC" if run["mode"] == "full" else "SYNTHETIC_DO_NOT_REPORT", "cost_label": "SIMULATED_COST",
          "primary": prim, "secondary": sec, "holm_family": [f"{a} − {b}" for a, b in [tuple(x) for x in P["secondary"]["family"]]],
          "diagnostics": {"seed": dg[dg.layer == "diag_seed"].d_gap_minus_b4.describe().to_dict() if (dg.layer == "diag_seed").any() else None,
                          "g0_all_zero": g0_zero, "gneg_oracle_all_a0": gneg_a0},
          "valid": not invalid, "invalid_reasons": invalid, "limitations": P["limitations"]}
    atomic_write_json(rd / "contrasts.json", clean(C_))
    # ---------------- 访问日志导出（M6 事件 + 摘要）
    j = AccessJournal(rd / "access.jsonl")
    j.complete("formal_evaluation")
    ev = [json.loads(x) for x in (rd / "access.jsonl").read_text().splitlines()]
    m6 = [e for e in ev if e.get("stage") == "M6" or e.get("event") == "complete"]
    first_ok = next((e["time"] for e in m6 if e.get("event") == "read_ok" and (e.get("kind") == "truth" or e.get("partition") == "eval")),
                    None)
    with open(rd / "access_log.jsonl", "w", encoding="utf-8") as f:
        for e in m6:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.write(json.dumps({"summary": True, "first_successful_unsealed_read": first_ok, "lists_sealed_utc": sealed_at.isoformat(),
                            "summary_generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
                            "retries": sum(1 for e in m6 if e.get("retry_of"))}, ensure_ascii=False) + "\n")
    t_first = dt.datetime.fromisoformat(first_ok.replace("Z", "+00:00")) if first_ok else None
    es = {"verification": {**vchk, "id_join_one_to_one": join_ok},
          "oracle": {"u_lt_w_failures": u_fail, "certified_share": float((orc.oracle_claim == "CERTIFIED").mean()),
                     "small_batches": int(P["oracle"]["small_batches"]), "batch_rows": int(P["oracle"]["batch_rows"])},
          "switch": sw_ok, "diagnostics": {"g0_all_zero": g0_zero, "gneg_oracle_all_a0": gneg_a0},
          "lists_sealed_before_unseal": bool(t_first and sealed_at <= t_first), "valid": not invalid, "invalid_reasons": invalid,
          "negative_results": negs, "seconds": round(time.perf_counter() - t0, 1), "cells": int(len(pv))}
    atomic_write_json(rd / "eval_summary.json", clean(es))
    print(json.dumps({"primary": {k_: prim[k_] for k_ in ("mean", "ci", "conclusion")}, "valid": not invalid}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
