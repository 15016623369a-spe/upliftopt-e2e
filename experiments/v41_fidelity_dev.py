"""V4.1 探索运行：按 docs/v41/fidelity_dev_plan.md 在已用过的 7 个块上做小规模开发。

python experiments/v41_fidelity_dev.py --out DIR --stage tune|verify --blocks 0,1 [--reps 0,1]    # 逐单元计算，可分进程、可续跑
python experiments/v41_fidelity_dev.py --out DIR --pick                                          # 调参块选 α（只写一次）
python experiments/v41_fidelity_dev.py --out DIR --judge                                         # 验证块按停止线判定

结果重新仿真（种子根 411），不读取 V4 的封存目录。标签 SEMI_SYNTHETIC_EXPLORATION，不得当作正式结论。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v3 import neural as NN  # noqa: E402
from src.v4 import fast_allocation as FA  # noqa: E402
from src.v4 import nuisance as NU  # noqa: E402
from src.v4.config import load_config  # noqa: E402
from src.v4.formal_eval import paired  # noqa: E402
from src.v4.simulation import mu_star  # noqa: E402
from src.v41 import fidelity as FD  # noqa: E402

SEED_ROOT = 411
WORLDS = ("G1", "G2", "G3")
WID = {"G1": 1, "G2": 2, "G3": 3}
TUNE, VERIFY = (0, 1, 2), (3, 4, 5, 6)
REPS = {"tune": (0, 1), "verify": (0, 1, 2)}
ALPHAS = (0.3, 1.0, 3.0, 10.0)
FAMILIES: dict[str, dict[str, float]] = {"T0.2": {"T": 0.2}, "T0.05": {"T": 0.05}, "T0.01": {"T": 0.01}, "FC95": {"target": 0.95}}
TRAIN_Q, EVAL_Q = [5, 15, 30, 50], [12, 35]
D = 40.0


def raw() -> dict[str, Any]:
    return load_config("dev").raw


def simulate(z: np.ndarray, world: str, block: int, rep: int) -> dict[str, np.ndarray]:
    w = raw()["simulation"]["worlds"][world]
    mu = mu_star(z, w["effects"], 5)
    e = np.array([float(Fraction(p)) for p in w["propensity"]])
    ra, ry = (np.random.default_rng(np.random.SeedSequence((SEED_ROOT, block, rep, WID[world], st))) for st in (1, 2))
    a = np.minimum(np.searchsorted(np.cumsum(e), ra.random(len(z)), side="right"), 4).astype(np.int64)
    y = (ry.random(len(z)) < mu[np.arange(len(z)), a]).astype(np.int8)
    return {"mu": mu, "a": a, "y": y, "e": e}


def features(block: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    base = ROOT / "artifacts" / "v4" / ("dev/v4d06" if block == 0 else "pilot/v4p02") / "data" / "semi" / f"b{block}" / "features"
    cols = [f"f{i}" for i in range(12)]
    parts = {p: pd.read_parquet(base / f"{p}.parquet", columns=["row_id", *cols]) for p in ("train", "model_valid", "cal", "select", "eval")}
    out = {k: (parts[k]["row_id"].to_numpy(np.int64), parts[k][cols].to_numpy(float)) for k in ("train", "model_valid")}
    h = pd.concat([parts[k] for k in ("cal", "select", "eval")]).sort_values("row_id")
    return out | {"hold": (h["row_id"].to_numpy(np.int64), h[cols].to_numpy(float))}


def gap_closed(v: float, b4: float, opt: float) -> float:
    return (v - b4) / (opt - b4)


def run_unit(block: int, rep: int, world: str, configs: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """一个单元：仿真 → 公共 DR 增益 → 共享起点 → 各配置训练 → 用真值评价硬名单。训练侧只拿 X、动作、事实结果。"""
    from src.v3.config import load_config as load_v3
    r = raw()
    nc = r["training"]["neural"]
    cfg = {k: nc[k] for k in ("hidden", "activation", "optimizer", "learning_rate", "weight_decay", "pretrain_epochs", "finetune_epochs")}
    cfg["batch_size"] = nc["batch_five_arm"]
    F = features(block)
    sims = {}
    ids_all = np.concatenate([F[p][0] for p in F])
    X_all = np.concatenate([F[p][1] for p in F])
    o = np.argsort(ids_all)
    sim = simulate(X_all[o], world, block, rep)
    for p in F:
        pos = np.searchsorted(ids_all[o], F[p][0])
        sims[p] = {k: sim[k][pos] for k in ("mu", "a", "y")}
    params = dict(load_v3("semi_synthetic").raw["crossfit"]["lgbm"])
    params["max_rounds"] = min(params["max_rounds"], r["training"]["lgbm_max_rounds"])
    ids, X = F["train"]
    A, Y = sims["train"]["a"], sims["train"]["y"].astype(float)
    cf = r["crossfit"]
    m = NU.fit_common(ids, X, A, Y, F["model_valid"][1], sims["model_valid"]["a"], sims["model_valid"]["y"].astype(float), {}, k=5,
                      params=params, seed=cf["seed"], folds=cf["n_folds"], smoothing=float(cf["single_class_smoothing"]))["oof"]
    g = NU.gamma_g(m, A, Y, np.tile(sim["e"], (len(A), 1)))[1]
    seed = 42 + rep
    init = NN.pretrain(X, A, Y, k=5, cfg=cfg, seed=seed, epochs=cfg["pretrain_epochs"])
    cost = np.asarray(r["costs"]["five_arm"]["S0"], dtype=np.int64)
    C = np.tile(cost, (len(X), 1))
    hid, HX = F["hold"]
    mu, HC, n = sims["hold"]["mu"], np.tile(cost, (len(HX), 1)), len(HX)
    M, B = np.ones(HC.shape, bool), {q: 40 * n * q // 100 for q in EVAL_Q}

    def value(s: np.ndarray) -> float:
        return float(np.mean([1000 * mu[np.arange(n), FA.allocate(s, HC, M, B[q], hid).actions].mean() for q in EVAL_Q]))

    base = {"block": block, "rep": rep, "world": world, "opt": value(mu), "a0": 1000 * float(mu[:, 0].mean())}
    rows = []
    for name, c in configs:
        t = time.perf_counter()
        temps = None
        if c.get("b4"):
            model = NN.finetune(init, X, A, Y, cfg=cfg, seed=seed, epochs=cfg["finetune_epochs"])[0]
        else:
            out = FD.train(init, X, A, Y, g, C, ids, Q=c.get("Q", TRAIN_Q), alpha=c["alpha"], cfg=cfg, seed=seed, d=D, T=c.get("T"),
                           target=c.get("target"))
            model, last = out["model"], out["temps"][-len(c.get("Q", TRAIN_Q)):]
            temps = json.dumps({x["q"]: round(x["T"], 5) for x in last})
        rows.append({**base, "method": name, "alpha": c.get("alpha"), "v": value(NN.scores(model, init["std"], HX)), "temps": temps,
                     "seconds": round(time.perf_counter() - t, 2)})
    return rows


REF = [("B4-Neural", {"b4": True}), ("D1-30-Stop", {"T": 0.2, "alpha": 1.0, "Q": [30]})]


def collect(out: Path, stage: str) -> pd.DataFrame:
    df = pd.concat([pd.read_json(p, orient="records") for p in sorted((out / stage).glob("*.json"))], ignore_index=True)
    want = len(TUNE if stage == "tune" else VERIFY) * len(REPS[stage]) * len(WORLDS)
    got = df[["block", "rep", "world"]].drop_duplicates().shape[0]
    if got != want:
        raise SystemExit(f"{stage} 单元不全：{got}/{want}，不得用不完整结果选择或判定")
    b4 = df[df.method == "B4-Neural"].set_index(["block", "rep", "world"])["v"]
    df["b4"] = [b4[(r.block, r.rep, r.world)] for r in df.itertuples()]
    df["gain"] = df.v - df.b4
    df["closed"] = gap_closed(df.v, df.b4, df.opt)
    return df


def pick(out: Path) -> dict[str, Any]:
    p = out / "selected.json"
    if p.exists():
        raise SystemExit("α 已选定，不得重选")
    df = collect(out, "tune")
    t = df[df.method.isin(FAMILIES)].groupby(["method", "alpha"]).closed.mean()          # 三个世界、全部单元平均
    sel = {f: float(t[f].idxmax()) for f in FAMILIES}
    best_fixed = max((f for f in FAMILIES if f != "FC95"), key=lambda f: t[f].max())
    res = {"alpha": sel, "best_fixed": best_fixed, "table": {f"{m}|{a}": round(float(v), 5) for (m, a), v in t.items()}}
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def verdict(l1: dict[str, Any], pos_blocks: int, l2: dict[str, Any], g1_gain: float) -> dict[str, Any]:
    a = l1["mean"] >= 0.10 and l1["ci"][0] > 0 and pos_blocks >= 3
    b, c = l2["ci"][0] > 0, g1_gain >= -0.05
    code = "GO" if a and b and c else "DECISION_ONLY" if a and c else "STOP"
    return {"line1": bool(a), "line2": bool(b), "line3": bool(c), "code": code}


def judge(out: Path) -> dict[str, Any]:
    df = collect(out, "verify")
    sel = json.loads((out / "selected.json").read_text())
    hard = df[df.world.isin(["G2", "G3"])].pivot_table(index=["block", "rep"], columns="method", values="closed")
    fc = hard["FC95"]
    l1, l2 = paired(fc.to_numpy()), paired((fc - hard[sel["best_fixed"]]).to_numpy())
    pos = int((fc.groupby("block").mean() > 0).sum())
    g1 = float(df[(df.world == "G1") & (df.method == "FC95")].gain.mean())
    res = {"line1": l1, "positive_blocks": pos, "line2": l2, "best_fixed": sel["best_fixed"], "g1_gain": g1, "verdict": verdict(l1, pos, l2, g1)}
    (out / "verdict.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=("tune", "verify"))
    ap.add_argument("--blocks")
    ap.add_argument("--reps")
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ns = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    out = Path(ns.out)
    if ns.pick or ns.judge:
        print(json.dumps(pick(out) if ns.pick else judge(out), ensure_ascii=False, indent=1))
        return 0
    allowed = TUNE if ns.stage == "tune" else VERIFY
    if ns.stage == "tune":
        configs = [*REF, *[(f, {**c, "alpha": a}) for f, c in FAMILIES.items() for a in ALPHAS]]
    else:
        sel = json.loads((out / "selected.json").read_text())["alpha"]                    # 未选定就不能跑验证块
        configs = [*REF, *[(f, {**c, "alpha": sel[f]}) for f, c in FAMILIES.items()]]
    (out / ns.stage).mkdir(parents=True, exist_ok=True)
    for b in map(int, ns.blocks.split(",")):
        if b not in allowed:
            raise SystemExit(f"块 {b} 不属于 {ns.stage}（允许 {allowed}）")
        for rep in (map(int, ns.reps.split(",")) if ns.reps else REPS[ns.stage]):
            for w in ns.worlds.split(","):
                p = out / ns.stage / f"b{b}_r{rep}_{w}.json"
                if p.exists():
                    continue
                t = time.perf_counter()
                rows = run_unit(b, rep, w, configs)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, ensure_ascii=False))
                tmp.replace(p)
                print(f"{ns.stage} b{b} r{rep} {w} {time.perf_counter() - t:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
