"""V4.1 探索运行：按 docs/v41/fidelity_dev_plan.md 在已用过的 7 个块上做小规模开发。

python experiments/v41_fidelity_dev.py --out DIR --stage tune|verify --blocks 0,1 [--reps 0,1]    # 逐单元计算，可分进程、可续跑
python experiments/v41_fidelity_dev.py --out DIR --pick                                          # 调参块选 α（只写一次）
python experiments/v41_fidelity_dev.py --out DIR --judge                                         # 验证块按停止线判定
python experiments/v41_fidelity_dev.py --out DIR --report REPORT_DIR                             # 只由已存结果生成报告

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


LABEL = {"B4-Neural": "B4-Neural（只做预测）", "D1-30-Stop": "D1-30-Stop（V4 锁定配置，未调）", "T0.2": "固定温度 0.2", "T0.05": "固定温度 0.05",
         "T0.01": "固定温度 0.01", "FC95": "**保真 95%（新做法）**"}
WNAME = {"G1": "G1 主场景", "G2": "G2 非线性", "G3": "G3 弱支持"}
CODE = {"GO": "建议正式实验", "DECISION_ONLY": "决策训练有用，自动定温度没有额外价值", "STOP": "停止"}


def report(out: Path, rep: Path) -> None:
    """只读已存单元与判定，确定性输出；全部数字由数据算出。"""
    sel, v = json.loads((out / "selected.json").read_text()), json.loads((out / "verdict.json").read_text())
    tu, ve = collect(out, "tune"), collect(out, "verify")
    rep.mkdir(parents=True, exist_ok=True)
    cols = ["block", "rep", "world", "method", "alpha", "v", "b4", "opt", "a0", "gain", "closed", "temps"]
    pd.concat([tu.assign(stage="tune"), ve.assign(stage="verify")])[["stage", *cols]].sort_values(
        ["stage", "block", "rep", "world", "method", "alpha"]).to_csv(rep / "units.csv", index=False, float_format="%.8g")
    for f in ("selected.json", "verdict.json"):
        (rep / f).write_text((out / f).read_text())
    ci = lambda r, n=2: f"{r['mean']:+.{n}f} [{r['ci'][0]:+.{n}f}, {r['ci'][1]:+.{n}f}]"
    order = ["FC95", "T0.05", "T0.2", "T0.01", "D1-30-Stop"]

    def table(df: pd.DataFrame) -> list[str]:
        L = ["| 方法 | " + " | ".join(WNAME[w] for w in WORLDS) + " |", "|---|" + "---|" * len(WORLDS)]
        for m in order:
            c = []
            for w in WORLDS:
                x = df[(df.method == m) & (df.world == w)]
                c.append(f"{ci(paired(x.gain.to_numpy()))}，{int((x.gain > 0).sum())}/{len(x)} 为正")
            L.append(f"| {LABEL[m]} | " + " | ".join(c) + " |")
        return L

    b = ve[ve.method == "B4-Neural"]
    gap, inc = (b.opt - b.v).groupby(b.world).mean(), (b.v - b.a0).groupby(b.world).mean()
    chosen = tu[[(m in ("B4-Neural", "D1-30-Stop")) or (m in sel["alpha"] and abs(a - sel["alpha"][m]) < 1e-9) for m, a in zip(tu.method, tu.alpha)]]
    both = pd.concat([chosen, ve])
    d1 = both[(both.method == "D1-30-Stop") & (both.world == "G3")].gain
    ve_, l1, l2 = v["verdict"], v["line1"], v["line2"]
    mark = lambda ok: "通过" if ok else "**未通过**"
    al = sorted({round(a, 3) for a in sel["alpha"].values()})
    L = ["# 按保真度定温度：小规模开发结果", "",
         "> 数据：Criteo 特征的五臂半合成，已用过的块 0–6，全新仿真（SEMI_SYNTHETIC_EXPLORATION）· 成本 SIMULATED_COST。**这是开发结果，不是正式结论。**", "",
         f"**判定：{CODE[ve_['code']]}。** 规则在跑数据之前写定（[方案](../../../../docs/v41/fidelity_dev_plan.md)），没有改动。", "", "## 停止线", "",
         "| 停止线 | 结果 | 判定 |", "|---|---|---|",
         f"| 1. 保真 95% 对 B4：G2、G3 平均缩小剩余差距 ≥ 10%，区间下界 > 0，至少 3 块为正 | 缩小 {l1['mean']:.0%} [{l1['ci'][0]:.0%}, {l1['ci'][1]:.0%}]，{v['positive_blocks']}/4 块为正 | {mark(ve_['line1'])} |",
         f"| 2. 保真 95% 对最好的固定温度（{LABEL[sel['best_fixed']]}）：区间下界 > 0 | {100 * l2['mean']:+.1f} 个百分点 [{100 * l2['ci'][0]:+.1f}, {100 * l2['ci'][1]:+.1f}] | {mark(ve_['line2'])} |",
         f"| 3. G1 上不比 B4 差 0.05/千人以上 | {v['g1_gain']:+.3f}/千人 | {mark(ve_['line3'])} |", "", "## 验证块：相对 B4-Neural 的差值", "",
         f"每千人期望事件，12% 与 35% 两档平均，95% 配对 t 区间。每个方法族的 α 只在调参块上选过一次（都选中 {'、'.join(map(str, al))}，是网格下界）。", "",
         *table(ve), "", "背景：B4-Neural 相对不发的增量与它离真值最优的差距，" + "；".join(
             f"{WNAME[w]} {inc[w]:.1f} 与 {gap[w]:.1f}" for w in WORLDS) + "（每千人）。", "",
         "## 两批块合并（18 个单元，探索性）", "", *table(both), "", "## 怎么理解", "",
         "- **自动定温度没有价值。** 它没有胜过手工固定的 0.05，在主场景里平均还比 B4 差。",
         "- **“松弛策略越接近名单越好”这个假设不成立。** 最忠实的固定温度 0.01 在主场景里明显变差。可能的原因是：温度低了偏差小，但训练信号只来自少数临界用户，噪声更大；这一点没有单独验证。",
         "- **决策训练有没有用，取决于场景。** 主场景里预测已接近最优，改善很小；弱支持场景里有的动作样本很少，改善明显。",
         f"- **D1-30-Stop 在弱支持场景里不稳定**：{len(d1)} 个单元里 {int((d1 < 0).sum())} 个变差，最差 {d1.min():+.1f}/千人。", "", "## 局限", "",
         "- 同一块的多次仿真共用同一批人，单元并非完全独立，区间偏窄。",
         "- 选 α 和判定用了仿真真值，所以这 7 块不能再支持任何确认性结论。",
         "- **改善的来源还没有分清。** 决策损失用了双重稳健（DR）信号，B4-Neural 没有用。弱支持场景里的改善可能来自这个信号，而不是“决策导向”。要分清，需要一个同样使用 DR 信号、但只做预测的神经网络对照。", ""]
    (rep / "report.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=("tune", "verify"))
    ap.add_argument("--blocks")
    ap.add_argument("--reps")
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--report")
    ns = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    out = Path(ns.out)
    if ns.report:
        report(out, Path(ns.report))
        return 0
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
