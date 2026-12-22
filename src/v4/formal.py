"""按候选锁在任一数据块上重训全部方法（先导与正式共用；不选超参、臂、轮数或阈值）。

每个方法每块每种子只生成一份主权重，各档共用；分数缓存后整批每档另解。不得复制开发权重。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.v3 import direct as P1
from src.v3 import dr as DR3
from src.v3 import neural as NN
from src.v3 import pto
from src.v3.config import load_config as load_v3
from src.v4 import methods as MS
from src.v4 import train as TR

M3_METHODS = ("A0", "uniform", "segment", "B4-Tree", "B4-Neural", "P1-30", "D1-30", "D1-30-Stop")
MB_METHODS = ("MB", "MB-Stop", "MB-Gap")


def fit_tree_head(bl: MS.Block, seed: int, head: str) -> Any:
    tp = dict(load_v3(bl.item["v3cfg"]).raw["training"]["pto"]["lgbm"])
    tp["max_rounds"] = min(tp["max_rounds"], bl.cfg.raw["training"]["lgbm_max_rounds"])
    if head == "probability":
        return pto.fit_prob_head(bl.X["train"], bl.A["train"], bl.Y["train"], bl.X["model_valid"], bl.A["model_valid"],
                                 bl.Y["model_valid"], k=bl.k, params=tp, seed=seed,
                                 smoothing=float(bl.cfg.raw["crossfit"]["single_class_smoothing"]))
    return pto.fit_dr_head(bl.X["train"], DR3.g_matrix(bl.G["train"]), bl.X["model_valid"], DR3.g_matrix(bl.G["model_valid"]),
                           k=bl.k, params=tp, seed=seed)


def train_locked(bl: MS.Block, lock: dict[str, Any], seed: int, *, parts: tuple[str, ...], methods: tuple[str, ...],
                 init: dict[str, Any] | None = None, save_dir: Any = None) -> dict[str, Any]:
    """返回 {scores: {方法: {分区: s 或 None}}, timing, models, traces, init}。single 方法在解码时用对应基方法的分数限臂。"""
    L = lock["methods"]
    Qtr = list(bl.cfg.raw["budgets"]["train_q"])
    fq = bl.cfg.raw["budgets"]["fixed_train_q"]
    t0 = time.perf_counter()
    init = init or MS.pretrain(bl, seed)
    timing: dict[str, float] = {"pretrain": round(time.perf_counter() - t0, 2)}
    scores: dict[str, dict[str, Any]] = {}
    models: dict[str, Any] = {}
    traces: dict[str, list] = {}

    def put(m: str, fn) -> None:
        t = time.perf_counter()
        scores[m] = {p: fn(p) for p in parts}
        timing[m] = round(timing.get(m, 0.0) + time.perf_counter() - t, 2)

    for m in methods:
        t = time.perf_counter()
        if m == "A0":
            scores[m] = {p: None for p in parts}
        elif m in ("uniform", "segment"):
            scores[m] = {p: MS.baseline_scores(bl, p)[m] for p in parts}
        elif m == "B4-Tree":
            h = fit_tree_head(bl, seed, L["B4-Tree"]["head"])
            models[m] = h
            put(m, lambda p: h.scores(bl.X[p]))
        elif m == "B4-Neural":
            model = MS.fit_b4_neural(bl, init, seed)
            models[m] = model
            put(m, lambda p: NN.scores(model, init["std"], bl.X[p]))
        elif m == "P1-30":
            res = MS.fit_p1(bl, init, seed, T=L["P1-30"]["T"], eta=L["P1-30"]["eta"])
            models[m] = res["model"]
            put(m, lambda p: P1.preference_scores(res["model"], init["std"], bl.X[p]))
        elif m in ("D1-30", "D1-30-Stop", "MB", "MB-Stop", "MB-Gap"):
            c = L[m]
            Q = [fq] if m.startswith("D1") else Qtr
            res = MS.fit_decision(bl, init, seed, Q=Q, T=c["T"], alpha=c["alpha"], beta=float(c.get("beta", 0.0)),
                                  epsilon=float(c.get("epsilon", 0.0)), implicit=not m.endswith("Stop"))
            models[m] = res["model"]
            traces[m] = res["trace"]
            put(m, lambda p: TR.scores(res["model"], init["std"], bl.X[p]))
        timing[m] = round(time.perf_counter() - t, 2)
    return {"scores": scores, "timing": timing, "models": models, "traces": traces, "init": init}


def single_arm(lock: dict[str, Any], method: str) -> tuple[str, int]:
    base = {"B4-Neural-single": "B4-Neural", "MB-Gap-single": "MB-Gap"}[method]
    return base, int(lock["methods"][method]["arm"])


def decode_all(bl: MS.Block, lock: dict[str, Any], scores: dict[str, dict[str, Any]], part: str, qs: list[int],
               scenario: str = "S0", *, budgets: dict[int, int] | None = None, only: tuple[str, ...] | None = None
               ) -> tuple[list[dict], list]:
    rows, lists = [], []
    for m, by in scores.items():
        if only is not None and m not in only:
            continue
        r, l = MS.decode(bl, part, by[part], scenario=scenario, qs=qs, method=m, config="locked", budgets=budgets)
        rows += r
        lists += l
    for m in ("B4-Neural-single", "MB-Gap-single"):
        if only is not None and m not in only:
            continue
        base, arm = single_arm(lock, m)
        if base in scores:
            r, l = MS.decode(bl, part, scores[base][part], scenario=scenario, qs=qs, method=m, config=f"locked_A{arm}", arm=arm,
                             budgets=budgets)
            rows += r
            lists += l
    return rows, lists


def scores_sha(s: np.ndarray | None) -> str | None:
    import hashlib
    return None if s is None else hashlib.sha256(np.ascontiguousarray(s).tobytes()).hexdigest()
