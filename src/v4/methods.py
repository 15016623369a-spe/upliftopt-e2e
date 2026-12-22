"""V4 单块方法工具（M3–M6 共用）：载入一个数据单元，拟合各方法，按多档预算解码并评价。

一个单元 = (数据集, 块, 世界)。各方法从同一数据块同一种子的一份预训练状态复制并重置优化器；正式打分缓存 s，
整批每档另解（不复用训练 λ 或批内预算）。评价只用公共评价器的 Γ（Select / Cal 等可见分区）。
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.v3 import direct as P1
from src.v3 import neural as NN
from src.v3 import pto
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError
from src.v3.run import atomic_write_bytes
from src.v4 import allocator as AV
from src.v4 import baselines as BV
from src.v4 import costs as K4
from src.v4 import metrics as MT
from src.v4 import nuisance as NU
from src.v4 import train as TR
from src.v4.access import LabelGateV4
from src.v4.simulation import world_spec


@dataclass
class Block:
    rd: Path
    cfg: Any
    item: dict[str, Any]
    world: str
    ids: dict[str, np.ndarray] = field(default_factory=dict)
    X: dict[str, np.ndarray] = field(default_factory=dict)
    A: dict[str, np.ndarray] = field(default_factory=dict)
    Y: dict[str, np.ndarray] = field(default_factory=dict)
    G: dict[str, np.ndarray] = field(default_factory=dict)
    m: dict[str, np.ndarray] = field(default_factory=dict)
    e: np.ndarray | None = None

    @property
    def k(self) -> int:
        return int(self.item["k"])

    @property
    def key(self) -> str:
        return f"{self.item['dataset']}/b{self.item['block']}/{self.world}"

    @property
    def feats(self) -> list[str]:
        return list(self.item["feats"])

    def cost(self, scenario: str, part: str) -> tuple[np.ndarray, np.ndarray]:
        ds, b = self.item["dataset"], self.item["block"]
        sub = (scenario, self.world) if K4.is_proxy(self.cfg, scenario) else (scenario,)
        t = read_columns(self.rd.joinpath("costs", ds, f"b{b}", *sub, f"{part}.parquet"),
                         ["row_id", *[f"c_A{j}" for j in range(self.k)]])
        if not np.array_equal(t["row_id"].to_numpy(np.int64), self.ids[part]):
            raise AcceptanceError(f"成本表与 {self.key}/{part} 行序不一致")
        C = t[[f"c_A{j}" for j in range(self.k)]].to_numpy(np.int64)
        return C, np.ones_like(C, dtype=bool)

    def d(self, scenario: str) -> float:
        return float(max(1, K4.scenario_max(self.cfg, scenario, self.k)))


def e_vec(cfg: Any, world: str, k: int) -> np.ndarray:
    if world == "REAL":
        return np.full(k, 1.0 / k)
    return np.array([float(Fraction(p)) for p in world_spec(cfg.raw["simulation"], world)["propensity"]])


def load_block(rd: Path, cfg: Any, item: dict[str, Any], world: str, gate: LabelGateV4,
               parts: tuple[str, ...] = ("train", "model_valid", "cal", "select")) -> Block:
    bl = Block(rd, cfg, item, world)
    base = rd / "data" / item["dataset"] / f"b{item['block']}"
    bl.e = e_vec(cfg, world, bl.k)
    for p in [*parts, *(["eval"] if "eval" in item["parts"] else [])]:
        f = read_columns(base / "features" / f"{p}.parquet", ["row_id", *item["feats"]])
        bl.ids[p], bl.X[p] = f["row_id"].to_numpy(np.int64), f[item["feats"]].to_numpy(np.float64)
        nu = read_columns(rd / "nuisance" / item["dataset"] / f"b{item['block']}" / world / "y" / f"{p}.parquet",
                          ["row_id", *[f"m_A{j}" for j in range(bl.k)]])
        if not np.array_equal(nu["row_id"].to_numpy(np.int64), bl.ids[p]):
            raise AcceptanceError(f"公共预测与 {bl.key}/{p} 行序不一致")
        bl.m[p] = nu[[f"m_A{j}" for j in range(bl.k)]].to_numpy(np.float64)
    for p in parts:
        lab = gate.read(p, lambda q_=base / world / "labels" / f"{p}.parquet": read_columns(q_, ["row_id", "a", "y"]),
                        expected_ids=bl.ids[p], block=item["block"])
        bl.A[p], bl.Y[p] = lab["a"].to_numpy(np.int64), lab["y"].to_numpy(np.float64)
        bl.G[p], _ = NU.gamma_g(bl.m[p], bl.A[p], bl.Y[p], np.tile(bl.e, (bl.A[p].size, 1)))
    return bl


def neural_cfg(cfg: Any, k: int) -> dict[str, Any]:
    n = cfg.raw["training"]["neural"]
    return {"hidden": n["hidden"], "activation": n["activation"], "optimizer": n["optimizer"],
            "learning_rate": n["learning_rate"], "weight_decay": n["weight_decay"],
            "batch_size": n["batch_three_arm"] if k == 3 else n["batch_five_arm"],
            "pretrain_epochs": n["pretrain_epochs"], "finetune_epochs": n["finetune_epochs"]}


def model_bytes(model: torch.nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def save(path: Path, data: bytes) -> Path:
    atomic_write_bytes(path, data)
    return path


# ---------------------------------------------------------------- 方法
def pretrain(bl: Block, seed: int) -> dict[str, Any]:
    nc = neural_cfg(bl.cfg, bl.k)
    return NN.pretrain(bl.X["train"], bl.A["train"], bl.Y["train"], k=bl.k, cfg=nc, seed=seed, epochs=nc["pretrain_epochs"])


def fit_trees(bl: Block, seed: int) -> dict[str, Any]:
    from src.v3.config import load_config as load_v3
    tp = dict(load_v3(bl.item["v3cfg"]).raw["training"]["pto"]["lgbm"])
    tp["max_rounds"] = min(tp["max_rounds"], bl.cfg.raw["training"]["lgbm_max_rounds"])
    from src.v3 import dr as DR3
    return {"probability": pto.fit_prob_head(bl.X["train"], bl.A["train"], bl.Y["train"], bl.X["model_valid"],
                                             bl.A["model_valid"], bl.Y["model_valid"], k=bl.k, params=tp, seed=seed,
                                             smoothing=float(bl.cfg.raw["crossfit"]["single_class_smoothing"])),
            "dr_regression": pto.fit_dr_head(bl.X["train"], DR3.g_matrix(bl.G["train"]), bl.X["model_valid"],
                                             DR3.g_matrix(bl.G["model_valid"]), k=bl.k, params=tp, seed=seed)}


def fit_b4_neural(bl: Block, init: dict[str, Any], seed: int) -> torch.nn.Module:
    nc = neural_cfg(bl.cfg, bl.k)
    model, _ = NN.finetune(init, bl.X["train"], bl.A["train"], bl.Y["train"], cfg=nc, seed=seed, epochs=nc["finetune_epochs"])
    return model


def fit_p1(bl: Block, init: dict[str, Any], seed: int, *, T: float, eta: float, scenario: str = "S0",
           q: int | None = None) -> dict[str, Any]:
    """P1-30：固定训练预算 30%，沿用 V3 direct.py 的归一化成本与乘子更新。"""
    q = q or bl.cfg.raw["budgets"]["fixed_train_q"]
    C, M = bl.cost(scenario, "train")
    d = bl.d(scenario)
    b_n = AV.budget(C, M, q) / bl.ids["train"].size / d
    nc = neural_cfg(bl.cfg, bl.k)
    return P1.train_p1(init, bl.X["train"], NU.gamma_g(bl.m["train"], bl.A["train"], bl.Y["train"],
                                                         np.tile(bl.e, (bl.A["train"].size, 1)))[1],
                       C / d, M, b_n=b_n, T=T, eta=eta, cfg=nc, seed=seed, epochs=nc["finetune_epochs"])


def fit_decision(bl: Block, init: dict[str, Any], seed: int, *, Q: list[int], T: float, alpha: float, beta: float,
                 epsilon: float, implicit: bool, scenario: str = "S0") -> dict[str, Any]:
    C, M = bl.cost(scenario, "train")
    nc = neural_cfg(bl.cfg, bl.k)
    g = NU.gamma_g(bl.m["train"], bl.A["train"], bl.Y["train"], np.tile(bl.e, (bl.A["train"].size, 1)))[1]
    return TR.decision_train(init, bl.X["train"], bl.A["train"], bl.Y["train"], g, C, M, bl.ids["train"], Q=Q, T=T,
                             alpha=alpha, beta=beta, epsilon=epsilon, implicit=implicit, cfg=nc,
                             batch_size=nc["batch_size"], seed=seed, epochs=nc["finetune_epochs"], d=bl.d(scenario))


def baseline_scores(bl: Block, part: str) -> dict[str, np.ndarray]:
    n = bl.ids[part].size
    gtr = BV.segment_groups(bl.X["train"], bl.feats, k=bl.k)
    gpt = BV.segment_groups(bl.X[part], bl.feats, k=bl.k)
    return {"uniform": BV.uniform_scores(bl.A["train"], bl.Y["train"], k=bl.k, n=n),
            "segment": BV.segment_scores(gtr, bl.A["train"], bl.Y["train"], gpt, k=bl.k)}


# ---------------------------------------------------------------- 解码与评价
def decode(bl: Block, part: str, s: np.ndarray | None, *, scenario: str, qs: list[int], method: str, config: str,
           arm: int | None = None, T_soft: float | None = None, budgets: dict[int, int] | None = None
           ) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """一次打分多档解码：每档以整批 Bmax 求 B（限臂前算），交 M3 分配器；A0 不求解。budgets 给定时按绝对预算（同 S0 绝对预算口径）。"""
    C, M = bl.cost(scenario, part)
    Mu = BV.restrict(M, arm) if arm is not None else M
    E = np.tile(bl.e, (bl.ids[part].size, 1))
    rows, lists = [], []
    for q in qs:
        B = int(budgets[q]) if budgets is not None else AV.budget(C, M, q)
        if s is None:
            act = np.zeros(bl.ids[part].size, dtype=np.int64)
            sol = {"claim": "CERTIFIED", "rel_gap": 0.0, "spend": 0, "repair_rate": 0.0}
        else:
            sol = AV.solve(s, C, Mu, B, bl.ids[part])
            act = sol["actions"]
        ev = NU.evaluate_list(act, bl.m[part], bl.A[part], bl.Y[part], E) if part in bl.A else {}
        use = MT.paid_arm_usage(act, bl.k)
        row = {"item": bl.key, "partition": part, "scenario": scenario, "method": method, "config": config, "q": q,
               "budget": B, "spend": int(C[np.arange(act.size), act].sum()), "slack": B - int(C[np.arange(act.size), act].sum()),
               "claim": sol["claim"], "rel_gap": sol["rel_gap"], "repair_rate": sol["repair_rate"], "arm": arm,
               "category": use["category"], "sends": use["sends"], **{f"n_A{j}": use["n_by_arm"][j] for j in range(bl.k)},
               **{f"{k_}": v for k_, v in ev.items() if k_ in ("dr", "dm", "ipw", "hits", "ess", "estimable")}}
        if T_soft is not None and s is not None:
            lay = MT.reach_layers(s, C, Mu, B=B, row_id=bl.ids[part], T=T_soft)
            row |= {"soft_send_prob": lay["soft_send_prob"], "native_spend": lay["native"]["spend"],
                    "native_sends": lay["native"]["sends"], "repair_only_sends": lay["repair_only"]["sends"],
                    "repair_only_spend": lay["repair_only"]["spend"], "max_paid_relative_score": lay["max_paid_relative_score"]}
        rows.append(row)
        lists.append(pd.DataFrame({"item": bl.key, "partition": part, "scenario": scenario, "method": method, "config": config,
                                   "q": q, "row_id": bl.ids[part], "action": act}))
    return rows, lists
