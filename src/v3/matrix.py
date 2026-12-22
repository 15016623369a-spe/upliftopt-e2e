"""M6 控制实验矩阵：单元枚举与逐单元重训（锁定主单元的模型种类与超参，其他单元只重训不重选）。

- 单元 = (层, 世界, 成本情景, q, 模型种子, 结果)；敏感性一次只变一项；仿真重复号恒为 0；
- 模型种子不改变世界、分区与预算；
- 与预算无关的 PTO（B4-Tree、B4-Neural）按 (世界, 种子) 训练一次，复用相同输入的预测，但每个单元都重新分配；
- P1 与两种 D1 在每个单元重训（从该 (世界, 种子) 的共享起点复制、重置优化器、相同批序）；
- 次要结果层（Hillstrom conversion）不训练，只评价冻结的 visit 策略；
- 所有模型落盘，供 M7 在 Test 上生成名单。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.v3 import allocation as AL
from src.v3 import baselines as BL
from src.v3 import costs as K
from src.v3 import direct as P1
from src.v3 import dr
from src.v3 import implicit as IM
from src.v3 import neural as NN
from src.v3 import pto
from src.v3.access import LabelGate
from src.v3.config import V3Config
from src.v3.crossfit import ConstantModel
from src.v3.data import read_columns
from src.v3.errors import AcceptanceError
from src.v3.run import atomic_write_bytes, load_json

PARTS = ("train", "model_valid", "select")
METHODS = ("B4-Tree", "B4-Neural", "B4", "P1", "D1-StopGrad", "D1-Implicit")
OUTCOME_COL = {"primary": "y", "secondary": "y2"}


@dataclass(frozen=True)
class Unit:
    layer: str
    world: str
    scenario: str
    q: int
    seed: int
    outcome: str            # 标签列：y（主结果）或 y2（次要结果）
    eval_only: bool
    is_primary: bool

    @property
    def key(self) -> str:
        return f"{self.layer}__{self.world}__{self.scenario}__q{self.q}__s{self.seed}__{self.outcome}"


def primary_world(cfg: V3Config) -> str:
    return "REAL" if cfg.dataset == "hillstrom" else cfg.raw["simulation"]["primary_world"]


def enumerate_units(cfg: V3Config, mode: str) -> list[Unit]:
    mc = cfg.mode_cfg(mode)
    prim_seed, stab = cfg.primary_seed, cfg.raw["seeds"]["stability"]
    w0, s0, q0 = primary_world(cfg), cfg.raw["costs"]["primary"], cfg.raw["budget"]["q_primary_pct"]
    units: list[Unit] = []
    for layer in mc["layers"]:
        L = cfg.raw["matrix"][layer]
        seeds = [prim_seed, *stab] if (L["seeds"] == "all" and mc["seeds"] == "all") else [prim_seed]
        worlds = L.get("worlds", [w0])
        outcome = "y2" if layer == "secondary_outcome" else "y"
        for w in worlds:
            for s in L["scenarios"]:
                for q in L["q_pct"]:
                    for seed in seeds:
                        prim = layer == "primary" and w == w0 and s == s0 and q == q0 and seed == prim_seed
                        units.append(Unit(layer, w, s, q, seed, outcome, layer == "secondary_outcome", prim))
    keys = [u.key for u in units]
    if len(set(keys)) != len(keys):
        raise AcceptanceError("矩阵单元重复")
    return units


def locked_choices(rd: Path) -> dict[str, Any]:
    """主种子主单元上 M3–M5 的选择，锁定给所有单元。"""
    m3 = load_json(rd / "m3_summary.json")
    p1 = load_json(rd / "p1_policy.json")
    d1 = load_json(rd / "mechanism_pairs.json")
    pc, dc = p1["configs"][p1["selected"]], d1["configs"][d1["selected"]]
    return {"B4": m3["B4"], "B4_Tree": m3["B4_Tree"], "P1": {"name": p1["selected"], "T": pc["T"], "eta": pc["eta"]},
            "D1": {"name": d1["selected"], "T": dc["T"], "alpha": dc["alpha"]}}


def cost_path(rd: Path, cfg: V3Config, scenario: str, world: str, part: str) -> Path:
    t = cfg.raw["costs"]["tiered"].get(scenario)
    if t is not None and t["order"].startswith("proxy"):
        return rd / "costs" / scenario / world / f"{part}.parquet"
    return rd / "costs" / scenario / f"{part}.parquet"


def load_costs(path: Path, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = read_columns(path, ["row_id", *[f"c_A{j}" for j in range(k)], *[f"m_A{j}" for j in range(k)]])
    return (t["row_id"].to_numpy(np.int64), t[[f"c_A{j}" for j in range(k)]].to_numpy(np.int64),
            t[[f"m_A{j}" for j in range(k)]].to_numpy(bool))


class Trainer:
    def __init__(self, rd: Path, cfg: V3Config, mode: str, gate: LabelGate, locked: dict[str, Any]):
        self.rd, self.cfg, self.mode, self.gate, self.locked = rd, cfg, mode, gate, locked
        self.k, self.feats = cfg.n_actions, cfg.raw["features"]
        self.mc, self.ncfg = cfg.mode_cfg(mode), cfg.raw["training"]["neural"]
        amap = load_json(rd / "action_map.json")
        self.e = {w: np.array([float(Fraction(p)) for p in v]) for w, v in amap["propensity_by_world"].items()}
        feat = {p: read_columns(rd / "data" / "features" / f"{p}.parquet", ["row_id", *self.feats]) for p in PARTS}
        self.ids = {p: f["row_id"].to_numpy(np.int64) for p, f in feat.items()}
        self.X = {p: f[self.feats].to_numpy(np.float64) for p, f in feat.items()}
        self._world: dict[tuple[str, str], dict[str, Any]] = {}
        self._init: dict[tuple[str, int], dict[str, Any]] = {}
        self._pto: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        self.artifacts: dict[str, list[str]] = {}
        self.timing: dict[str, float] = {}

    # ------------------------------------------------ 数据
    def world(self, w: str, outcome: str = "y") -> dict[str, Any]:
        key = (w, outcome)
        if key not in self._world:
            cols = ["row_id", "a", outcome]
            lab = {p: self.gate.read(p, lambda q_=self.rd / "data" / w / "labels" / f"{p}.parquet": read_columns(q_, cols),
                                     expected_ids=self.ids[p]) for p in PARTS}
            A = {p: lab[p]["a"].to_numpy(np.int64) for p in PARTS}
            Y = {p: lab[p][outcome].to_numpy(np.float64) for p in PARTS}
            G = {}
            for p in PARTS:
                nu = read_columns(self.rd / "nuisance" / w / outcome / f"{p}.parquet",
                                  ["row_id", *[f"m_A{j}" for j in range(self.k)]])
                if not np.array_equal(nu["row_id"].to_numpy(np.int64), self.ids[p]):
                    raise AcceptanceError(f"{w}/{outcome}/{p} 公共预测行序不一致")
                G[p] = dr.gamma(nu[[f"m_A{j}" for j in range(self.k)]].to_numpy(np.float64), A[p], Y[p],
                                np.tile(self.e[w], (A[p].size, 1)))
            self._world[key] = {"A": A, "Y": Y, "G": G, "g_tr": dr.g_matrix(G["train"])}
        return self._world[key]

    def costs(self, scenario: str, world: str, part: str):
        cid, C, M = load_costs(cost_path(self.rd, self.cfg, scenario, world, part), self.k)
        if not np.array_equal(cid, self.ids[part]):
            raise AcceptanceError(f"成本表 {scenario}/{world}/{part} 行序不一致")
        return C, M

    def _save(self, group: str, path: Path, data: bytes) -> None:
        atomic_write_bytes(path, data)
        self.artifacts.setdefault(group, []).append(path.relative_to(self.rd).as_posix())

    def _tick(self, name: str, t0: float) -> None:
        self.timing[name] = self.timing.get(name, 0.0) + time.perf_counter() - t0

    # ------------------------------------------------ 与预算无关的部分（按世界 × 种子）
    def init(self, w: str, seed: int) -> dict[str, Any]:
        key = (w, seed)
        if key not in self._init:
            if w == primary_world(self.cfg) and seed == self.cfg.primary_seed:
                self._init[key] = NN.load_init(self.rd / "shared_init.pt")
            else:
                t0 = time.perf_counter()
                d = self.world(w)
                init = NN.pretrain(self.X["train"], d["A"]["train"], d["Y"]["train"], k=self.k, cfg=self.ncfg, seed=seed,
                                   epochs=self.mc["neural_pretrain_epochs"])
                p = self.rd / "models" / "m6" / "init" / f"{w}_s{seed}.pt"
                NN.save_init(p, init)
                self.artifacts.setdefault("init", []).append(p.relative_to(self.rd).as_posix())
                self._tick("pretrain_s", t0)
                self._init[key] = init
        return self._init[key]

    def init_path(self, w: str, seed: int) -> str:
        if w == primary_world(self.cfg) and seed == self.cfg.primary_seed:
            return "shared_init.pt"
        return f"models/m6/init/{w}_s{seed}.pt"

    def pto_scores(self, w: str, seed: int) -> dict[str, np.ndarray]:
        key = (w, seed)
        if key not in self._pto:
            d = self.world(w)
            t0 = time.perf_counter()
            tp = dict(self.cfg.raw["training"]["pto"]["lgbm"])
            tp["max_rounds"] = min(tp["max_rounds"], self.mc["lgbm_max_rounds"])
            kind = self.locked["B4_Tree"].split("/")[1]
            if kind == "probability":
                head = pto.fit_prob_head(self.X["train"], d["A"]["train"], d["Y"]["train"], self.X["model_valid"],
                                         d["A"]["model_valid"], d["Y"]["model_valid"], k=self.k, params=tp, seed=seed,
                                         smoothing=float(self.cfg.raw["crossfit"]["single_class_smoothing"]))
            else:
                head = pto.fit_dr_head(self.X["train"], d["g_tr"], self.X["model_valid"], dr.g_matrix(d["G"]["model_valid"]),
                                       k=self.k, params=tp, seed=seed)
            for j, s in enumerate(head.model_strings()):
                self._save("b4_tree", self.rd / "models" / "m6" / "b4tree" / f"{w}_s{seed}" / f"{kind}_{j}.txt", s.encode())
            self._tick("tree_s", t0)
            t0 = time.perf_counter()
            init = self.init(w, seed)
            neural, _ = NN.finetune(init, self.X["train"], d["A"]["train"], d["Y"]["train"], cfg=self.ncfg, seed=seed,
                                    epochs=self.mc["neural_finetune_epochs"])
            self._save("b4_neural", self.rd / "models" / "m6" / "b4neural" / f"{w}_s{seed}.pt",
                       _state_bytes(neural))
            self._tick("neural_finetune_s", t0)
            self._pto[key] = {"B4-Tree": head.scores(self.X["select"]),
                              "B4-Neural": NN.scores(neural, init["std"], self.X["select"])}
        return self._pto[key]

    # ------------------------------------------------ 每个单元
    def run_unit(self, u: Unit) -> list[dict[str, Any]]:
        k, rows = self.k, np.arange(self.ids["select"].size)
        d = self.world(u.world)
        Ctr, Mtr = self.costs(u.scenario, u.world, "train")
        Cs, Ms = self.costs(u.scenario, u.world, "select")
        cmax = K.scenario_max_points(self.cfg, u.scenario)
        B_tr = K.budget_points(K.bmax(Ctr, Mtr), u.q)
        B_sel = K.budget_points(K.bmax(Cs, Ms), u.q)
        b_n = B_tr / self.ids["train"].size / cmax
        init = self.init(u.world, u.seed)
        scores: dict[str, np.ndarray] = {}
        files: dict[str, list[str]] = {}
        secs: dict[str, float] = {}
        errors: dict[str, str] = {}
        t0 = time.perf_counter()
        ps = self.pto_scores(u.world, u.seed)
        scores["B4-Tree"], scores["B4-Neural"] = ps["B4-Tree"], ps["B4-Neural"]
        scores["B4"] = ps["B4-Neural"] if self.locked["B4"] == "B4-Neural" else ps["B4-Tree"]
        tag = f"{u.world}_s{u.seed}"
        files["B4-Tree"] = [p for p in self.artifacts.get("b4_tree", []) if f"/{tag}/" in p]
        files["B4-Neural"] = [p for p in self.artifacts.get("b4_neural", []) if p.endswith(f"{tag}.pt")]
        files["B4"] = files["B4-Neural"] if self.locked["B4"] == "B4-Neural" else files["B4-Tree"]
        for m in ("B4-Tree", "B4-Neural", "B4"):
            secs[m] = 0.0
        secs["B4-Tree"] = time.perf_counter() - t0
        lk = self.locked
        try:
            t1 = time.perf_counter()
            res = P1.train_p1(init, self.X["train"], d["g_tr"], Ctr / cmax, Mtr, b_n=b_n, T=lk["P1"]["T"],
                              eta=lk["P1"]["eta"], cfg=self.ncfg, seed=u.seed, epochs=self.mc["neural_finetune_epochs"])
            p = self.rd / "models" / "m6" / "p1" / f"{u.key}.pt"
            self._save("p1", p, _state_bytes(res["model"]))
            scores["P1"], files["P1"] = P1.preference_scores(res["model"], init["std"], self.X["select"]), [
                p.relative_to(self.rd).as_posix()]
            secs["P1"] = time.perf_counter() - t1
            self._tick("p1_s", t1)
        except (AcceptanceError, RuntimeError, ValueError) as e:
            errors["P1"] = str(e)
        for br, imp in (("D1-StopGrad", False), ("D1-Implicit", True)):
            try:
                t1 = time.perf_counter()
                res = IM.train_d1(init, self.X["train"], d["A"]["train"], d["Y"]["train"], d["g_tr"], Ctr / cmax, Mtr,
                                  b_n=b_n, T=lk["D1"]["T"], alpha=lk["D1"]["alpha"], implicit=imp, cfg=self.ncfg,
                                  seed=u.seed, epochs=self.mc["neural_finetune_epochs"])
                p = self.rd / "models" / "m6" / "d1" / br / f"{u.key}.pt"
                self._save("d1", p, _state_bytes(res["model"]))
                scores[br], files[br] = NN.scores(res["model"], init["std"], self.X["select"]), [p.relative_to(self.rd).as_posix()]
                secs[br] = time.perf_counter() - t1
                tr = res["trace"]
                secs[br + "_activation"] = float(np.mean([t["status"] == "active" for t in tr]))
                self._tick("d1_s", t1)
            except (AcceptanceError, RuntimeError, ValueError) as e:
                errors[br] = str(e)
        out = []
        Gs = d["G"]["select"]
        for m in METHODS:
            base = {"unit": u.key, "layer": u.layer, "world": u.world, "scenario": u.scenario, "q_pct": u.q,
                    "seed": u.seed, "outcome": u.outcome, "method": m, "is_primary": u.is_primary,
                    "budget": B_sel, "init": self.init_path(u.world, u.seed),
                    "locked": {"B4": lk["B4"], "B4-Tree": lk["B4_Tree"], "B4-Neural": "B4-Neural",
                               "P1": lk["P1"]["name"], "D1-StopGrad": lk["D1"]["name"],
                               "D1-Implicit": lk["D1"]["name"]}[m]}
            if m in errors or m not in scores:
                out.append(base | {"status": "FAIL", "error": errors.get(m, "未产生评分")})
                continue
            r = AL.allocate(scores[m], Cs, Ms, B_sel, self.ids["select"])
            if r.status != "FEASIBLE":
                out.append(base | {"status": "FAIL", "error": "分配不可行"})
                continue
            AL.recompute(r.actions, scores[m], Cs, Ms)
            share = np.bincount(r.actions, minlength=k) / rows.size
            out.append(base | {"status": "OK", "error": "", "select_dr": float(Gs[rows, r.actions].mean()),
                               "spend": int(Cs[rows, r.actions].sum()), "single_paid_arm": BL.single_paid_arm(r.actions),
                               **{f"share_A{j}": float(share[j]) for j in range(k)},
                               "optimal_claim": r.optimal_claim, "rel_gap": r.rel_gap, "train_seconds": round(secs.get(m, 0), 3),
                               "activation_rate": secs.get(m + "_activation"), "model_files": ";".join(files.get(m, [])),
                               "_actions": r.actions, "_scores": scores[m]})
        return out


def _state_bytes(model: torch.nn.Module) -> bytes:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def load_tree_head(rd: Path, files: list[str], kind: str) -> pto.TreeHead:
    """M7 用：从模型字符串重建 B4-Tree 头（常数模型以 JSON 存）。"""
    import json

    import lightgbm as lgb

    from src.v3.crossfit import BoosterModel
    models = []
    for f in sorted(files, key=lambda x: int(Path(x).stem.rsplit("_", 1)[1])):
        s = (rd / f).read_text()
        if s.startswith("{"):
            models.append(ConstantModel(json.loads(s)["constant"]))
        else:
            b = lgb.Booster(model_str=s)
            models.append(BoosterModel(b, b.current_iteration()))
    return pto.TreeHead(f"B4-Tree/{kind}", models, kind)
