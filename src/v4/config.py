"""V4 配置：configs/v4/base.yaml + <mode>.yaml 严格覆盖，输出解析后的单一 JSON。

- 复用 V3 的严格 YAML（拒绝重复键、合并键）、非有限值拦截与结构规格；
- 覆盖规则：模式文件只能覆盖 base 已有的键；映射递归合并，标量与列表整体替换；类型必须一致（整数可覆盖浮点）；
- 语义校验：标签、数据块容量与互斥、切分比例、世界与分配概率、成本整数性、预算档互斥、搜索上限、比较对象、阶段表。
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import yaml

from src.v3.config import (Bool, DictOf, Frac, Int, List, Map, Num, Opt, RelPath, Str, _reject_non_finite, _StrictLoader,
                           canonical_json, validate_run_id)
from src.v3.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "v4"
SCHEMA_ID = "upliftopt-v4.0"
MODES = ("smoke", "dev", "pilot", "full", "bench")
STAGES = tuple(f"M{i}" for i in range(10))
METHODS = ("A0", "uniform", "segment", "B4-Tree", "B4-Neural", "P1-30", "D1-30", "D1-30-Stop", "MB", "MB-Stop", "MB-Gap",
           "B4-Neural-single", "MB-Gap-single")
SYNTHETIC_MODES = ("smoke", "bench")
__all__ = ["load_config", "V4Config", "MODES", "STAGES", "METHODS", "validate_run_id"]

PCT = Int(0, 100)
QLIST = List(PCT, min_len=1, unique=True)
GRID = List(Num(1e-9, 1e6), min_len=1, unique=True)
STAGE_LIST = List(Str(choices=STAGES), min_len=1, unique=True)
PROP = List(Frac(lo=Fraction(0), hi=Fraction(1)), min_len=5, max_len=5)
PAIR = List(Str(), min_len=2, max_len=2)

SCHEMA = Map({
    "schema": Str(choices=(SCHEMA_ID,)), "mode": Str(choices=MODES),
    "labels": Map({"semi": Str(choices=("SEMI_SYNTHETIC",)), "hillstrom": Str(choices=("RETROSPECTIVE",)),
                   "synthetic": Str(choices=("SYNTHETIC_DO_NOT_REPORT",)), "cost": Str(choices=("SIMULATED_COST",))}),
    "v3": Map({"configs": Map({"hillstrom": RelPath(), "semi_synthetic": RelPath()}), "baseline": RelPath(),
               "inventory": RelPath(), "regression": RelPath(), "history_runs": List(RelPath(), min_len=1, unique=True)}),
    "data": Map({
        "source": Str(choices=("real", "synthetic")),
        "semi": Map({"source_file": RelPath(), "columns": List(Str(), min_len=2, unique=True), "pool_rows": Int(1),
                     "v3_pool_salt": Str(), "v3_used_head": Int(0), "pool_salt": Str(), "block_size": Int(1),
                     "blocks": Map({"dev": List(Int(0), min_len=1, unique=True), "pilot": List(Int(0), min_len=1, unique=True),
                                    "full_first": Int(0), "full_max": Int(1)}),
                     "split_salt": Str(pattern=r".*\{block\}.*"),
                     "split_pct": Map({p: Int(1, 100) for p in ("train", "model_valid", "cal", "select", "eval")}),
                     "z_clip": Num(0.1, 100.0)}),
        "hillstrom": Map({"partitions": Map({p: Int(1) for p in ("train", "model_valid", "policy_valid")}),
                          "cal_select": Map({"cal": Int(1), "select": Int(1), "seed": Int(0)})}),
        "synthetic": Map({"n_rows": Int(100, 10 ** 7), "arms": List(Int(2, 16), min_len=1, unique=True)}),
    }),
    "simulation": Map({"seed_root": Int(0), "mode_codes": Map({m: Int(0, 99) for m in MODES}),
                       "streams": Map({"action": Int(0, 99), "outcome": Int(0, 99)}), "primary_world": Str(),
                       "worlds": DictOf(Str(pattern=r"G[0-9]|Gneg"),
                                        Map({"id": Int(0, 99), "effects": Str(choices=("zero", "linear", "nonlinear", "negative")),
                                             "propensity": PROP}), min_len=1)}),
    "costs": Map({"primary": Str(), "three_arm": DictOf(Str(pattern=r"[A-Z][A-Z0-9]*"), List(Int(0), min_len=3, max_len=3)),
                  "five_arm": DictOf(Str(pattern=r"[A-Z][A-Z0-9]*"), List(Int(0), min_len=5, max_len=5)),
                  "tiered": DictOf(Str(pattern=r"S[0-9]"), Str(choices=("hash", "proxy_ascending", "proxy_descending"))),
                  "multipliers": List(Frac(lo=Fraction(0)), min_len=1), "hash_salt": Str()}),
    "budgets": Map({"train_q": QLIST, "valid_q": QLIST, "formal_q": QLIST, "extrapolation_q": QLIST, "boundary_q": QLIST,
                    "fixed_train_q": PCT}),
    "crossfit": Map({"n_folds": Int(2, 20), "seed": Int(0), "single_class_smoothing": Num(1e-6, 10.0)}),
    "training": Map({"neural": Map({"hidden": List(Int(1, 4096), min_len=1), "activation": Str(choices=("relu",)),
                                    "optimizer": Str(choices=("adamw",)), "learning_rate": Num(1e-7, 1.0),
                                    "weight_decay": Num(0.0, 1.0), "pretrain_epochs": Int(0, 1000), "finetune_epochs": Int(0, 1000),
                                    "batch_three_arm": Int(1, 1 << 20), "batch_five_arm": Int(1, 1 << 20)}),
                     "lgbm_max_rounds": Int(1, 100_000)}),
    "search": Map({"max_configs": Int(1, 4), "p1": Map({"T": GRID, "eta": GRID}), "d1": Map({"T": GRID, "alpha": GRID}),
                   "mb": Map({"T": GRID, "alpha": GRID}),
                   "mb_gap": Map({"beta": GRID, "epsilon": Num(0.0, 10.0)})}),
    "selection": Map({"split": Str(choices=("select",)), "q": QLIST, "metric": Str(choices=("hard_dr_mean",)),
                      "tie_break": List(Str(choices=("lower_mean_spend", "name")), min_len=1, unique=True), "seed": Int(0)}),
    "pilot": Map({"n_blocks": Int(1, 100), "eval_q": QLIST, "delta_examples": List(Num(1e-6, 1e6), min_len=1, unique=True),
                  "r_min": Int(1, 1000), "r_max": Int(1, 1000), "mde_factor": Num(0.0, 100.0)}),
    "inference": Map({"primary": Map({"contrast": PAIR, "world": Str(), "scenario": Str(), "q": QLIST}),
                      "secondary": List(PAIR, min_len=1, unique=True), "multiplicity": Str(choices=("holm",)),
                      "alpha": Num(1e-4, 0.5), "resample_reps": Int(1, 10 ** 6), "resample_seed": Int(0)}),
    "diagnostics": Map({"seeds": List(Int(0), unique=True), "first_blocks": Int(1, 100), "scenarios": List(Str(), unique=True),
                        "worlds": List(Str(), unique=True), "methods_min": List(Str(), min_len=1, unique=True),
                        "engineering_single_q": QLIST}),
    "seeds": Map({"primary": Int(0, 2 ** 32 - 1)}),
    "methods": List(Str(choices=METHODS), min_len=1, unique=True),
    "oracle": Map({"small_batches": Int(1, 1000), "batch_rows": Int(2, 10_000)}),
    "bench": Map({"sizes": List(Int(100, 10 ** 8), min_len=1, unique=True), "arms": List(Int(2, 16), min_len=1, unique=True),
                  "cold_runs": Int(1, 100), "warm_warmup": Int(0, 100), "warm_runs": Int(1, 10_000), "seed": Int(0)}),
    "runtime": Map({"threads": Int(1, 256), "device": Str(choices=("cpu",)), "deterministic": Bool()}),
    "stages": Map({m: STAGE_LIST for m in MODES}),
})


def _load(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path.name}")
    data = path.read_bytes()
    try:
        raw = yaml.load(data.decode("utf-8"), Loader=_StrictLoader)  # noqa: S506 - 严格 SafeLoader 子类
    except yaml.YAMLError as e:
        raise ConfigError(f"{path.name}: YAML 解析失败：{e}") from None
    _reject_non_finite(raw)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: 顶层必须是映射")
    return raw, hashlib.sha256(data).hexdigest()


def _kind(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "dict"
    return "null" if v is None else type(v).__name__


def merge_strict(base: dict[str, Any], over: dict[str, Any], path: str = "") -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        p = f"{path}.{k}" if path else k
        if k not in base:
            raise ConfigError(f"{p}: 未知覆盖键（只能覆盖 base.yaml 已有的键）")
        kb, kv = _kind(base[k]), _kind(v)
        if kb == "dict":
            if kv != "dict":
                raise ConfigError(f"{p}: 类型不符，base 为映射，覆盖为 {kv}")
            out[k] = merge_strict(base[k], v, p)
            continue
        if kb != kv and not (kb == "float" and kv == "int"):
            raise ConfigError(f"{p}: 类型不符，base 为 {kb}，覆盖为 {kv}")
        out[k] = v
    return out


def _fail(msg: str) -> None:
    raise ConfigError(msg)


def _semantic(c: dict[str, Any], mode: str) -> None:
    if (c["data"]["source"] == "synthetic") != (mode in SYNTHETIC_MODES):
        _fail(f"data.source: {mode} 必须使用{'合成' if mode in SYNTHETIC_MODES else '真实'}数据（smoke / bench 只用纯合成）")
    s = c["data"]["semi"]
    if s["columns"] != ["row_id"] + [f"f{i}" for i in range(12)]:
        _fail("data.semi.columns: 列白名单必须恰为 row_id + f0…f11")
    if sum(s["split_pct"].values()) != 100:
        _fail("data.semi.split_pct: 切分比例合计必须为 100")
    b = s["blocks"]
    full = list(range(b["full_first"], b["full_first"] + b["full_max"]))
    groups = [set(b["dev"]), set(b["pilot"]), set(full)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        _fail("data.semi.blocks: 开发、先导与正式块必须互斥")
    cap = (s["pool_rows"] - s["v3_used_head"]) // s["block_size"]
    if max(max(g) for g in groups) >= cap:
        _fail(f"data.semi.blocks: 源池扣除 V3 已用后只有 {cap} 个整块，块号越界")
    if c["pilot"]["n_blocks"] > len(b["pilot"]):
        _fail("pilot.n_blocks 超过先导块数")
    sim = c["simulation"]
    if sim["primary_world"] not in sim["worlds"]:
        _fail("simulation.primary_world 不存在")
    if len({w["id"] for w in sim["worlds"].values()}) != len(sim["worlds"]):
        _fail("simulation.worlds: 世界编号重复")
    for w, spec in sim["worlds"].items():
        pr = [Fraction(x) for x in spec["propensity"]]
        if any(x <= 0 for x in pr) or sum(pr) != 1:
            _fail(f"simulation.worlds.{w}: 分配概率必须全部 > 0 且合计为 1")
    if len(set(sim["mode_codes"].values())) != len(MODES):
        _fail("simulation.mode_codes: 模式码重复")
    co = c["costs"]
    for arm, key in ((3, "three_arm"), (5, "five_arm")):
        for name, vec in co[key].items():
            if vec[0] != 0:
                _fail(f"costs.{key}.{name}: 参照动作 A0 的成本必须为 0")
            for m in co["multipliers"]:
                if any((Fraction(m) * x).denominator != 1 for x in vec):
                    _fail(f"costs.{key}.{name}: 倍率 {m} 后不是整数点数")
        if co["primary"] not in co[key]:
            _fail(f"costs.primary 不在 {key} 中")
    bu = c["budgets"]
    sets = {k: set(bu[k]) for k in ("train_q", "valid_q", "formal_q", "extrapolation_q")}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if sets[names[i]] & sets[names[j]]:
                _fail(f"budgets: 预算档 {names[i]} 与 {names[j]} 重叠")
    for k in names:
        if any(q <= 0 or q >= 100 for q in bu[k]):
            _fail(f"budgets.{k}: 训练 / 验证 / 正式 / 外推预算必须在 (0, 100) 内")
    if max(bu["extrapolation_q"]) <= max(bu["train_q"]):
        _fail("budgets.extrapolation_q 必须超出训练最大预算")
    if bu["fixed_train_q"] not in bu["train_q"]:
        _fail("budgets.fixed_train_q 必须是训练档之一")
    if c["selection"]["q"] != bu["valid_q"] or c["pilot"]["eval_q"] != bu["valid_q"]:
        _fail("selection.q 与 pilot.eval_q 必须等于验证档 budgets.valid_q")
    if c["inference"]["primary"]["q"] != bu["formal_q"]:
        _fail("inference.primary.q 必须等于正式内插档")
    se = c["search"]
    for k, (a, b2) in {"p1": ("T", "eta"), "d1": ("T", "alpha"), "mb": ("T", "alpha")}.items():
        if len(se[k][a]) * len(se[k][b2]) > se["max_configs"]:
            _fail(f"search.{k}: 每次搜索至多四组")
    if len(se["mb_gap"]["beta"]) > se["max_configs"]:
        _fail("search.mb_gap: 每次搜索至多四组")
    known = set(c["methods"])
    for pair in [c["inference"]["primary"]["contrast"], *c["inference"]["secondary"]]:
        for m in pair:
            if m not in known:
                _fail(f"inference: 比较对象 {m} 不在 methods 中")
    if c["inference"]["primary"]["contrast"] != ["MB-Gap", "B4-Neural"]:
        _fail("inference.primary: 唯一主比较必须是 MB-Gap − B4-Neural")
    for m in c["diagnostics"]["methods_min"]:
        if m not in known:
            _fail(f"diagnostics.methods_min: {m} 不在 methods 中")
    for w in c["diagnostics"]["worlds"]:
        if w not in sim["worlds"]:
            _fail(f"diagnostics.worlds: 世界 {w} 不存在")
    for m, st in c["stages"].items():
        if st[0] != "M0" or st != sorted(st, key=STAGES.index):
            _fail(f"stages.{m}: 必须以 M0 开头且按顺序排列")
    if c["pilot"]["r_min"] > c["pilot"]["r_max"]:
        _fail("pilot.r_min 不能大于 r_max")


@dataclass(frozen=True)
class V4Config:
    mode: str
    raw: dict[str, Any]
    file_sha256: dict[str, str]
    canonical_sha256: str
    config_dir: Path

    @property
    def primary_seed(self) -> int:
        return int(self.raw["seeds"]["primary"])

    @property
    def stages(self) -> list[str]:
        return list(self.raw["stages"][self.mode])

    @property
    def synthetic(self) -> bool:
        return self.raw["data"]["source"] == "synthetic"

    @property
    def data_label(self) -> str:
        return self.raw["labels"]["synthetic"] if self.synthetic else self.raw["labels"]["semi"]

    @property
    def dataset(self) -> str:                       # 供复用 V3 运行骨架的检查行使用
        return "v4"

    def resolved_json(self) -> dict[str, Any]:
        return {"mode": self.mode, "file_sha256": self.file_sha256, "canonical_sha256": self.canonical_sha256,
                "config": self.raw}


def load_config(mode: str, config_dir: Path | str | None = None) -> V4Config:
    if mode not in MODES:
        raise ConfigError(f"未知模式 {mode!r}（可用：{list(MODES)}）")
    d = Path(config_dir or CONFIG_DIR)
    base, sb = _load(d / "base.yaml")
    over, so = _load(d / f"{mode}.yaml")
    if base.get("mode") != "base":
        raise ConfigError("base.yaml 的 mode 字段必须为 base")
    if over.get("mode") != mode:
        raise ConfigError(f"{mode}.yaml 的 mode 字段为 {over.get('mode')!r}，应为 {mode!r}")
    merged = merge_strict({k: v for k, v in base.items() if k != "mode"}, {k: v for k, v in over.items() if k != "mode"})
    merged["mode"] = mode
    norm = SCHEMA.check(merged, "")
    _semantic(norm, mode)
    return V4Config(mode, norm, {"base": sb, mode: so},
                    hashlib.sha256(canonical_json(norm).encode("utf-8")).hexdigest(), d)
