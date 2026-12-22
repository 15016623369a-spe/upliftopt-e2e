"""V3 配置：按数据集读取 configs/v3/<dataset>.yaml，并严格校验。

拒绝：重复键、YAML 合并键、未知字段、缺少字段、非有限值、布尔冒充整数、路径穿越、ID 冲突，
以及数据版本、特征、动作、切分、成本、预算、训练、选择、推断、种子和矩阵之间的语义矛盾。
比例与倍率用分数字符串（如 "1/3"）表示，按精确有理数校验。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from src.v3.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "v3"
SCHEMA_ID = "upliftopt-v3.1"
DATASETS = ("hillstrom", "semi_synthetic", "synthetic")
MODES = ("smoke", "dev", "full")
DATA_LABELS = {"hillstrom": "RETROSPECTIVE", "semi_synthetic": "SEMI_SYNTHETIC", "synthetic": "SYNTHETIC_DO_NOT_REPORT"}
SYNTHETIC_LABEL = "SYNTHETIC_DO_NOT_REPORT"
COST_LABEL = "SIMULATED_COST"
METHODS = ("B4-Tree", "B4-Neural", "P1", "D1-StopGrad", "D1-Implicit")
PRIMARY_CONTRAST = ["D1-Implicit", "B4"]
SECONDARY_FAMILY = [["P1", "B4"], ["D1-Implicit", "P1"], ["D1-Implicit", "D1-StopGrad"]]
LAYERS = {"hillstrom": ("primary", "budget", "price", "secondary_outcome"),
          "semi_synthetic": ("primary", "budget", "price", "mechanism"),
          "synthetic": ("primary", "budget", "price")}
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


# ---------------------------------------------------------------- 严格 YAML
class _StrictLoader(yaml.SafeLoader):
    """拒绝重复键与合并键的 SafeLoader。"""


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    out: dict[str, Any] = {}
    for key_node, value_node in node.value:
        line = key_node.start_mark.line + 1
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise ConfigError(f"不允许 YAML 合并键 <<（第 {line} 行）")
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, str):
            raise ConfigError(f"键必须是字符串（第 {line} 行：{key!r}）")
        if key in out:
            raise ConfigError(f"重复键 {key!r}（第 {line} 行）")
        out[key] = loader.construct_object(value_node, deep=True)
    return out


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _reject_non_finite(v: Any, path: str = "") -> None:
    if isinstance(v, float) and not math.isfinite(v):
        raise ConfigError(f"{path or '<根>'}: 非有限数值 {v!r}")
    if isinstance(v, dict):
        for k, x in v.items():
            _reject_non_finite(x, f"{path}.{k}" if path else k)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            _reject_non_finite(x, f"{path}[{i}]")


# ---------------------------------------------------------------- 结构规格
class Spec:
    def check(self, v: Any, path: str) -> Any:  # pragma: no cover - 抽象
        raise NotImplementedError


def _range(v: Any, lo: Any, hi: Any, path: str) -> None:
    if lo is not None and v < lo:
        raise ConfigError(f"{path}: {v} 低于下限 {lo}")
    if hi is not None and v > hi:
        raise ConfigError(f"{path}: {v} 超过上限 {hi}")


class Int(Spec):
    def __init__(self, lo: int | None = None, hi: int | None = None):
        self.lo, self.hi = lo, hi

    def check(self, v, path):
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f"{path}: 应为整数，得到 {v!r}")
        _range(v, self.lo, self.hi, path)
        return v


class Num(Spec):
    def __init__(self, lo: float | None = None, hi: float | None = None):
        self.lo, self.hi = lo, hi

    def check(self, v, path):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"{path}: 应为数值，得到 {v!r}")
        if not math.isfinite(v):
            raise ConfigError(f"{path}: 非有限数值 {v!r}")
        _range(v, self.lo, self.hi, path)
        return v


_FRAC_RE = re.compile(r"^(\d+(/\d+)?|\d*\.\d+)$")


def to_fraction(v: Any, path: str = "") -> Fraction:
    """精确有理数：整数、"a/b"、十进制字符串或有限浮点数（按其十进制字面值）。"""
    if isinstance(v, bool):
        raise ConfigError(f"{path}: 应为分数，得到布尔值")
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ConfigError(f"{path}: 非有限数值 {v!r}")
        return Fraction(repr(v))
    if isinstance(v, str) and _FRAC_RE.match(v):
        try:
            return Fraction(v)
        except ZeroDivisionError:
            raise ConfigError(f"{path}: 分母为零 {v!r}") from None
    raise ConfigError(f"{path}: 应为分数（如 \"1/3\"），得到 {v!r}")


class Frac(Spec):
    def __init__(self, lo: Fraction | int | None = None, hi: Fraction | int | None = None):
        self.lo, self.hi = lo, hi

    def check(self, v, path):
        f = to_fraction(v, path)
        _range(f, self.lo, self.hi, path)
        return str(f)


class Str(Spec):
    def __init__(self, choices: tuple[str, ...] | None = None, pattern: str | None = None):
        self.choices, self.pattern = choices, re.compile(pattern) if pattern else None

    def check(self, v, path):
        if not isinstance(v, str) or not v:
            raise ConfigError(f"{path}: 应为非空字符串，得到 {v!r}")
        if self.choices is not None and v not in self.choices:
            raise ConfigError(f"{path}: {v!r} 不在允许值 {list(self.choices)} 中")
        if self.pattern is not None and not self.pattern.fullmatch(v):
            raise ConfigError(f"{path}: {v!r} 不符合格式 {self.pattern.pattern}")
        return v


class Hex(Str):
    def __init__(self, n: int):
        super().__init__(pattern=f"[0-9a-f]{{{n}}}")


class Bool(Spec):
    def check(self, v, path):
        if not isinstance(v, bool):
            raise ConfigError(f"{path}: 应为布尔值，得到 {v!r}")
        return v


class Opt(Spec):
    def __init__(self, inner: Spec):
        self.inner = inner

    def check(self, v, path):
        return None if v is None else self.inner.check(v, path)


class RelPath(Spec):
    """仓库或数据根内的相对路径：禁止绝对路径、~、..、.、反斜杠和空段。"""

    def check(self, v, path):
        if not isinstance(v, str) or not v:
            raise ConfigError(f"{path}: 路径应为非空字符串")
        bad = (v.startswith(("/", "~")) or "\\" in v or "\x00" in v or ":" in v
               or any(part in ("", ".", "..") for part in v.split("/")))
        if bad or PurePosixPath(v).is_absolute():
            raise ConfigError(f"{path}: 路径 {v!r} 不合法（只允许根内相对路径，禁止 ..、.、~、绝对路径与反斜杠）")
        return v


class List(Spec):
    def __init__(self, item: Spec, min_len: int = 0, max_len: int | None = None, unique: bool = False):
        self.item, self.min_len, self.max_len, self.unique = item, min_len, max_len, unique

    def check(self, v, path):
        if not isinstance(v, list):
            raise ConfigError(f"{path}: 应为列表，得到 {v!r}")
        if len(v) < self.min_len or (self.max_len is not None and len(v) > self.max_len):
            raise ConfigError(f"{path}: 列表长度 {len(v)} 不在 [{self.min_len}, {self.max_len}] 内")
        out = [self.item.check(x, f"{path}[{i}]") for i, x in enumerate(v)]
        if self.unique:
            keys = [json.dumps(x, sort_keys=True) for x in out]
            if len(set(keys)) != len(keys):
                raise ConfigError(f"{path}: 列表元素重复")
        return out


class Map(Spec):
    def __init__(self, fields: dict[str, Spec], optional: tuple[str, ...] = ()):
        self.fields, self.optional = fields, set(optional)

    def check(self, v, path):
        if not isinstance(v, dict):
            raise ConfigError(f"{path or '<根>'}: 应为映射，得到 {v!r}")
        unknown = sorted(set(v) - set(self.fields))
        if unknown:
            raise ConfigError(f"{path or '<根>'}: 未知字段 {unknown}")
        missing = sorted(set(self.fields) - set(v) - self.optional)
        if missing:
            raise ConfigError(f"{path or '<根>'}: 缺少字段 {missing}")
        return {k: spec.check(v[k], f"{path}.{k}" if path else k) for k, spec in self.fields.items() if k in v}


class DictOf(Spec):
    def __init__(self, key: Spec, value: Spec, min_len: int = 0):
        self.key, self.value, self.min_len = key, value, min_len

    def check(self, v, path):
        if not isinstance(v, dict):
            raise ConfigError(f"{path}: 应为映射，得到 {v!r}")
        if len(v) < self.min_len:
            raise ConfigError(f"{path}: 至少需要 {self.min_len} 项")
        return {self.key.check(k, f"{path}<键>"): self.value.check(x, f"{path}.{k}") for k, x in v.items()}


# ---------------------------------------------------------------- 各段规格
SEED = Int(0, 2**32 - 1)
SCEN = r"[A-Z][A-Z0-9]{0,7}"
PCT = Int(1, 100)
LGBM = Map({"num_leaves": Int(2, 4096), "learning_rate": Num(1e-4, 1.0), "max_rounds": Int(1, 100_000),
            "early_stopping": Int(1, 10_000), "min_child_samples": Int(1, 10_000_000)})
GRID_NUM = List(Num(1e-9, 1e6), min_len=1, unique=True)
TIER = Map({"base": Str(pattern=SCEN), "order": Str(choices=("hash", "proxy_ascending", "proxy_descending")),
            "multipliers": List(Frac(lo=Fraction(0)), min_len=1)})
COMMON: dict[str, Spec] = {
    "schema": Str(choices=(SCHEMA_ID,)),
    "dataset": Str(),
    "labels": Map({"data": Str(), "cost": Str()}),
    "baseline": Map({"v2_commit": Hex(40), "record": RelPath()}),
    "features": List(Str(pattern=r"[A-Za-z_][A-Za-z0-9_]*"), min_len=1, unique=True),
    "forbidden_columns": List(Str(), min_len=1, unique=True),
    "actions": List(Map({"id": Int(0, 15), "name": Str(), "label": Str()}), min_len=2, max_len=16),
    "outcomes": Map({"primary": Str(), "secondary": Opt(Str())}),
    "costs": Map({"primary": Str(pattern=SCEN),
                  "base": DictOf(Str(pattern=SCEN), List(Int(0, 10**6), min_len=1), min_len=1),
                  "tiered": DictOf(Str(pattern=SCEN), TIER),
                  "hash_salt": Str(), "proxy": Str(choices=("max_nonreference_uplift",))}),
    "budget": Map({"q_primary_pct": PCT, "q_sensitivity_pct": List(PCT, min_len=1, unique=True)}),
    "crossfit": Map({"n_folds": Int(2, 20), "fold_seed": SEED, "strata": Str(choices=("action",)), "lgbm": LGBM,
                      "single_class_smoothing": Num(1e-6, 10.0)}),
    "training": Map({
        "pto": Map({"lgbm": LGBM, "heads": List(Str(choices=("probability", "dr_regression")), min_len=1, unique=True)}),
        "neural": Map({"hidden": List(Int(1, 4096), min_len=1), "activation": Str(choices=("relu",)),
                       "optimizer": Str(choices=("adamw",)), "learning_rate": Num(1e-7, 1.0),
                       "weight_decay": Num(0.0, 1.0), "batch_size": Int(1, 1 << 20),
                       "pretrain_epochs": Int(0, 1000), "finetune_epochs": Int(0, 1000)}),
        "p1": Map({"temperature": GRID_NUM, "eta": GRID_NUM}),
        "d1": Map({"temperature": GRID_NUM, "alpha": List(Num(0.0, 1e6), min_len=1, unique=True),
                   "root": Map({"lambda_start": Num(1e-12, 1e12), "max_doublings": Int(1, 1000),
                                "max_bisections": Int(1, 10_000)})}),
        "calibration": Map({"enabled": Bool()}),
    }),
    "selection": Map({"split": Str(choices=("select",)), "metric": Str(choices=("hard_dr",)),
                      "tie_break": List(Str(choices=("lower_cost", "name")), min_len=1, unique=True),
                      "max_configs_per_route": Int(1, 4)}),
    "inference": Map({
        "estimator": Str(choices=("dr",)), "side_estimators": List(Str(choices=("dm", "ipw")), unique=True),
        "bootstrap_reps": Int(1, 100_000), "alpha": Num(1e-4, 0.5),
        "primary": Map({"contrast": List(Str(), min_len=2, max_len=2), "scenario": Str(pattern=SCEN), "q_pct": PCT,
                        "seed": SEED, "unit": Str(choices=("per_1000",))}),
        "secondary_family": List(List(Str(), min_len=2, max_len=2), min_len=1, unique=True),
        "multiplicity": Str(choices=("holm",)), "planning_reps": Int(1, 100_000), "mde_factor": Num(0.0, 100.0),
        "delta": Opt(Num()),
    }),
    "seeds": Map({"primary": SEED, "stability": List(SEED, unique=True)}),
    "methods": List(Str(choices=METHODS), min_len=len(METHODS), max_len=len(METHODS), unique=True),
    "matrix": DictOf(Str(), Map({"scenarios": List(Str(pattern=SCEN), min_len=1, unique=True),
                                 "q_pct": List(PCT, min_len=1, unique=True),
                                 "seeds": Str(choices=("all", "primary")),
                                 "worlds": List(Str(), min_len=1, unique=True), "outcome": Str()},
                                optional=("worlds", "outcome")), min_len=1),
    "modes": DictOf(Str(choices=MODES), Map({
        "source": Str(choices=("synthetic", "real")), "n_rows": Opt(Int(100, 10**8)),
        "lgbm_max_rounds": Int(1, 100_000), "neural_pretrain_epochs": Int(0, 1000),
        "neural_finetune_epochs": Int(0, 1000), "bootstrap_reps": Int(1, 100_000), "planning_reps": Int(1, 100_000),
        "layers": List(Str(), min_len=1, unique=True), "seeds": Str(choices=("primary", "all"))}), min_len=1),
}
PROPENSITY = List(Frac(lo=Fraction(0), hi=Fraction(1)), min_len=2)
SIMULATION = Map({
    "seed_root": SEED, "mode_codes": DictOf(Str(choices=MODES), Int(0, 99), min_len=1),
    "streams": Map({"action": Int(0, 99), "outcome": Int(0, 99)}), "replicate": Int(0, 10**6),
    "primary_world": Str(),
    "worlds": DictOf(Str(pattern=r"[A-Z]\d"), Map({"id": Int(0, 99), "effects": Str(choices=("zero", "linear", "nonlinear")),
                                                   "propensity": PROPENSITY}), min_len=1),
})
# 半合成与合成：动作随世界重新生成，Cal / Select 按加盐哈希序等分，成员与世界无关
PV_HASH = Map({"salt": Str(), "strata": Str(choices=("hash",))})
RATIOS = Map({"train": PCT, "model_valid": PCT, "policy_valid": PCT, "test": PCT})
SCHEMAS: dict[str, Map] = {
    "hillstrom": Map(COMMON | {
        "data": Map({"raw_file": RelPath(), "raw_sha256": Hex(64), "version": Str(), "expected_rows": Int(1),
                     "arm_counts": List(Int(0), min_len=2), "design_probs": PROPENSITY,
                     "v2_split_manifest": RelPath(),
                     "processed": Map({s: RelPath() for s in ("train", "model_valid", "policy_valid", "test")})}),
        "splits": Map({"sizes": Map({s: Int(1) for s in ("train", "model_valid", "policy_valid", "test")}),
                       "strata": Str(choices=("arm2_plus_outcome",)),
                       "seeds": Map({"outer": SEED, "valid": SEED}),
                       "policy_valid": Map({"cal": Int(1), "select": Int(1), "seed": SEED,
                                            "strata": Str(choices=("action",))})}),
    }),
    "semi_synthetic": Map(COMMON | {
        "data": Map({"source_file": RelPath(), "columns": List(Str(), min_len=2, unique=True), "pool_rows": Int(1),
                     "pool_salt": Str(), "slices": Map({m: Map({"offset": Int(0), "n": Int(1)}) for m in ("dev", "full")}),
                     "z_clip": Num(0.1, 100.0)}),
        "splits": Map({"ratios_pct": RATIOS, "salts": DictOf(Str(choices=MODES), Str(), min_len=1),
                       "policy_valid": PV_HASH}),
        "simulation": SIMULATION,
    }),
    "synthetic": Map(COMMON | {
        "data": Map({"generator": Str(choices=("toy_v31",)), "n_features": Int(1, 1000), "propensity": PROPENSITY}),
        "splits": Map({"ratios_pct": RATIOS, "salts": DictOf(Str(choices=MODES), Str(), min_len=1),
                       "policy_valid": PV_HASH}),
        "simulation": SIMULATION,
    }),
}


# ---------------------------------------------------------------- 语义校验
def _fail(msg: str) -> None:
    raise ConfigError(msg)


def _check_probs(probs: list[str], k: int, path: str) -> None:
    fr = [Fraction(p) for p in probs]
    if len(fr) != k:
        _fail(f"{path}: 概率向量长度 {len(fr)} ≠ 动作数 {k}")
    if any(p <= 0 for p in fr) or sum(fr) != 1:
        _fail(f"{path}: 分配概率必须全部 > 0 且精确合计为 1，得到 {probs}")


def _semantic(c: dict[str, Any], dataset: str) -> None:
    if c["dataset"] != dataset:
        _fail(f"配置文件 {dataset}.yaml 的 dataset 字段为 {c['dataset']!r}，应为 {dataset!r}")
    if c["labels"]["data"] != DATA_LABELS[dataset]:
        _fail(f"labels.data: {dataset} 的数据标签必须是 {DATA_LABELS[dataset]}")
    if c["labels"]["cost"] != COST_LABEL:
        _fail(f"labels.cost: 成本标签必须是 {COST_LABEL}")

    # 动作
    acts = c["actions"]
    k = len(acts)
    if [a["id"] for a in acts] != list(range(k)):
        _fail(f"actions: 动作 id 必须按顺序为 0..{k - 1}（不得重复或缺号），得到 {[a['id'] for a in acts]}")
    if [a["name"] for a in acts] != [f"A{i}" for i in range(k)]:
        _fail(f"actions: 动作名必须依次为 A0..A{k - 1}，得到 {[a['name'] for a in acts]}")
    if len({a["label"] for a in acts}) != k:
        _fail("actions: 动作标签重复")

    # 特征
    feats, forb = set(c["features"]), set(c["forbidden_columns"])
    if feats & forb:
        _fail(f"features 与禁用列重叠：{sorted(feats & forb)}")
    outs = {c["outcomes"]["primary"]} | ({c["outcomes"]["secondary"]} if c["outcomes"]["secondary"] else set())
    if feats & outs:
        _fail(f"features 含结果列 {sorted(feats & outs)}（禁用）")

    # 成本情景
    base, tiered = c["costs"]["base"], c["costs"]["tiered"]
    if set(base) & set(tiered):
        _fail(f"costs: 情景名在 base 与 tiered 中重复：{sorted(set(base) & set(tiered))}")
    for name, vec in base.items():
        if len(vec) != k:
            _fail(f"costs.base.{name}: 成本向量长度 {len(vec)} ≠ 动作数 {k}")
        if vec[0] != 0:
            _fail(f"costs.base.{name}: 参照动作 A0 的成本必须为 0")
    for name, t in tiered.items():
        if t["base"] not in base:
            _fail(f"costs.tiered.{name}: 基础情景 {t['base']} 不存在")
        for m in t["multipliers"]:
            for a, cost in enumerate(base[t["base"]]):
                if (Fraction(m) * cost).denominator != 1:
                    _fail(f"costs.tiered.{name}: 倍率 {m} × A{a} 成本 {cost} 不是整数点数")
    scenarios = set(base) | set(tiered)
    if c["costs"]["primary"] not in scenarios:
        _fail(f"costs.primary: 情景 {c['costs']['primary']} 不存在")

    # 种子与搜索空间
    seeds = c["seeds"]
    if seeds["primary"] in seeds["stability"]:
        _fail("seeds: 主种子不得出现在稳定性种子中（种子重复）")
    cap = c["selection"]["max_configs_per_route"]
    for route, (a, b) in (("p1", ("temperature", "eta")), ("d1", ("temperature", "alpha"))):
        n = len(c["training"][route][a]) * len(c["training"][route][b])
        if n > cap:
            _fail(f"training.{route}: 搜索 {n} 组，超过每路线至多四组（上限 {cap}）")

    # 推断：唯一主比较与预登记次要比较族
    inf = c["inference"]
    p = inf["primary"]
    if p["contrast"] != PRIMARY_CONTRAST:
        _fail(f"inference.primary: 唯一主比较必须是 {PRIMARY_CONTRAST}，得到 {p['contrast']}")
    if (p["scenario"], p["q_pct"], p["seed"]) != (c["costs"]["primary"], c["budget"]["q_primary_pct"], seeds["primary"]):
        _fail("inference.primary: 主比较的情景、q、种子必须与 costs.primary、budget.q_primary_pct、seeds.primary 一致")
    if inf["secondary_family"] != SECONDARY_FAMILY:
        _fail(f"inference.secondary_family: 预登记次要比较族必须是 {SECONDARY_FAMILY}")

    # 方法与矩阵
    if sorted(c["methods"]) != sorted(METHODS):
        _fail(f"methods: 必须恰为五个标识 {list(METHODS)}")
    allowed_layers = LAYERS[dataset]
    worlds = set(c.get("simulation", {}).get("worlds", {}))
    if "primary" not in c["matrix"]:
        _fail("matrix: 缺少 primary 层")
    for name, layer in c["matrix"].items():
        if name not in allowed_layers:
            _fail(f"matrix: {dataset} 不允许层 {name!r}（允许 {list(allowed_layers)}）")
        for s in layer["scenarios"]:
            if s not in scenarios:
                _fail(f"matrix.{name}: 成本情景 {s} 不存在")
        if worlds:
            if "worlds" not in layer:
                _fail(f"matrix.{name}: 缺少字段 ['worlds']")
            for w in layer["worlds"]:
                if w not in worlds:
                    _fail(f"matrix.{name}: 世界 {w} 不存在")
        elif "worlds" in layer:
            _fail(f"matrix.{name}: {dataset} 没有仿真世界")
        if ("outcome" in layer) != (name == "secondary_outcome"):
            _fail(f"matrix.{name}: outcome 只能且必须出现在 secondary_outcome 层")
        if name == "secondary_outcome" and layer["outcome"] != c["outcomes"]["secondary"]:
            _fail("matrix.secondary_outcome: outcome 必须等于 outcomes.secondary")
    prim = c["matrix"]["primary"]
    if c["costs"]["primary"] not in prim["scenarios"] or c["budget"]["q_primary_pct"] not in prim["q_pct"]:
        _fail("matrix.primary: 必须包含主情景与主预算")

    # 模式
    for m, mc in c["modes"].items():
        if dataset == "synthetic" and m != "smoke":
            _fail(f"modes: synthetic 只允许 smoke 模式，得到 {m}")
        want = "synthetic" if m == "smoke" else "real"
        if mc["source"] != want:
            _fail(f"modes.{m}: source 必须是 {want}")
        if (mc["n_rows"] is None) != (want == "real"):
            _fail(f"modes.{m}: 合成数据必须给 n_rows，真实数据必须为 null")
        for layer in mc["layers"]:
            if layer not in c["matrix"]:
                _fail(f"modes.{m}: 层 {layer} 不在 matrix 中")
        if "primary" not in mc["layers"]:
            _fail(f"modes.{m}: layers 必须包含 primary")
    if "smoke" not in c["modes"]:
        _fail("modes: 必须提供 smoke 模式")

    # 数据与切分
    if dataset == "hillstrom":
        d, sp = c["data"], c["splits"]
        if len(d["arm_counts"]) != k or sum(d["arm_counts"]) != d["expected_rows"]:
            _fail("data.arm_counts: 各臂人数长度须等于动作数且合计等于 expected_rows")
        _check_probs(d["design_probs"], k, "data.design_probs")
        if sum(sp["sizes"].values()) != d["expected_rows"]:
            _fail(f"splits.sizes: 切分人数合计 {sum(sp['sizes'].values())} ≠ {d['expected_rows']}")
        if sp["policy_valid"]["cal"] + sp["policy_valid"]["select"] != sp["sizes"]["policy_valid"]:
            _fail("splits.policy_valid: Cal + Select 必须等于 Policy Valid 人数")
    else:
        sp, sim = c["splits"], c["simulation"]
        if sum(sp["ratios_pct"].values()) != 100:
            _fail("splits.ratios_pct: 切分比例合计必须为 100")
        for m in c["modes"]:
            if m not in sp["salts"]:
                _fail(f"splits.salts: 缺少模式 {m} 的切分盐")
            if m not in sim["mode_codes"]:
                _fail(f"simulation.mode_codes: 缺少模式 {m}")
        if len(set(sim["mode_codes"].values())) != len(sim["mode_codes"]):
            _fail("simulation.mode_codes: 模式号重复")
        if sim["streams"]["action"] == sim["streams"]["outcome"]:
            _fail("simulation.streams: 动作流与结果流号重复")
        if len({w["id"] for w in sim["worlds"].values()}) != len(sim["worlds"]):
            _fail("simulation.worlds: 世界 id 重复")
        if sim["primary_world"] not in sim["worlds"]:
            _fail(f"simulation.primary_world: 世界 {sim['primary_world']} 不存在")
        for w, spec in sim["worlds"].items():
            _check_probs(spec["propensity"], k, f"simulation.worlds.{w}.propensity")
        if dataset == "semi_synthetic":
            d = c["data"]
            if d["columns"] != ["row_id", *c["features"]]:
                _fail("data.columns: 列白名单必须恰为 row_id + features")
            dev, full = d["slices"]["dev"], d["slices"]["full"]
            if dev["offset"] + dev["n"] > full["offset"] or full["offset"] + full["n"] > d["pool_rows"]:
                _fail("data.slices: dev 与 full 必须互斥且位于源池内")
        else:
            if c["data"]["n_features"] != len(c["features"]):
                _fail("data.n_features 与 features 长度不一致")
            _check_probs(c["data"]["propensity"], k, "data.propensity")


# ---------------------------------------------------------------- 对外接口
@dataclass(frozen=True)
class V3Config:
    dataset: str
    path: Path
    raw: dict[str, Any]
    file_sha256: str
    canonical_sha256: str

    @property
    def n_actions(self) -> int:
        return len(self.raw["actions"])

    @property
    def action_names(self) -> list[str]:
        return [a["name"] for a in self.raw["actions"]]

    @property
    def primary_seed(self) -> int:
        return int(self.raw["seeds"]["primary"])

    def mode_cfg(self, mode: str) -> dict[str, Any]:
        if mode not in self.raw["modes"]:
            raise ConfigError(f"{self.dataset} 不支持模式 {mode}（可用模式：{list(self.raw['modes'])}）")
        return self.raw["modes"][mode]

    def data_label(self, mode: str) -> str:
        return SYNTHETIC_LABEL if self.mode_cfg(mode)["source"] == "synthetic" else self.raw["labels"]["data"]

    def scenarios(self) -> list[str]:
        return [*self.raw["costs"]["base"], *self.raw["costs"]["tiered"]]


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_config(dataset: str, config_dir: Path | str | None = None) -> V3Config:
    """读取 <config_dir>/<dataset>.yaml（默认 configs/v3），严格校验后返回。"""
    if dataset not in DATASETS:
        raise ConfigError(f"未知数据集 {dataset!r}（可用：{list(DATASETS)}）")
    path = Path(config_dir or CONFIG_DIR) / f"{dataset}.yaml"
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")
    data = path.read_bytes()
    try:
        raw = yaml.load(data.decode("utf-8"), Loader=_StrictLoader)  # noqa: S506 - 严格 SafeLoader 子类
    except yaml.YAMLError as e:
        raise ConfigError(f"{path.name}: YAML 解析失败：{e}") from None
    _reject_non_finite(raw)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: 顶层必须是映射")
    if raw.get("dataset") != dataset:
        raise ConfigError(f"配置文件 {dataset}.yaml 的 dataset 字段为 {raw.get('dataset')!r}，应为 {dataset!r}")
    norm = SCHEMAS[dataset].check(raw, "")
    _semantic(norm, dataset)
    return V3Config(dataset, path, norm, hashlib.sha256(data).hexdigest(),
                    hashlib.sha256(canonical_json(norm).encode("utf-8")).hexdigest())


def validate_run_id(run_id: str, what: str = "run-id") -> str:
    """运行 ID 只允许字母数字开头的 [A-Za-z0-9_-]，不超过 64 字符；禁止 latest 一类指针名。"""
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id) or run_id.lower() == "latest":
        raise ConfigError(f"{what} {run_id!r} 不合法：须匹配 {RUN_ID_RE.pattern} 且不能是 latest")
    return run_id
