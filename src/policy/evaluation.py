"""评估阶段的数据入口：预测文件不含标签，评估时按 row_id 与切分文件中的标签合并。

- 读取 Test 之前必须已经通过 require_frozen（ctx.run_id 已设置），否则拒绝；
- Test 的行标识顺序哈希必须与切分清单一致；
- 合并严格一对一，缺行、多行或重复行都报错（同长度检查发现不了行序错位）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import split_path
from src.policy.registry import PolicyError
from src.utils.config import RunContext
from src.utils.fingerprint import array_sha256
from src.utils.reproducibility import load_json

CRITEO_LABELS = ("treatment", "visit", "conversion")
HILLSTROM_LABELS = ("arm", "visit", "conversion", "spend")


def attach_labels(preds: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """按 row_id 一对一合并；行序一致时走快速路径。"""
    if "row_id" not in preds or "row_id" not in labels:
        raise PolicyError("预测文件或标签缺少 row_id，无法对齐")
    overlap = (set(preds.columns) & set(labels.columns)) - {"row_id"}
    if overlap:
        raise PolicyError(f"预测文件不应含标签列 {sorted(overlap)}")
    if len(preds) == len(labels) and np.array_equal(preds["row_id"].to_numpy(), labels["row_id"].to_numpy()):
        return pd.concat([preds.reset_index(drop=True), labels.drop(columns="row_id").reset_index(drop=True)], axis=1)
    if preds["row_id"].duplicated().any() or labels["row_id"].duplicated().any():
        raise PolicyError("row_id 存在重复")
    out = preds.merge(labels, on="row_id", how="left", validate="one_to_one", indicator=True)
    if len(preds) != len(labels) or (out["_merge"] != "both").any():
        raise PolicyError("预测文件与标签的行标识集合不一致")
    return out.drop(columns="_merge")


def _check_test_access(ctx: RunContext, dataset: str, split: str, row_id: np.ndarray) -> None:
    if split != "test":
        return
    if ctx.run_id is None:
        raise PolicyError("Test 标签只能在策略冻结并校验通过后读取（先调用 require_frozen）")
    sp = load_json(ctx.artifacts / "splits.json")[dataset]["splits"]["test"]
    if array_sha256(np.asarray(row_id, dtype=np.int64)) != sp["row_order_sha256"]:
        raise PolicyError("Test 切分文件的行标识与切分清单不一致")


def load_scored(ctx: RunContext, target: str, split: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Criteo：某目标在某切分上的预测分 + nuisance + 标签（treatment / visit / conversion）。"""
    preds = pd.read_parquet(ctx.processed / f"preds_{target}_{split}.parquet", columns=columns and ["row_id", *columns])
    labels = pd.read_parquet(split_path(ctx, "criteo", split), columns=["row_id", *CRITEO_LABELS])
    _check_test_access(ctx, "criteo", split, labels["row_id"].to_numpy())
    return attach_labels(preds, labels)


def load_hillstrom_scored(ctx: RunContext, split: str) -> pd.DataFrame:
    preds = pd.read_parquet(ctx.processed / f"hillstrom_preds_{split}.parquet")
    labels = pd.read_parquet(split_path(ctx, "hillstrom", split), columns=["row_id", *HILLSTROM_LABELS])
    _check_test_access(ctx, "hillstrom", split, labels["row_id"].to_numpy())
    return attach_labels(preds, labels)


def load_features(ctx: RunContext, split: str, features: list[str]) -> pd.DataFrame:
    """处理前特征（含 row_id，不含任何标签）。"""
    return pd.read_parquet(split_path(ctx, "criteo", split), columns=["row_id", *features])
