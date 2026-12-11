"""自动防穿越守卫：在特征矩阵进入任何模型前强制校验。

拦截规则（columns 为列规格：treatment / post_treatment / outcomes / id_like）
1. 处理变量（S-Learner 内部显式拼接除外，须 allow_treatment=True）。
2. 处理后变量 exposure（只允许在 RCT 审计的 LATE / Wald 估计中出现，永不入模）。
3. 结果列：目标列本身，以及非目标结果列（目标为 visit 时禁用 conversion，反之亦然）。
4. ID / 时间衍生列（id、user_id、timestamp ...），大小写不敏感。
5. 白名单：给定 allowed（Criteo 为 f0–f11）时，白名单外的任何列都报错。
6. 改名穿越：特征数值与任一被封禁列完全相同则报错。
另外校验 Train / Valid / Test 行号零重叠。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


class LeakageError(RuntimeError):
    """特征集合含处理后变量 / 结果列 / 处理变量 / ID 列，或切分存在重叠。"""


def forbidden_columns(target: str, columns: Mapping, allow_treatment: bool = False) -> set[str]:
    banned = (set(columns.get("post_treatment", [])) | set(columns["outcomes"])
              | set(columns.get("id_like", [])) | {target})
    if not allow_treatment:
        banned.add(columns["treatment"])
    return banned


def assert_feature_safe(features: Iterable[str], target: str, columns: Mapping, *,
                        allowed: Iterable[str] | None = None, allow_treatment: bool = False) -> list[str]:
    """返回校验通过的特征列表；任何违规直接抛出 LeakageError。"""
    feats = list(features)
    if not feats:
        raise LeakageError("特征集合为空")
    if len(set(feats)) != len(feats):
        raise LeakageError("特征列存在重复")
    if target not in columns["outcomes"]:
        raise LeakageError(f"目标 {target} 不在结果列 {columns['outcomes']} 中")
    banned = {b.lower() for b in forbidden_columns(target, columns, allow_treatment)}
    hit = [f for f in feats if f.lower() in banned]
    if hit:
        raise LeakageError(f"特征集合包含被封禁列 {hit}（目标={target}）：处理后变量 / 结果列 / 处理变量 / ID 列不得入模")
    if allowed is not None:
        allow = set(allowed) | ({columns["treatment"]} if allow_treatment else set())
        outside = [f for f in feats if f not in allow]
        if outside:
            raise LeakageError(f"特征 {outside} 不在处理前协变量白名单内")
    return feats


def guard_matrix(df: pd.DataFrame, features: Iterable[str], target: str, columns: Mapping, *,
                 allowed: Iterable[str] | None = None, allow_treatment: bool = False) -> np.ndarray:
    """校验后取出 float32 特征矩阵，并检查没有特征是被封禁列的改名副本。"""
    feats = assert_feature_safe(features, target, columns, allowed=allowed, allow_treatment=allow_treatment)
    X = df[feats].to_numpy(dtype=np.float32)
    refs = [c for c in forbidden_columns(target, columns, allow_treatment) if c in df.columns]
    for col in refs:
        ref = df[col].to_numpy(dtype=np.float32)
        for j, f in enumerate(feats):
            if f != columns["treatment"] and np.array_equal(X[:, j], ref):
                raise LeakageError(f"特征 {f} 与被封禁列 {col} 数值完全相同，疑似改名穿越")
    return X


def assert_disjoint_splits(parts: Mapping[str, np.ndarray], n_total: int | None = None) -> None:
    """三段行号两两不相交；给定 n_total 时还要求恰好覆盖全部行。"""
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = np.intersect1d(parts[a], parts[b])
            if inter.size:
                raise LeakageError(f"{a} 与 {b} 存在 {inter.size} 行重叠")
    if n_total is not None:
        allidx = np.concatenate(list(parts.values()))
        if allidx.size != n_total or np.unique(allidx).size != n_total:
            raise LeakageError("切分未恰好覆盖全部样本")
