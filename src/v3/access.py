"""标签访问守卫：读标签前先验运行身份、冻结凭据与阶段权限，读取后再验成员与顺序。

不复用 V2 `src/policy/evaluation.py`：其同序快速路径会跳过重复检查，且旧入口在读标签之后才校验。
本守卫不缓存任何标签；每次读取都重新判定，未授权时底层读取器一次都不调用。

权限规则
- 未知分区或标签种类一律拒绝；
- 真值矩阵（半合成 μ*，kind="truth"）只允许 M7、full 或 smoke、且持有已验证冻结凭据；
- Test 标签：dev 一律拒绝（dev 只用开发数据）；其余模式只允许 M7 且持有本运行的已验证冻结凭据；
  Hillstrom 旧 Test（真实数据，非 smoke 合成样本）的回放还需负责人签收（H3）；
- smoke 没有真实数据根。
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.v3.errors import AccessDenied

PARTITIONS = ("train", "model_valid", "policy_valid", "cal", "select", "test")
KINDS = ("factual", "truth")


@dataclass(frozen=True)
class FreezeCredential:
    """冻结凭据。`_verified` 只能由冻结包校验函数（M6）在核对协议与冻结单哈希后置为 True。"""
    run_id: str
    protocol_sha256: str
    frozen_policy_sha256: str
    signoff: bool
    _verified: bool = field(default=False, repr=False)

    @property
    def verified(self) -> bool:
        return self._verified


@dataclass
class LabelGate:
    dataset: str
    mode: str
    run_id: str
    stage: str
    freeze: FreezeCredential | None = None
    log_path: Path | None = None
    data_root: Path | None = None

    # ------------------------------------------------------------ 判定
    def _deny_reason(self, partition: str, kind: str) -> str | None:
        if partition not in PARTITIONS:
            return f"未知分区 {partition!r}"
        if kind not in KINDS:
            return f"未知标签种类 {kind!r}"
        needs_freeze = kind == "truth" or partition == "test"
        if not needs_freeze:
            return None
        what = "仿真真值" if kind == "truth" else "Test 标签"
        if kind == "truth" and self.dataset == "hillstrom":
            return "Hillstrom 没有真值矩阵"
        if partition == "test" and self.mode == "dev":
            return "dev 模式只用开发数据，禁止访问 Test"
        if self.stage != "M7":
            return f"{what}只允许在 M7 评价阶段读取（当前 {self.stage}）"
        cred = self.freeze
        if cred is None or not cred.verified:
            return f"读取{what}前必须持有已验证的冻结凭据"
        if cred.run_id != self.run_id:
            return f"冻结凭据属于运行 {cred.run_id}，不是 {self.run_id}"
        if self.dataset == "hillstrom" and self.mode != "smoke" and partition == "test" and not cred.signoff:
            return "Hillstrom 旧 Test 回放需负责人确认冻结单（H3）后才能读取"
        return None

    def _log(self, partition: str, kind: str, granted: bool, reason: str | None, n: int | None = None) -> None:
        if self.log_path is None:
            return
        row = {"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id,
               "dataset": self.dataset, "mode": self.mode, "stage": self.stage, "partition": partition, "kind": kind,
               "granted": granted, "reason": reason, "n_rows": n}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def check(self, partition: str, kind: str = "factual") -> None:
        """未授权时抛 AccessDenied 并记一条拒绝日志。"""
        reason = self._deny_reason(partition, kind)
        if reason is not None:
            self._log(partition, kind, False, reason)
            raise AccessDenied(f"拒绝读取 {self.dataset}/{partition}/{kind}：{reason}")

    def read(self, partition: str, reader: Callable[[], pd.DataFrame], *, expected_ids: np.ndarray,
             kind: str = "factual", id_col: str = "row_id") -> pd.DataFrame:
        """先判定权限，再调用读取器，最后按 ID 一对一对齐到 expected_ids 的顺序。"""
        self.check(partition, kind)
        frame = reader()
        out = align_by_id(expected_ids, frame, id_col)
        self._log(partition, kind, True, None, len(out))
        return out

    def require_data_root(self) -> Path:
        if self.mode == "smoke":
            raise AccessDenied("smoke 模式不依赖真实路径，不提供数据根")
        if self.data_root is None:
            raise AccessDenied("未设置数据根")
        return self.data_root


def _int_ids(values: Any, side: str) -> np.ndarray:
    s = pd.Series(values) if not isinstance(values, pd.Series) else values
    if s.isna().any():
        raise AccessDenied(f"{side} 的 ID 含空值")
    if not (pd.api.types.is_integer_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype)):
        raise AccessDenied(f"{side} 的 ID 类型必须是整数，得到 {s.dtype}")
    return s.to_numpy(dtype=np.int64)


def align_by_id(expected_ids: Any, frame: pd.DataFrame, id_col: str = "row_id") -> pd.DataFrame:
    """严格一对一对齐：ID 为非空整数、两侧各自唯一、集合相等，然后按 expected_ids 的顺序重排。"""
    if id_col not in frame.columns:
        raise AccessDenied(f"右侧缺少 ID 列 {id_col}")
    left = _int_ids(expected_ids, "左侧")
    right = _int_ids(frame[id_col], "右侧")
    if np.unique(left).size != left.size:
        raise AccessDenied("左侧 ID 重复")
    if np.unique(right).size != right.size:
        raise AccessDenied("右侧 ID 重复")
    if left.size != right.size or not np.array_equal(np.sort(left), np.sort(right)):
        raise AccessDenied("两侧 ID 集合不相等")
    idx = pd.Index(right).get_indexer(left)
    if (idx < 0).any():  # pragma: no cover - 集合相等时不可能发生
        raise AccessDenied("ID 对齐失败")
    out = frame.iloc[idx].reset_index(drop=True)
    if not np.array_equal(out[id_col].to_numpy(dtype=np.int64), left):  # pragma: no cover - 防御性复核
        raise AccessDenied("对齐后顺序与期望不一致")
    return out
