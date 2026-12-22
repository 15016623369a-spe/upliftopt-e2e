"""V4 数据权限：读标签或真值之前判定，读取后按 ID 一对一对齐（复用 V3 align_by_id）。

- Hillstrom 只允许开发分区；旧 Test 永远拒绝（含 ID、含该分区的全表与整目录扫描）；Hillstrom 没有真值；
- 半合成 / 合成：Eval 的事实标签与所有真值 μ* 封存，只有已验证的解封凭据可读：
  pilot 在 M5（先导每块先冻结名单再读该块 12%、35% 档所需真值），full 在 M6（H2 签收后），smoke 在 M5 / M6（内部模拟签收）；
- 守卫不缓存任何标签；拒绝时底层读取器不被调用；
- 访问事件日志（M1）：每次读取前先持久化意图（fsync），对齐成功立即追加 read_ok，失败追加 read_failed；
  只追加不覆盖；首读取 = 最早成功事件；读取后断电留下的悬空意图标不确定，重试显式记录 retry_of；评价完成单独记 complete。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.v3.access import align_by_id
from src.v3.errors import AccessDenied

PARTITIONS = {"semi": ("train", "model_valid", "cal", "select", "eval"),
              "synthetic": ("train", "model_valid", "cal", "select", "eval"),
              "hillstrom": ("train", "model_valid", "policy_valid", "cal", "select")}
KINDS = ("factual", "truth")
UNSEAL_STAGE = {"pilot": ("M5",), "full": ("M6",), "smoke": ("M5", "M6")}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def _key(r: dict[str, Any]) -> tuple:
    return (r.get("dataset"), r.get("partition"), r.get("kind"), r.get("block"))


class AccessJournal:
    """只追加的访问事件日志（每行一事件，写后 fsync）。"""

    def __init__(self, path: Path):
        self.path = Path(path)

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def append(self, row: dict[str, Any]) -> dict[str, Any]:
        """追加一行（哈希链：prev = 上一行文本的 SHA-256，seq 递增），写后 fsync。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        prev = hashlib.sha256(lines[-1].encode("utf-8")).hexdigest() if lines else "0" * 64
        row = {"seq": len(lines) + 1, "prev": prev, "time": _now(), **row}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return row

    def intent(self, meta: dict[str, Any]) -> str:
        s = journal_summary(self.rows())
        pending = [i for i in s["uncertain"] if _key(s["_intents"][i]) == _key(meta)]
        iid = uuid.uuid4().hex
        self.append({"event": "intent", "intent_id": iid, **meta, "retry_of": pending[0] if pending else None})
        return iid

    def outcome(self, iid: str, event: str, **extra: Any) -> None:
        self.append({"event": event, "intent_id": iid, **extra})

    def complete(self, what: str, **extra: Any) -> None:
        self.append({"event": "complete", "what": what, **extra})


def verify_chain(path: Path) -> dict[str, Any]:
    """校验访问日志哈希链：逐行 seq 连续、prev 等于上一行哈希。返回行数、链头与首个断点。"""
    path = Path(path)
    if not path.exists():
        return {"ok": True, "n": 0, "head": "0" * 64, "broken_at": None}
    lines = path.read_text(encoding="utf-8").splitlines()
    prev = "0" * 64
    for i, ln in enumerate(lines, 1):
        try:
            r = json.loads(ln)
        except ValueError:
            return {"ok": False, "n": len(lines), "head": None, "broken_at": i}
        if r.get("seq") != i or r.get("prev") != prev:
            return {"ok": False, "n": len(lines), "head": None, "broken_at": i}
        prev = hashlib.sha256(ln.encode("utf-8")).hexdigest()
    return {"ok": True, "n": len(lines), "head": prev, "broken_at": None}


def head_at(path: Path, n: int) -> str | None:
    lines = Path(path).read_text(encoding="utf-8").splitlines() if Path(path).exists() else []
    if n == 0:
        return "0" * 64
    return hashlib.sha256(lines[n - 1].encode("utf-8")).hexdigest() if len(lines) >= n else None


def journal_summary(src: Path | list[dict[str, Any]]) -> dict[str, Any]:
    rows = AccessJournal(src).rows() if isinstance(src, (str, Path)) else list(src)
    intents = {r["intent_id"]: r for r in rows if r.get("event") == "intent"}
    outcome = {r["intent_id"]: r for r in rows if r.get("event") in ("read_ok", "read_failed")}
    ok = [r for r in rows if r.get("event") == "read_ok"]
    dangling = [i for i in intents if i not in outcome]
    resolved = [i for i in dangling if any(v.get("retry_of") == i and outcome.get(k, {}).get("event") == "read_ok"
                                           for k, v in intents.items())]
    seen, rec = set(), 0
    for r in ok:
        k = _key(intents.get(r["intent_id"], r))
        rec += k in seen
        seen.add(k)
    comp = [r["time"] for r in rows if r.get("event") == "complete"]
    return {"first_attempt_utc": min((r["time"] for r in intents.values()), default=None),
            "first_success_utc": min((r["time"] for r in ok), default=None),
            "completed_utc": max(comp) if comp else None, "n_intents": len(intents), "n_success": len(ok),
            "n_failed": sum(r.get("event") == "read_failed" for r in rows), "recoveries": rec,
            "uncertain": [i for i in dangling if i not in resolved], "uncertain_resolved_by_retry": resolved,
            "_intents": intents}


@dataclass(frozen=True)
class UnsealCredential:
    """解封凭据；`_verified` 只能由冻结 / 先导校验函数在核对哈希与签收后置 True。"""
    run_id: str
    scope: str                                   # pilot | full | smoke
    blocks: tuple[int, ...]
    protocol_sha256: str
    frozen_sha256: str
    approval_sha256: str | None = None
    _verified: bool = field(default=False, repr=False)

    @property
    def verified(self) -> bool:
        return self._verified


@dataclass
class LabelGateV4:
    dataset: str                                 # semi | hillstrom | synthetic
    mode: str
    run_id: str
    stage: str
    unseal: UnsealCredential | None = None
    log_path: Path | None = None

    def deny_reason(self, partition: str, kind: str = "factual", block: int | None = None) -> str | None:
        if self.dataset not in PARTITIONS:
            return f"未知数据集 {self.dataset}"
        if self.dataset == "hillstrom" and partition == "test":
            return "禁止重新打开 Hillstrom 旧 Test"
        if partition not in PARTITIONS[self.dataset]:
            return f"未知分区 {partition!r}"
        if kind not in KINDS:
            return f"未知标签种类 {kind!r}"
        if self.dataset == "hillstrom":
            return "Hillstrom 没有真值" if kind == "truth" else None
        if partition != "eval" and kind == "factual":
            return None
        what = "仿真真值" if kind == "truth" else "Eval 事实标签"
        c = self.unseal
        if c is None or not c.verified:
            return f"读取{what}须持有已验证的解封凭据"
        if c.run_id != self.run_id:
            return f"解封凭据属于运行 {c.run_id}"
        if c.scope != self.mode:
            return f"解封凭据范围 {c.scope} 与模式 {self.mode} 不符"
        if self.stage not in UNSEAL_STAGE.get(self.mode, ()):
            return f"{self.mode} 只允许在 {UNSEAL_STAGE.get(self.mode)} 解封（当前 {self.stage}）"
        if block is not None and block not in c.blocks:
            return f"块 {block} 不在解封范围 {list(c.blocks)}"
        return None

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_path is not None:
            AccessJournal(self.log_path).append({k: v for k, v in row.items() if k != "time"})

    def check(self, partition: str, kind: str = "factual", block: int | None = None) -> None:
        r = self.deny_reason(partition, kind, block)
        if r is not None:
            self._log({"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), "event": "denied",
                       "run_id": self.run_id, "stage": self.stage, "dataset": self.dataset, "partition": partition,
                       "kind": kind, "block": block, "reason": r})
            raise AccessDenied(f"拒绝读取 {self.dataset}/{partition}/{kind}：{r}")

    def read(self, partition: str, reader: Callable[[], pd.DataFrame], *, expected_ids: np.ndarray, kind: str = "factual",
             block: int | None = None, id_col: str = "row_id") -> pd.DataFrame:
        self.check(partition, kind, block)
        meta = {"run_id": self.run_id, "stage": self.stage, "dataset": self.dataset, "partition": partition, "kind": kind,
                "block": block}
        j = AccessJournal(self.log_path) if self.log_path is not None else None
        iid = j.intent(meta) if j else None                              # 读取前先持久化意图
        try:
            out = align_by_id(expected_ids, reader(), id_col)
        except Exception as e:                                          # 读取或对齐失败：显式记录（不是悬空）
            if j:
                j.outcome(iid, "read_failed", error=f"{type(e).__name__}: {e}"[:300], **meta)
            raise
        if j:
            j.outcome(iid, "read_ok", n_rows=len(out), **meta)          # 成功对齐立即追加并落盘（自带分区等字段，日志可单独阅读）
        return out
