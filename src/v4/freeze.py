"""V4 冻结与签收的公共部件（M0 先提供哈希工具；--freeze 在 M5 实现，之前一律 NOT_RUN）。

冻结哈希只对内容计算，排除时间、日志与签收；签收文件独立绑定 full run_id、协议哈希、冻结哈希、确认人、原答复摘要与范围。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.v3.config import canonical_json
from src.v3.run import sha256_file

EXCLUDE_KEYS = ("created_utc", "time_utc", "timing", "logs", "signoff")


def content_sha(obj: Any) -> str:
    """规范 JSON 哈希；顶层的时间、计时、日志与签收字段不参与。"""
    if isinstance(obj, dict):
        obj = {k: v for k, v in obj.items() if k not in EXCLUDE_KEYS}
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def hash_files(root: Path, rels: list[str]) -> dict[str, str | None]:
    root = Path(root)
    return {r: (sha256_file(root / r) if (root / r).is_file() else None) for r in sorted(rels)}


def changed(root: Path, recorded: dict[str, str | None]) -> list[str]:
    now = hash_files(root, list(recorded))
    return sorted(r for r in recorded if now[r] != recorded[r])
