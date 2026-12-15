"""内容指纹：数据、切分成员、配置与预测文件的 SHA256，用于策略冻结与缓存来源校验。

- 数组指纹按 dtype + shape + 原始字节计算，行序变化会改变 `order` 指纹；
- 集合指纹先排序再计算，只反映成员（与行序无关）；
- JSON 指纹按键排序、紧凑序列化，浮点数按 repr 保留全部精度。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.utils.reproducibility import to_builtin


def array_sha256(*arrays: Any) -> str:
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(np.asarray(a))
        h.update(f"{arr.dtype.str}|{arr.shape}|".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def set_sha256(ids: Any) -> str:
    """成员指纹：排序后的 int64 行标识。"""
    return array_sha256(np.sort(np.asarray(ids, dtype=np.int64)))


def json_sha256(obj: Any) -> str:
    text = json.dumps(to_builtin(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def files_sha256(paths: Iterable[Path]) -> str:
    """多个文件的联合指纹（按文件名排序，名字与内容都计入）。"""
    h = hashlib.sha256()
    for p in sorted((Path(p) for p in paths), key=lambda p: p.name):
        h.update(p.name.encode())
        h.update(file_sha256(p).encode())
    return h.hexdigest()


def git_state(root: Path) -> dict[str, Any]:
    """当前提交与工作区是否有未提交改动（无 git 时返回 None）。"""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
