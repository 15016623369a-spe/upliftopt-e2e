"""全局随机种子、结构化 JSON 落盘与耗时/内存监控。"""
from __future__ import annotations

import json
import os
import platform
import random
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """锁定 Python / NumPy 随机源；LightGBM、econml 等另行显式传入 seed。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def to_builtin(o: Any) -> Any:
    """把 numpy / pandas / Path 等对象转成可 JSON 序列化的内置类型；NaN/Inf 记为 null。"""
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_builtin(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, Path):
        return o.name
    if hasattr(o, "to_dict") and callable(o.to_dict):
        try:
            return to_builtin(o.to_dict(orient="records"))
        except TypeError:
            return to_builtin(o.to_dict())
    return o


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def peak_rss_gb() -> float:
    """进程峰值常驻内存（macOS 返回字节，Linux 返回 KB）。"""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine(),
                            "cpu_count": os.cpu_count(), "python": platform.python_version(),
                            "memory_total_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9}
    try:
        import psutil
        info["memory_available_gb"] = psutil.virtual_memory().available / 1e9
    except ImportError:  # pragma: no cover
        pass
    versions = {}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "econml", "pyarrow", "torch"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            versions[mod] = None
    info["packages"] = versions
    return info


def available_memory_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except ImportError:  # pragma: no cover
        return float("nan")


@contextmanager
def track_stage(stage: str, run_meta: Path, extra: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """记录阶段耗时、峰值内存与硬件环境，合并写入 run_meta.json。"""
    info: dict[str, Any] = dict(extra or {})
    t0 = time.perf_counter()
    yield info
    meta = load_json(run_meta) if run_meta.exists() else {"stages": {}}
    meta["hardware"] = hardware_info()
    meta.setdefault("stages", {})[stage] = {"seconds": round(time.perf_counter() - t0, 2),
                                            "peak_rss_gb": round(peak_rss_gb(), 3), **info}
    save_json(meta, run_meta)


class Timer:
    """with Timer() as tm: ...; tm.seconds"""

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self.t0
