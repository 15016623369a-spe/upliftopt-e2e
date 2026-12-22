"""Criteo 特征五臂半合成（SEMI_SYNTHETIC）与微型合成数据（SYNTHETIC_DO_NOT_REPORT）。

只投影读取 criteo_train.parquet 的 row_id、f0…f11；原 treatment / exposure / visit / conversion 一律不读。
每个模拟世界在固定 ID 顺序上用独立随机流先抽动作 A，再抽 Y ~ Bernoulli(μ*[i, A])。
种子：SeedSequence((seed_root, 模式号, 世界号, 重复号, 流号))，与模型种子无关。

    μ* = sigmoid(−2 + 0.4 z₀ + 0.3 z₁ + uₐ)
    G1/G3 linear     u = [0, 0.4 z₂, −0.4 z₂, 0.5 z₃, 0.6 z₄]
    G0 zero          u = 0
    G2 nonlinear     u = [0, 0.6 tanh(z₂z₃), −0.5 tanh(z₂z₃), 0.5 sin(z₄), 0.8·1[z₅>0] − 0.3]
三臂微型合成（只检软件行为）：linear u = [0, 0.4 z₂, −0.4 z₂ + 0.2]。
"""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.v3.data import salted_hash_order
from src.v3.errors import AcceptanceError

_POOL_COL = re.compile(r"^(row_id|f\d+)$")


def world_rng(sim: dict[str, Any], mode: str, world_id: int, stream: str) -> np.random.Generator:
    ss = np.random.SeedSequence((int(sim["seed_root"]), int(sim["mode_codes"][mode]), int(world_id),
                                 int(sim["replicate"]), int(sim["streams"][stream])))
    return np.random.default_rng(ss)


def covariate_rng(sim: dict[str, Any], mode: str) -> np.random.Generator:
    """合成协变量（smoke）专用流：世界号 99、流号 0，与动作 / 结果流互不重叠。"""
    ss = np.random.SeedSequence((int(sim["seed_root"]), int(sim["mode_codes"][mode]), 99, int(sim["replicate"]), 0))
    return np.random.default_rng(ss)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def effects(z: np.ndarray, kind: str, k: int) -> np.ndarray:
    n = z.shape[0]
    zero = np.zeros(n)
    if kind == "zero":
        return np.zeros((n, k))
    if k == 5 and kind == "linear":
        return np.stack([zero, 0.4 * z[:, 2], -0.4 * z[:, 2], 0.5 * z[:, 3], 0.6 * z[:, 4]], 1)
    if k == 5 and kind == "nonlinear":
        t = np.tanh(z[:, 2] * z[:, 3])
        return np.stack([zero, 0.6 * t, -0.5 * t, 0.5 * np.sin(z[:, 4]), 0.8 * (z[:, 5] > 0) - 0.3], 1)
    if k == 3 and kind == "linear":
        return np.stack([zero, 0.4 * z[:, 2], -0.4 * z[:, 2] + 0.2], 1)
    raise ValueError(f"未定义的效应：{kind}（K={k}）")


def mu_star(z: np.ndarray, kind: str, k: int) -> np.ndarray:
    base = -2.0 + 0.4 * z[:, 0] + 0.3 * z[:, 1]
    return _sig(base[:, None] + effects(z, kind, k))


def simulate_world(z: np.ndarray, world: dict[str, Any], sim: dict[str, Any], mode: str, k: int) -> dict[str, np.ndarray]:
    """z 的行须已按 row_id 升序（固定 ID 顺序）。返回日志动作 a、其已知概率 e、事实结果 y 与真值 μ*。"""
    n = z.shape[0]
    e_vec = np.array([float(Fraction(p)) for p in world["propensity"]])
    mu = mu_star(z, world["effects"], k)
    ua = world_rng(sim, mode, world["id"], "action").random(n)
    a = np.minimum(np.searchsorted(np.cumsum(e_vec), ua, side="right"), k - 1).astype(np.int64)
    uy = world_rng(sim, mode, world["id"], "outcome").random(n)
    y = (uy < mu[np.arange(n), a]).astype(np.int8)
    return {"a": a, "e": e_vec[a], "y": y, "mu": mu, "e_vec": e_vec}


def standardize(train: np.ndarray, x: np.ndarray, clip: float) -> tuple[np.ndarray, dict[str, Any]]:
    """训练集均值与标准差（ddof=0）；零方差列尺度取 1 并登记；结果裁到 ±clip。"""
    mean = train.mean(axis=0)
    sd = train.std(axis=0)
    zero = np.flatnonzero(sd == 0)
    scale = np.where(sd == 0, 1.0, sd)
    z = np.clip((x - mean) / scale, -clip, clip)
    return z, {"mean": mean.tolist(), "scale": scale.tolist(), "zero_variance": zero.tolist(), "clip": clip,
               "clipped_share": float(np.mean(np.abs((x - mean) / scale) > clip))}


def split_by_hash(ids: np.ndarray, salt: str, ratios_pct: dict[str, int]) -> dict[str, np.ndarray]:
    """按加盐哈希序切段；前几段取 floor(n×比例)，最后一段取余数。返回升序 ID。"""
    ids = np.asarray(ids, dtype=np.int64)
    srt = ids[salted_hash_order(ids, salt)]
    names = list(ratios_pct)
    out, start = {}, 0
    for i, name in enumerate(names):
        m = srt.size - start if i == len(names) - 1 else srt.size * ratios_pct[name] // 100
        out[name] = np.sort(srt[start:start + m])
        start += m
    return out


def pick_slices(ids: np.ndarray, salt: str, slices: dict[str, dict[str, int]]) -> dict[str, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    srt = ids[salted_hash_order(ids, salt)]
    out = {}
    for name, s in slices.items():
        if s["offset"] + s["n"] > srt.size:
            raise AcceptanceError(f"源池只有 {srt.size} 行，切片 {name} 越界")
        out[name] = np.sort(srt[s["offset"]:s["offset"] + s["n"]])
    return out


def load_pool(path: Path, columns: list[str], expected_rows: int) -> pd.DataFrame:
    """PyArrow 列白名单投影读取源池；只允许 row_id 与 f* 协变量列，并核对行数。"""
    bad = [c for c in columns if not _POOL_COL.match(c)]
    if bad:
        raise AcceptanceError(f"源池只允许读取 row_id 与协变量列，拒绝 {bad}")
    meta = pq.ParquetFile(path).metadata
    if meta.num_rows != expected_rows:
        raise AcceptanceError(f"源池行数 {meta.num_rows} ≠ 预期 {expected_rows}")
    names = pq.read_schema(path).names
    missing = [c for c in columns if c not in names]
    if missing:
        raise AcceptanceError(f"源池缺少列 {missing}")
    return pq.read_table(path, columns=list(columns)).to_pandas()
