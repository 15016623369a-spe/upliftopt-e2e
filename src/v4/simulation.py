"""V4 世界：复用 V3 `simulation.simulate_world`（G0、G1、G2、G3 与三臂合成），重复号取块号（严禁 replicate=0）；
G−（Gneg，编号 4）单独实现：均匀分臂，u = [0, −0.1, −0.2, −0.3, −0.4]，A0 最优。

种子：SeedSequence((410, 模式码, 世界号, 块号, 流号))；动作流与结果流分离；模型种子与世界独立。
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

from src.v3 import simulation as S3

NEG_OFFSETS = np.array([0.0, -0.1, -0.2, -0.3, -0.4])
# 纯合成三臂（smoke 的 Hillstrom 替身）：V3 三臂线性世界，均匀分臂
SYN3_WORLD = {"id": 9, "effects": "linear", "propensity": ["1/3", "1/3", "1/3"]}


def mu_star(z: np.ndarray, kind: str, k: int) -> np.ndarray:
    if kind == "negative":
        if k != NEG_OFFSETS.size:
            raise ValueError("G− 只定义了五臂")
        base = -2.0 + 0.4 * z[:, 0] + 0.3 * z[:, 1]
        return 1.0 / (1.0 + np.exp(-(base[:, None] + NEG_OFFSETS[None, :])))
    return S3.mu_star(z, kind, k)


def _v3sim(sim: dict[str, Any], block: int) -> dict[str, Any]:
    return {"seed_root": sim["seed_root"], "mode_codes": sim["mode_codes"], "streams": sim["streams"], "replicate": int(block)}


def world_spec(sim: dict[str, Any], name: str) -> dict[str, Any]:
    return SYN3_WORLD if name == "T3" else sim["worlds"][name]


def simulate(z: np.ndarray, world: str, sim: dict[str, Any], mode: str, *, block: int, k: int) -> dict[str, np.ndarray]:
    """z 的行须已按 row_id 升序。返回日志动作 a、已知概率 e、事实结果 y、真值 μ*。"""
    spec = world_spec(sim, world)
    v3 = _v3sim(sim, block)
    if spec["effects"] != "negative":
        return S3.simulate_world(z, {"id": spec["id"], "effects": spec["effects"], "propensity": spec["propensity"]}, v3, mode, k)
    n = z.shape[0]
    e_vec = np.array([float(Fraction(p)) for p in spec["propensity"]])
    mu = mu_star(z, "negative", k)
    ua = S3.world_rng(v3, mode, spec["id"], "action").random(n)
    a = np.minimum(np.searchsorted(np.cumsum(e_vec), ua, side="right"), k - 1).astype(np.int64)
    uy = S3.world_rng(v3, mode, spec["id"], "outcome").random(n)
    y = (uy < mu[np.arange(n), a]).astype(np.int8)
    return {"a": a, "e": e_vec[a], "y": y, "mu": mu, "e_vec": e_vec}
