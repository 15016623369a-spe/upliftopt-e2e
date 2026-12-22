"""M7 / M8 的纯合成夹具（SYNTHETIC_DO_NOT_REPORT）：候选批、整数成本、资格与请求构造。不读任何用户分区。"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.v4.ledger import Model, make_model

D_FEATS = 12
ARM_COST = {3: [0, 2, 3], 5: [0, 1, 2, 4, 6]}


def batch(seed: int, n: int, k: int, *, id0: int = 0, price: list[int] | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D_FEATS)).round(6)
    base = np.asarray(price or ARM_COST[k], dtype=np.int64)
    mult = rng.integers(1, 4, size=(n, 1))
    C = base[None, :] * mult
    M = np.ones((n, k), dtype=bool)
    M[:, 1:] = rng.random((n, k - 1)) > 0.15
    return {"ids": np.arange(id0, id0 + n, dtype=np.int64), "X": X, "C": C, "M": M}


def bmax(C: np.ndarray, M: np.ndarray) -> int:
    return int(np.where(M, C, 0).max(1).sum())


def cap_for(C: np.ndarray, M: np.ndarray, q: int) -> int:
    return (bmax(C, M) * int(q)) // 100


def model(seed: int, k: int, **kw: Any) -> Model:
    return make_model(seed, D_FEATS, k, **kw)


def model_spec(m: Model, seed: int) -> dict[str, Any]:
    return {"version": m.version, "seed": seed, "d": D_FEATS, "k": m.k}


def request(op: str, rid: str, campaign: str, version: int, b: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    r: dict[str, Any] = {"op": op, "request_id": rid, "campaign": campaign, "version": int(version)}
    if b is not None:
        r |= {"ids": b["ids"].tolist(), "X": b["X"].tolist(), "costs": b["C"].tolist(), "eligibility": b["M"].tolist()}
    return r | kw
