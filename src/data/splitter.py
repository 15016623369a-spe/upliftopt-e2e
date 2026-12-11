"""按 (treatment, outcome) 联合分层键切分 Train / Valid / Test。"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "valid", "test")


def joint_strata_key(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """联合分层键 = treatment * 2 + outcome（多臂时 arm * 2 + outcome）。"""
    return np.asarray(t, dtype=np.int64) * 2 + np.asarray(y, dtype=np.int64)


def stratified_split(key: np.ndarray, ratios: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """每个分层内随机打乱后按比例切段，返回各段的行号（升序）。"""
    if abs(sum(ratios[s] for s in SPLITS) - 1.0) > 1e-9:
        raise ValueError("切分比例之和必须为 1")
    rng = np.random.default_rng(seed)
    out: dict[str, list[np.ndarray]] = {s: [] for s in SPLITS}
    key = np.asarray(key)
    for k in np.unique(key):
        idx = rng.permutation(np.flatnonzero(key == k))
        n = len(idx)
        n_tr = int(round(n * ratios["train"]))
        n_va = int(round(n * ratios["valid"]))
        out["train"].append(idx[:n_tr])
        out["valid"].append(idx[n_tr:n_tr + n_va])
        out["test"].append(idx[n_tr + n_va:])
    return {s: np.sort(np.concatenate(v)) for s, v in out.items()}


def split_summary(df: pd.DataFrame, parts: dict[str, np.ndarray], t_col: str, outcomes: list[str]) -> dict:
    """各切分段的样本量、处理组占比与结果率（用于核对联合分层效果）。"""
    rows = {}
    for s, idx in parts.items():
        sub = df.iloc[idx]
        rows[s] = {"n": len(sub), "share": len(sub) / len(df), "p_treat": float(sub[t_col].mean())}
        for y in outcomes:
            rows[s][f"{y}_rate"] = float(sub[y].mean())
    return rows
