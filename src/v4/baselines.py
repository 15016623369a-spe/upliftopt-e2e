"""V4 简单对照：A0 全不发、uniform（训练臂均值）、segment（训练分群均值；三臂按 mens / womens，五臂按标准化 f2、f3
正负四组；缺组臂回退全局均值），以及单付费臂限制（A0 + 一个臂，限臂前算 B，评价时不重选）。"""
from __future__ import annotations

import numpy as np

from src.v3 import baselines as BL3


def uniform_scores(a: np.ndarray, y: np.ndarray, *, k: int, n: int) -> np.ndarray:
    return BL3.uniform_scores(np.asarray(a), np.asarray(y, float), k=k, n=n)


def segment_groups(X: np.ndarray, feats: list[str], *, k: int) -> np.ndarray:
    fi = {f: i for i, f in enumerate(feats)}
    if k == 3 and "mens" in fi:
        return BL3.segment_groups(X[:, fi["mens"]], X[:, fi["womens"]])
    return ((X[:, fi["f2"]] > 0).astype(np.int64) * 2 + (X[:, fi["f3"]] > 0).astype(np.int64))


def segment_scores(grp_train: np.ndarray, a: np.ndarray, y: np.ndarray, grp_target: np.ndarray, *, k: int) -> np.ndarray:
    return BL3.segment_scores(grp_train, np.asarray(a), np.asarray(y, float), grp_target, k=k)


def restrict(mask: np.ndarray, arm: int) -> np.ndarray:
    return BL3.restrict(mask, [0, int(arm)])
