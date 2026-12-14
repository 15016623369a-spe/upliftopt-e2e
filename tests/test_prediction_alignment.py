"""行对齐：调换两位 T / visit / conversion 都相同的用户，只核对标签的旧检查发现不了，row_id 与特征指纹必须发现。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.policy.evaluation import attach_labels
from src.policy.registry import PolicyError
from tests.policy_fixture import load_script

m02 = load_script("02_baseline_vs_uplift")


def _split(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"row_id": np.arange(n, dtype=np.int64) * 3 + 11, "treatment": (rng.random(n) < 0.85).astype(int),
                       "visit": (rng.random(n) < 0.1).astype(int), "conversion": np.zeros(n, dtype=int)})
    for i in range(12):
        df[f"f{i}"] = rng.normal(size=n).astype(np.float32)
    return df


def _swap_same_labels(df):
    key = df[["treatment", "visit", "conversion"]].astype(str).agg("|".join, axis=1)
    i, j = np.flatnonzero(key == key.iloc[0])[:2]
    out = df.copy()
    out.iloc[[i, j]] = out.iloc[[j, i]].to_numpy()
    return out


def test_swapped_rows_detected_by_row_id_and_fingerprint():
    df = _split()
    F = [f"f{i}" for i in range(12)]
    X = df[F].to_numpy(np.float32)
    fp = m02.split_fingerprint(df, X)
    pred = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "x_learner": np.arange(len(df), dtype=float)})
    m02.check_aligned(pred, df, X, fp, "ok")                 # 原样通过
    sw = _swap_same_labels(df)
    for c in ("treatment", "visit", "conversion"):          # 旧检查（只比三列标签）会放行
        assert np.array_equal(sw[c].to_numpy(), df[c].to_numpy())
    with pytest.raises(RuntimeError, match="row_id"):
        m02.check_aligned(pred, sw, sw[F].to_numpy(np.float32), fp, "swapped")
    feat_changed = df.copy()
    feat_changed.loc[0, "f3"] += 1.0
    with pytest.raises(RuntimeError, match="特征指纹"):
        m02.check_aligned(pred, feat_changed, feat_changed[F].to_numpy(np.float32), fp, "features")


def test_attach_labels_follows_row_id():
    df = _split(50)
    labels = df[["row_id", "treatment", "visit", "conversion"]]
    pred = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "s": np.arange(50.0)}).sample(frac=1, random_state=1)
    out = attach_labels(pred, labels)
    back = out.set_index("row_id").loc[df["row_id"]]
    assert np.array_equal(back["visit"].to_numpy(), df["visit"].to_numpy())
    with pytest.raises(PolicyError):
        attach_labels(pred.iloc[:-1], labels)               # 缺行
    with pytest.raises(PolicyError):
        attach_labels(pd.concat([pred, pred.iloc[:1]]), labels)   # 重复行
    with pytest.raises(PolicyError, match="标签列"):
        attach_labels(pred.assign(visit=0), labels)         # 预测文件混入标签
