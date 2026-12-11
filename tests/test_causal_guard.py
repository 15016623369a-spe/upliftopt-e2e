"""防穿越守卫：exposure / 非目标结果列 / 处理变量 / ID 列被硬拦截；Train/Valid/Test 零重叠。"""
from __future__ import annotations

import numpy as np
import pytest

from src.data.causal_guard import LeakageError, assert_disjoint_splits, assert_feature_safe, guard_matrix
from src.data.splitter import joint_strata_key, stratified_split
from src.data.synthetic import make_synthetic_criteo
from src.utils.config import load_config

CFG = load_config()
COLS = CFG["columns"]
FEATS = COLS["features"]


def test_clean_features_pass():
    assert assert_feature_safe(FEATS, "visit", COLS, allowed=FEATS) == FEATS


@pytest.mark.parametrize("bad", ["exposure", "treatment", "visit", "user_id", "Exposure"])
def test_blacklisted_columns_blocked_for_visit(bad):
    with pytest.raises(LeakageError):
        assert_feature_safe(FEATS + [bad], "visit", COLS)


def test_cross_outcome_blocked():
    with pytest.raises(LeakageError, match="conversion"):
        assert_feature_safe(FEATS + ["conversion"], "visit", COLS)
    with pytest.raises(LeakageError, match="visit"):
        assert_feature_safe(FEATS + ["visit"], "conversion", COLS)


def test_treatment_only_allowed_when_explicit():
    assert_feature_safe(FEATS + ["treatment"], "visit", COLS, allowed=FEATS, allow_treatment=True)
    with pytest.raises(LeakageError):
        assert_feature_safe(FEATS + ["exposure"], "visit", COLS, allow_treatment=True)


def test_whitelist_rejects_unknown_columns():
    with pytest.raises(LeakageError, match="白名单"):
        assert_feature_safe(FEATS + ["f_new"], "visit", COLS, allowed=FEATS)


def test_renamed_leak_detected():
    df = make_synthetic_criteo(2000, seed=1)
    df["f_shadow"] = df["exposure"].astype(np.float32)
    with pytest.raises(LeakageError, match="改名"):
        guard_matrix(df, FEATS + ["f_shadow"], "visit", COLS)
    X = guard_matrix(df, FEATS, "visit", COLS, allowed=FEATS)
    assert X.shape == (2000, 12) and X.dtype == np.float32


def test_unknown_target_rejected():
    with pytest.raises(LeakageError):
        assert_feature_safe(FEATS, "revenue", COLS)


def test_joint_stratified_split_disjoint_and_balanced():
    df = make_synthetic_criteo(60000, seed=2)
    key = joint_strata_key(df["treatment"], df["visit"])
    parts = stratified_split(key, CFG["split"], seed=42)
    assert_disjoint_splits(parts, n_total=len(df))
    for s, idx in parts.items():
        assert len(idx) / len(df) == pytest.approx(CFG["split"][s], abs=0.002)
        sub = df.iloc[idx]
        assert sub["treatment"].mean() == pytest.approx(df["treatment"].mean(), abs=0.002)
        assert sub["visit"].mean() == pytest.approx(df["visit"].mean(), abs=0.002)
    again = stratified_split(key, CFG["split"], seed=42)
    assert all(np.array_equal(parts[s], again[s]) for s in parts)


def test_overlap_detected():
    with pytest.raises(LeakageError, match="重叠"):
        assert_disjoint_splits({"train": np.arange(10), "valid": np.arange(9, 15), "test": np.arange(15, 20)})
    with pytest.raises(LeakageError, match="覆盖"):
        assert_disjoint_splits({"train": np.arange(10), "valid": np.arange(10, 15)}, n_total=20)
