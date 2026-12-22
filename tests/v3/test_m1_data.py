"""M1 · 数据工具：V2 指纹兼容、加盐哈希排序、最大余数配额、Cal/Select、列投影、SMD/SRM。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.utils.fingerprint import array_sha256, set_sha256
from src.v3 import data as D
from src.v3.errors import AcceptanceError


def test_v2_hash_compatibility():
    ids = np.array([5, 3, 9, 1], dtype=np.int64)
    assert D.v2_array_sha256(ids) == array_sha256(ids)
    assert D.v2_set_sha256(ids) == set_sha256(ids)


def test_salted_hash_order_is_stable_and_permutation_invariant():
    ids = np.arange(1000, dtype=np.int64)
    o1 = ids[D.salted_hash_order(ids, "s|")]
    perm = np.random.default_rng(0).permutation(ids)
    o2 = perm[D.salted_hash_order(perm, "s|")]
    assert np.array_equal(o1, o2)
    assert not np.array_equal(o1, ids[D.salted_hash_order(ids, "t|")])
    assert sorted(o1.tolist()) == ids.tolist()


@pytest.mark.parametrize("counts,total,expected", [
    ([2131, 2130, 2139], 3200, [1066, 1065, 1069]),     # 0.5 并列 → 低序号动作优先
    ([10, 10, 10], 10, [4, 3, 3]),
    ([5, 0, 5], 4, [2, 0, 2]),
    ([7], 3, [3]),
])
def test_largest_remainder(counts, total, expected):
    q = D.largest_remainder(counts, total)
    assert q.tolist() == expected and q.sum() == total


def test_split_cal_select_is_stratified_and_deterministic():
    rng = np.random.default_rng(1)
    ids = rng.permutation(np.arange(100, 6500, dtype=np.int64))
    act = rng.integers(0, 3, ids.size)
    cal, sel = D.split_cal_select(ids, act, n_cal=ids.size // 2, seed=3101, k=3)
    assert cal.size == ids.size // 2 and np.intersect1d(cal, sel).size == 0
    assert np.array_equal(np.sort(np.concatenate([cal, sel])), np.sort(ids))
    q = D.largest_remainder(np.bincount(act, minlength=3), ids.size // 2)
    amap = dict(zip(ids.tolist(), act.tolist()))
    assert np.bincount([amap[i] for i in cal.tolist()], minlength=3).tolist() == q.tolist()
    order = rng.permutation(ids.size)                     # 输入行序不影响结果
    cal2, sel2 = D.split_cal_select(ids[order], act[order], n_cal=ids.size // 2, seed=3101, k=3)
    assert np.array_equal(cal, cal2) and np.array_equal(sel, sel2)


def test_read_columns_projects_and_rejects_missing(tmp_path, monkeypatch):
    p = tmp_path / "x.parquet"
    pq.write_table(pa.table({"row_id": [1, 2], "f0": [0.1, 0.2], "visit": [0, 1]}), p)
    calls = []
    real = pq.read_table

    def spy(*a, **k):
        calls.append(k.get("columns"))
        return real(*a, **k)

    monkeypatch.setattr(D.pq, "read_table", spy)
    df = D.read_columns(p, ["row_id", "f0"])
    assert list(df.columns) == ["row_id", "f0"]
    assert calls == [["row_id", "f0"]], "必须带列白名单读取，禁止全表读取"
    with pytest.raises(AcceptanceError):
        D.read_columns(p, ["row_id", "nope"])
    with pytest.raises(ValueError):
        D.read_columns(p, None)


def test_smd_and_srm():
    rng = np.random.default_rng(2)
    n = 30000
    a = rng.integers(0, 3, n)
    X = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    assert D.max_abs_smd(X, a, 3)["max_abs_smd"] < 0.05
    X.loc[a == 2, "x"] += 0.5
    assert D.max_abs_smd(X, a, 3)["max_abs_smd"] > 0.4
    assert D.srm_test(np.bincount(a, minlength=3), [1 / 3] * 3)["p_value"] > 0.001
    assert D.srm_test(np.array([11000, 10000, 9000]), [1 / 3] * 3)["p_value"] < 0.001


def test_synthetic_hillstrom_schema():
    from src.v3.config import load_config
    df = D.make_synthetic_hillstrom(3000, seed=7)
    feats = load_config("hillstrom").raw["features"]
    assert list(df.columns) == ["row_id", *feats, "arm", "visit", "conversion"]
    assert set(df["arm"].unique()) == {0, 1, 2}
    assert df["row_id"].is_unique
    assert df.equals(D.make_synthetic_hillstrom(3000, seed=7))


def test_feature_guard_rejects_forbidden_columns():
    with pytest.raises(AcceptanceError):
        D.check_feature_columns(["row_id", "recency"], ["recency"], ["row_id", "visit"])
    with pytest.raises(AcceptanceError):
        D.check_feature_columns(["recency", "visit"], ["recency"], ["row_id", "visit"])
    D.check_feature_columns(["recency"], ["recency"], ["row_id", "visit"])
