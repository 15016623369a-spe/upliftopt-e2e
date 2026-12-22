"""M0 · 标签访问守卫：读标签前验权限，读取后验成员与顺序；未授权时底层读取次数为零。"""
from __future__ import annotations

import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.v3.access import FreezeCredential, LabelGate, align_by_id
from src.v3.errors import AccessDenied


def _labels(ids):
    return pd.DataFrame({"row_id": np.asarray(ids, dtype=np.int64), "y": np.arange(len(ids))})


def test_align_reorders_one_to_one():
    out = align_by_id(np.array([3, 1, 2], dtype=np.int64), _labels([1, 2, 3]))
    assert out["row_id"].tolist() == [3, 1, 2]
    assert out["y"].tolist() == [2, 0, 1]


@pytest.mark.parametrize("left,right", [([7, 7], [7, 7]), ([7, 8], [7, 7]), ([7, 7], [7, 8]), ([1, 2], [1, 3]),
                                        ([1, 2], [1, 2, 3]), ([1, 2, 3], [1, 2])])
def test_align_rejects_duplicates_and_set_mismatch(left, right):
    with pytest.raises(AccessDenied):
        align_by_id(np.array(left, dtype=np.int64), _labels(right))


def test_align_rejects_null_and_non_integer_ids():
    with pytest.raises(AccessDenied):
        align_by_id(np.array([1.0, 2.0]), _labels([1, 2]))
    bad = pd.DataFrame({"row_id": pd.array([1, None], dtype="Int64"), "y": [0, 1]})
    with pytest.raises(AccessDenied):
        align_by_id(np.array([1, 2], dtype=np.int64), bad)
    obj = pd.DataFrame({"row_id": ["1", "2"], "y": [0, 1]})
    with pytest.raises(AccessDenied):
        align_by_id(np.array([1, 2], dtype=np.int64), obj)


def _gate(mode, stage="M2", freeze=None, log=None, dataset="hillstrom"):
    return LabelGate(dataset=dataset, mode=mode, run_id="r1", stage=stage, freeze=freeze, log_path=log)


@pytest.mark.parametrize("mode,stage", [("dev", "M2"), ("dev", "M7"), ("full", "M2"), ("full", "M6"), ("full", "M7"),
                                        ("smoke", "M3")])
def test_test_labels_denied_without_freeze_and_reader_never_called(mode, stage):
    reader = mock.Mock(return_value=_labels([1, 2]))
    with pytest.raises(AccessDenied):
        _gate(mode, stage).read("test", reader, expected_ids=np.array([1, 2], dtype=np.int64))
    assert reader.call_count == 0


def test_dev_never_reads_test_even_with_credential():
    cred = FreezeCredential(run_id="r1", protocol_sha256="a" * 64, frozen_policy_sha256="b" * 64, signoff=True,
                            _verified=True)
    reader = mock.Mock(return_value=_labels([1]))
    with pytest.raises(AccessDenied):
        _gate("dev", "M7", freeze=cred).read("test", reader, expected_ids=np.array([1], dtype=np.int64))
    assert reader.call_count == 0


def test_unverified_credential_is_refused():
    cred = FreezeCredential(run_id="r1", protocol_sha256="a" * 64, frozen_policy_sha256="b" * 64, signoff=True)
    reader = mock.Mock(return_value=_labels([1]))
    with pytest.raises(AccessDenied):
        _gate("full", "M7", freeze=cred).read("test", reader, expected_ids=np.array([1], dtype=np.int64))
    assert reader.call_count == 0


def test_hillstrom_replay_needs_signoff():
    cred = FreezeCredential(run_id="r1", protocol_sha256="a" * 64, frozen_policy_sha256="b" * 64, signoff=False,
                            _verified=True)
    reader = mock.Mock(return_value=_labels([1]))
    with pytest.raises(AccessDenied, match="H3"):
        _gate("full", "M7", freeze=cred).read("test", reader, expected_ids=np.array([1], dtype=np.int64))
    assert reader.call_count == 0


def test_truth_matrix_denied_before_m7():
    reader = mock.Mock()
    for stage in ("M1", "M2", "M3", "M6"):
        with pytest.raises(AccessDenied):
            _gate("full", stage, dataset="semi_synthetic").read("train", reader, kind="truth",
                                                                expected_ids=np.array([1], dtype=np.int64))
    assert reader.call_count == 0


def test_credential_for_other_run_is_refused():
    cred = FreezeCredential(run_id="other", protocol_sha256="a" * 64, frozen_policy_sha256="b" * 64, signoff=True,
                            _verified=True)
    reader = mock.Mock(return_value=_labels([1]))
    with pytest.raises(AccessDenied):
        _gate("full", "M7", freeze=cred).read("test", reader, expected_ids=np.array([1], dtype=np.int64))
    assert reader.call_count == 0


def test_no_cache_bypass_after_authorised_read(tmp_path):
    """先合法读 Train，再请求 Test：守卫不缓存任何标签，Test 读取器仍被拦截。"""
    log = tmp_path / "access_log.jsonl"
    gate = _gate("full", "M2", log=log)
    ok = gate.read("train", lambda: _labels([5, 6]), expected_ids=np.array([6, 5], dtype=np.int64))
    assert ok["row_id"].tolist() == [6, 5]
    reader = mock.Mock(return_value=_labels([5, 6]))
    with pytest.raises(AccessDenied):
        gate.read("test", reader, expected_ids=np.array([5, 6], dtype=np.int64))
    assert reader.call_count == 0
    assert not hasattr(gate, "_cache")
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["partition"] for r in rows] == ["train", "test"]
    assert [r["granted"] for r in rows] == [True, False]


def test_unknown_partition_and_kind():
    with pytest.raises(AccessDenied):
        _gate("full").check("holdout")
    with pytest.raises(AccessDenied):
        _gate("full").check("train", kind="spend")


def test_smoke_has_no_data_root():
    with pytest.raises(AccessDenied):
        _gate("smoke").require_data_root()
