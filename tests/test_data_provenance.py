"""缓存来源校验：首次读取原始文件时计算 SHA256 并写清单；清单缺失、原始文件变化、预处理版本变化或缓存被改动时停止复用。"""
from __future__ import annotations

import gzip
import os

import pandas as pd
import pytest

from src.data import loader
from src.data.loader import build_cache, cache_is_valid, manifest_path, sha256_of

FEATS = ["f0", "f1"]


def _raw(path, n=50, shift=0.0):
    df = pd.DataFrame({"f0": [i / 10 + shift for i in range(n)], "f1": [1.0] * n, "treatment": [i % 2 for i in range(n)],
                       "conversion": [0] * n, "visit": [i % 3 == 0 for i in range(n)], "exposure": [0] * n}).astype(
        {"visit": int})
    with gzip.open(path, "wt") as f:
        df.to_csv(f, index=False)
    return path


def test_manifest_written_and_reused(tmp_path):
    raw, cache = _raw(tmp_path / "r.csv.gz"), tmp_path / "c.parquet"
    build_cache(raw, cache, FEATS, sha256_of(raw))
    m = pd.read_json(manifest_path(cache), typ="series")
    assert m["raw_sha256"] == sha256_of(raw) and m["n_rows"] == 50 and list(m["columns"])[:2] == FEATS
    assert cache_is_valid(raw, cache, FEATS) == (True, "ok")


def test_reuse_stops_when_provenance_breaks(tmp_path, monkeypatch):
    raw, cache = _raw(tmp_path / "r.csv.gz"), tmp_path / "c.parquet"
    build_cache(raw, cache, FEATS, None)
    manifest_path(cache).unlink()
    assert cache_is_valid(raw, cache, FEATS) == (False, "缓存缺少来源清单")
    build_cache(raw, cache, FEATS, None)
    _raw(raw, shift=1.0)                                     # 原始文件内容变化
    os.utime(raw, ns=(1, 1))
    assert cache_is_valid(raw, cache, FEATS)[1] == "原始文件已变化"
    build_cache(raw, cache, FEATS, None)
    monkeypatch.setattr(loader, "CACHE_FORMAT_VERSION", 999)  # 预处理逻辑升级
    assert cache_is_valid(raw, cache, FEATS)[1] == "预处理版本或列定义已变化"
    monkeypatch.undo()
    cache.write_bytes(cache.read_bytes() + b"x")             # 缓存被改动
    assert cache_is_valid(raw, cache, FEATS)[1] == "缓存文件与清单记录的哈希不一致"
    assert cache_is_valid(raw, tmp_path / "none.parquet", FEATS) == (False, "缓存不存在")


def test_raw_hash_mismatch_rejected(tmp_path):
    raw = _raw(tmp_path / "r.csv.gz")
    with pytest.raises(ValueError, match="SHA256"):
        build_cache(raw, tmp_path / "c.parquet", FEATS, "0" * 64)
