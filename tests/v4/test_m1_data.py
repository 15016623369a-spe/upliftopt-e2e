"""V4 M1 · 数据合同：数据块（排除 V3 已用、互斥、重排复算、容量）、块内切分、世界（含 G−）、种子流、列白名单、
Hillstrom 只读开发分区、纯合成 smoke。"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.v3 import simulation as S3
from src.v3.config import load_config as load_v3
from src.v3.data import salted_hash_order
from src.v3.errors import AccessDenied, AcceptanceError
from src.v4 import data as D
from src.v4 import simulation as S
from src.v4.config import load_config

CFG = load_config("dev")
SEMI = dict(CFG.raw["data"]["semi"], block_size=1000, v3_used_head=3000)


def test_blocks_exclude_v3_head_disjoint_and_order_free():
    ids = np.arange(20_000, dtype=np.int64) * 7 + 3
    b = D.pool_blocks(ids, SEMI, [0, 1, 6, 7])
    v3_head = ids[salted_hash_order(ids, "v31|pool|")][:3000]
    allb = np.concatenate(list(b.values()))
    assert np.unique(allb).size == allb.size == 4000
    assert np.intersect1d(allb, v3_head).size == 0
    perm = np.random.default_rng(0).permutation(ids)
    b2 = D.pool_blocks(perm, SEMI, [0, 1, 6, 7])
    assert all(np.array_equal(b[k], b2[k]) for k in b)


def test_block_capacity_enforced():
    ids = np.arange(5000, dtype=np.int64)
    with pytest.raises(AcceptanceError, match="容量"):
        D.pool_blocks(ids, SEMI, [2])


def test_block_split_exact():
    ids = np.arange(100_000, dtype=np.int64)
    parts = D.split_block(ids, SEMI, 3)
    assert {k: v.size for k, v in parts.items()} == {"train": 60000, "model_valid": 10000, "cal": 5000, "select": 5000,
                                                    "eval": 20000}
    assert np.unique(np.concatenate(list(parts.values()))).size == 100_000
    assert not np.array_equal(parts["eval"], D.split_block(ids, SEMI, 4)["eval"])


def test_g1_wrapper_matches_v3_and_streams_differ():
    rng = np.random.default_rng(1)
    z = np.clip(rng.normal(size=(5000, 12)), -3, 3)
    sim = CFG.raw["simulation"]
    w = sim["worlds"]["G1"]
    a = S.simulate(z, "G1", sim, "dev", block=5, k=5)
    v3sim = {"seed_root": 410, "mode_codes": sim["mode_codes"], "streams": sim["streams"], "replicate": 5}
    ref = S3.simulate_world(z, {"id": w["id"], "effects": "linear", "propensity": w["propensity"]}, v3sim, "dev", 5)
    assert np.array_equal(a["a"], ref["a"]) and np.array_equal(a["y"], ref["y"])
    b = S.simulate(z, "G1", sim, "dev", block=6, k=5)
    assert not np.array_equal(a["a"], b["a"])                          # 换块 = 换重复号
    c = S.simulate(z, "G1", sim, "pilot", block=5, k=5)
    assert not np.array_equal(a["a"], c["a"])                          # 换模式码
    assert np.array_equal(a["a"], S.simulate(z, "G1", sim, "dev", block=5, k=5)["a"])


def test_gneg_reference_optimal():
    z = np.random.default_rng(2).normal(size=(2000, 12))
    mu = S.mu_star(z, "negative", 5)
    assert (mu[:, 0][:, None] > mu[:, 1:]).all()
    assert np.allclose(np.diff(mu, axis=1) < 0, True)


def test_pool_projection_whitelist(tmp_path, monkeypatch):
    p = tmp_path / "pool.parquet"
    cols = {f"f{i}": np.zeros(4, np.float32) for i in range(12)}
    pq.write_table(pa.table({"row_id": np.arange(4, dtype=np.int64), **cols, "visit": np.zeros(4, np.int8)}), p)
    seen = []
    real = pq.read_table
    monkeypatch.setattr(D.pq, "read_table", lambda *a, **k: (seen.append(k.get("columns")), real(*a, **k))[1])
    df = D.read_pool(p, dict(SEMI, pool_rows=4))
    assert list(df.columns) == SEMI["columns"] and seen == [SEMI["columns"]]
    with pytest.raises(AcceptanceError):
        D.read_pool(p, dict(SEMI, pool_rows=5))


def test_hillstrom_never_opens_test(tmp_path):
    with pytest.raises(AccessDenied, match="Test"):
        D.hillstrom_partition_path(tmp_path, load_v3("hillstrom"), "test")
    with pytest.raises(AccessDenied):
        D.hillstrom_partition_path(tmp_path, load_v3("hillstrom"), "*")
    p = D.hillstrom_partition_path(tmp_path, load_v3("hillstrom"), "train")
    assert p.name == "hillstrom_train.parquet"


def test_synthetic_smoke_three_and_five_arm():
    sm = load_config("smoke")
    d3 = D.synthetic_frame(sm, arms=3, block=0)
    d5 = D.synthetic_frame(sm, arms=5, block=0)
    assert len(d3["ids"]) == len(d5["ids"]) == 6000
    assert d3["X"].shape[1] == 12 and d5["X"].shape[1] == 12
    again = D.synthetic_frame(sm, arms=5, block=0)
    assert np.array_equal(d5["X"], again["X"])
    assert not np.array_equal(d5["X"], D.synthetic_frame(sm, arms=5, block=1)["X"])
