"""M1 · 五臂半合成：种子派生、潜在均值公式、日志生成、标准化、抽样与切分、列投影。"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.v3 import simulation as S
from src.v3.config import load_config
from src.v3.errors import AcceptanceError

SIM = load_config("semi_synthetic").raw["simulation"]


def _sig(x):
    return 1 / (1 + np.exp(-x))


def test_seed_streams_are_reproducible_and_independent():
    a = S.world_rng(SIM, "dev", 1, "action").random(5)
    assert np.array_equal(a, S.world_rng(SIM, "dev", 1, "action").random(5))
    assert not np.array_equal(a, S.world_rng(SIM, "dev", 1, "outcome").random(5))
    assert not np.array_equal(a, S.world_rng(SIM, "full", 1, "action").random(5))
    assert not np.array_equal(a, S.world_rng(SIM, "dev", 2, "action").random(5))
    expected = np.random.default_rng(np.random.SeedSequence((310, 1, 1, 0, 1))).random(5)
    assert np.array_equal(a, expected)


def test_mu_star_formulas():
    z = np.array([[0.5, -1.0, 1.2, -0.3, 2.0, 0.7] + [0.0] * 6,
                  [-2.0, 0.3, -0.4, 1.1, -0.5, -0.2] + [0.0] * 6])
    base = -2 + 0.4 * z[:, 0] + 0.3 * z[:, 1]
    g0 = S.mu_star(z, "zero", 5)
    assert np.allclose(g0, _sig(base)[:, None].repeat(5, 1), atol=1e-12)
    g1 = S.mu_star(z, "linear", 5)
    u1 = np.stack([0 * z[:, 0], 0.4 * z[:, 2], -0.4 * z[:, 2], 0.5 * z[:, 3], 0.6 * z[:, 4]], 1)
    assert np.allclose(g1, _sig(base[:, None] + u1), atol=1e-12)
    g2 = S.mu_star(z, "nonlinear", 5)
    t = np.tanh(z[:, 2] * z[:, 3])
    u2 = np.stack([0 * t, 0.6 * t, -0.5 * t, 0.5 * np.sin(z[:, 4]), 0.8 * (z[:, 5] > 0) - 0.3], 1)
    assert np.allclose(g2, _sig(base[:, None] + u2), atol=1e-12)


def test_simulate_world_logs_and_truth():
    rng = np.random.default_rng(0)
    z = np.clip(rng.normal(size=(40000, 12)), -3, 3)
    world = SIM["worlds"]["G3"]
    out = S.simulate_world(z, world, SIM, "dev", 5)
    e = np.array([0.6, 0.2, 0.12, 0.06, 0.02])
    freq = np.bincount(out["a"], minlength=5) / z.shape[0]
    assert np.allclose(freq, e, atol=0.01)
    assert np.allclose(out["e"], e[out["a"]])
    assert set(np.unique(out["y"])) <= {0, 1}
    assert out["mu"].shape == (40000, 5)
    again = S.simulate_world(z, world, SIM, "dev", 5)
    assert np.array_equal(out["a"], again["a"]) and np.array_equal(out["y"], again["y"])
    # 先抽 A，再按 μ*[i, A] 抽 Y：用同一结果流复算
    u = S.world_rng(SIM, "dev", world["id"], "outcome").random(z.shape[0])
    assert np.array_equal(out["y"], (u < out["mu"][np.arange(z.shape[0]), out["a"]]).astype(np.int8))


def test_standardize_zero_variance_and_clip():
    tr = np.array([[1.0, 5.0], [3.0, 5.0], [2.0, 5.0]])
    x = np.array([[100.0, 7.0], [-100.0, 5.0]])
    z, info = S.standardize(tr, x, clip=3.0)
    assert info["zero_variance"] == [1]
    assert info["scale"][1] == 1.0
    assert z.max() <= 3 and z.min() >= -3
    assert z[1, 1] == 0.0 and z[0, 1] == 2.0


def test_split_by_hash_exact_counts():
    ids = np.arange(100_000, dtype=np.int64)
    parts = S.split_by_hash(ids, "v31|split|dev|", {"train": 60, "model_valid": 10, "policy_valid": 10, "test": 20})
    assert {k: v.size for k, v in parts.items()} == {"train": 60000, "model_valid": 10000, "policy_valid": 10000,
                                                    "test": 20000}
    allid = np.concatenate(list(parts.values()))
    assert np.unique(allid).size == ids.size


def test_pick_slices_disjoint():
    ids = np.arange(5000, dtype=np.int64)
    sl = S.pick_slices(ids, "v31|pool|", {"dev": {"offset": 0, "n": 1000}, "full": {"offset": 1000, "n": 3000}})
    assert sl["dev"].size == 1000 and sl["full"].size == 3000
    assert np.intersect1d(sl["dev"], sl["full"]).size == 0


def test_load_pool_projects_columns_only(tmp_path, monkeypatch):
    p = tmp_path / "pool.parquet"
    cols = ["row_id"] + [f"f{i}" for i in range(12)]
    t = {c: np.arange(4, dtype=np.float32) for c in cols[1:]}
    pq.write_table(pa.table({"row_id": np.arange(4, dtype=np.int64), **t, "treatment": np.ones(4, np.int8),
                             "visit": np.zeros(4, np.int8)}), p)
    seen = []
    real = pq.read_table
    monkeypatch.setattr(S.pq, "read_table", lambda *a, **k: (seen.append(k.get("columns")), real(*a, **k))[1])
    df = S.load_pool(p, cols, expected_rows=4)
    assert list(df.columns) == cols and seen == [cols]
    with pytest.raises(AcceptanceError):
        S.load_pool(p, cols, expected_rows=5)
    with pytest.raises(AcceptanceError):
        S.load_pool(p, cols + ["visit"], expected_rows=4)
