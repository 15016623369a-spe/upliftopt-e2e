"""V4 M2 · 公共评价与成本：手算 Γ、完整设计概率矩阵、ESS 与零命中、按 ID 对齐不受行序影响、成本与预算、smoke 贯通。"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.v3.errors import AcceptanceError
from src.v4 import costs as K4
from src.v4 import nuisance as NU
from src.v4.config import load_config
from src.v4.run import main
from tests.v4.conftest import run_dir

CFG = load_config("dev")


def test_hand_gamma_and_g():
    G, g = NU.gamma_g(np.array([[0.2, 0.3]]), np.array([1]), np.array([1.0]), np.array([[0.5, 0.5]]))
    assert np.allclose(G, [[0.2, 1.7]]) and np.allclose(g, [[0.0, 1.5]])


def test_full_design_matrix_per_row():
    m = np.full((2, 3), 0.1)
    E = np.array([[0.6, 0.2, 0.2], [0.2, 0.2, 0.6]])
    G, _ = NU.gamma_g(m, np.array([0, 2]), np.array([1.0, 1.0]), E)
    assert G[0, 0] == pytest.approx(0.1 + 0.9 / 0.6) and G[1, 2] == pytest.approx(0.1 + 0.9 / 0.6)
    with pytest.raises(AcceptanceError):
        NU.gamma_g(m, np.array([0, 2]), np.array([1.0, 1.0]), E[:, :2])           # 必须是完整 N×K


def test_hard_list_value_ess_and_zero_hits():
    rng = np.random.default_rng(0)
    n, k = 400, 3
    m = rng.uniform(0.05, 0.3, (n, k))
    A = rng.integers(0, k, n)
    Y = (rng.random(n) < 0.2).astype(float)
    E = np.full((n, k), 1 / 3)
    h = rng.integers(0, k, n)
    ev = NU.evaluate_list(h, m, A, Y, E)
    G, _ = NU.gamma_g(m, A, Y, E)
    assert ev["dr"] == pytest.approx(G[np.arange(n), h].mean())
    w = (A == h) / E[np.arange(n), A]
    assert ev["ess"] == pytest.approx(w.sum() ** 2 / (w ** 2).sum()) and ev["hits"] == int((A == h).sum())
    none = NU.evaluate_list(np.where(A == 0, 1, 0), m, A, Y, E)
    assert none["hits"] == 0 and not none["estimable"] and none["ess"] is None
    assert G.max() > 1                                                          # 不裁剪伪结果


def test_row_order_does_not_change_id_alignment():
    rng = np.random.default_rng(1)
    ids = np.arange(100, 400, dtype=np.int64)
    m = rng.uniform(0.05, 0.3, (300, 3))
    A, Y = rng.integers(0, 3, 300), (rng.random(300) < 0.3).astype(float)
    E = np.full((300, 3), 1 / 3)
    G1 = NU.gamma_by_id(ids, m, A, Y, E)
    perm = rng.permutation(300)
    G2 = NU.gamma_by_id(ids[perm], m[perm], A[perm], Y[perm], E[perm])
    assert all(np.allclose(G1[i], G2[i]) for i in ids[:20])


def test_costs_budget_3200_three_arm_s0_q10():
    C, M = K4.cost_matrix(CFG, "S0", np.arange(3200, dtype=np.int64), arms=3)
    assert K4.budget(C, M, 10) == 3840
    C5, M5 = K4.cost_matrix(CFG, "S0", np.arange(10, dtype=np.int64), arms=5)
    assert C5[0].tolist() == [0, 10, 20, 30, 40]


def test_tiered_costs_integer_frozen_and_order_free():
    ids = np.arange(3000, dtype=np.int64)
    proxy = np.linspace(-1, 1, 3000)
    up, _ = K4.cost_matrix(CFG, "S2", ids, arms=5, proxy=proxy)
    dn, _ = K4.cost_matrix(CFG, "S3", ids, arms=5, proxy=proxy)
    assert up.dtype == np.int64 and up[-1, 4] == 60 and up[0, 4] == 20 and dn[-1, 4] == 20
    perm = np.random.default_rng(0).permutation(3000)
    up2, _ = K4.cost_matrix(CFG, "S2", ids[perm], arms=5, proxy=proxy[perm])
    assert np.array_equal(up[perm], up2)
    with pytest.raises(AcceptanceError):
        K4.cost_matrix(CFG, "S2", ids, arms=5)


def test_budget_computed_before_arm_restriction():
    C, M = K4.cost_matrix(CFG, "S0", np.arange(100, dtype=np.int64), arms=3)
    B = K4.budget(C, M, 30)
    restricted = M.copy()
    restricted[:, 1] = False
    assert K4.budget(C, M, 30, restrict_to=restricted) == B == 100 * 12 * 30 // 100


def test_single_class_and_empty_arm():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(900, 4))
    a = rng.integers(0, 3, 900)
    y = (rng.random(900) < 0.2).astype(int)
    y[a == 2] = 0
    Xv, av, yv = X[:300], a[:300], y[:300]
    out = NU.fit_common(np.arange(900, dtype=np.int64), X, a, y, Xv, av, yv, {"x": Xv}, k=3,
                        params={"num_leaves": 7, "learning_rate": 0.1, "max_rounds": 20, "early_stopping": 5,
                                "min_child_samples": 20}, seed=3102, folds=5, smoothing=0.5)
    assert (out["oof_count"] == 1).all() and out["warnings"]
    a2 = a.copy()
    a2[a2 == 2] = 1
    with pytest.raises(AcceptanceError, match="缺臂"):
        NU.fit_common(np.arange(900, dtype=np.int64), X, a2, y, Xv, av, yv, {}, k=3,
                      params={"num_leaves": 7, "learning_rate": 0.1, "max_rounds": 20, "early_stopping": 5,
                              "min_child_samples": 20}, seed=3102, folds=5, smoothing=0.5)


def test_smoke_through_m2(v4home):
    assert main(["--mode", "smoke", "--run-id", "m2", "--through", "M2"]) == 0
    d = run_dir(v4home, "smoke", "m2")
    acc = json.loads((d / "acceptance" / "M2.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    for n in ("folds.parquet", "oof.parquet", "evaluator.json", "dr_checks.json", "costs_manifest.json"):
        assert (d / n).is_file(), n
    assert list(d.glob("nuisance/syn5/b0/G1/y/eval.parquet")) and list(d.glob("costs/syn5/b0/S2/G1/select.parquet"))
    for line in (d / "access.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert not (r.get("event") == "read_ok" and (r["partition"] == "eval" or r["kind"] == "truth"))
    assert main(["--mode", "smoke", "--run-id", "m2", "--check", "M2"]) == 0


def test_access_journal_chain_tamper_detected(v4home):
    assert main(["--mode", "smoke", "--run-id", "jc", "--through", "M2"]) == 0
    d = run_dir(v4home, "smoke", "jc")
    j = d / "access.jsonl"
    lines = j.read_text().splitlines()
    assert main(["--mode", "smoke", "--run-id", "jc", "--check", "M2"]) == 0      # 后续追加不破坏早先阶段
    row = json.loads(lines[2])
    row["time"] = "2000-01-01T00:00:00+00:00"                                       # 改动早先一行（每行都有 time）
    tampered = json.dumps(row, ensure_ascii=False)
    assert tampered != lines[2]
    lines[2] = tampered
    j.write_text("\n".join(lines) + "\n")
    assert main(["--mode", "smoke", "--run-id", "jc", "--check", "M2"]) == 4
