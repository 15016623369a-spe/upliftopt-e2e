"""决策分歧分解（T01–T03、T10、T13）：四组权重和为 1、总差与 dr_pair 对账、自比为零、交换变号、并列与换序、
Bootstrap 与展开副本一致、缺少逐行预测时列出清单而不是产出结果。"""
from __future__ import annotations

import numpy as np
import pytest

from src.causal.policy_gap import GROUPS, aipw_psi, bootstrap_gap, decompose, group_weights
from src.causal.policy_value import dr_pair
from src.experiment.ab_design import topk_policy
from src.policy.analysis import AnalysisError, missing_inputs, require_inputs
from tests.policy_fixture import load_script, make_run


def _data(n=4000, seed=0, decimals=2):
    rng = np.random.default_rng(seed)
    e = np.clip(0.85 + 0.03 * rng.normal(size=n), 0.6, 0.95)
    t = (rng.random(n) < e).astype(float)
    m0 = np.clip(0.05 + 0.02 * rng.normal(size=n), 0.001, 0.5)
    m1 = m0 + 0.01 * rng.random(n)
    y = (rng.random(n) < np.where(t == 1, m1, m0)).astype(float)
    r = np.round(m1 + 0.01 * rng.normal(size=n), decimals)                   # 大面积并列
    tau = np.round(m1 - m0 + 0.004 * rng.normal(size=n), decimals + 1)
    return y, t, e, m0, m1, r, tau


@pytest.mark.parametrize("b", [0.1, 0.2, 0.3, 0.5])
def test_decomposition_reconciles_with_dr_pair(b):
    y, t, e, m0, m1, r, tau = _data()
    psi, pa, pb = aipw_psi(y, t, e, m0, m1), topk_policy(r, b), topk_policy(tau, b)
    rows, s = decompose(psi, pa, pb, t, e, {"r": r})
    assert [x["group"] for x in rows] == list(GROUPS)
    assert sum(x["mass_share"] for x in rows) == pytest.approx(1.0)
    assert s["swap_mass_in"] == pytest.approx(s["swap_mass_out"])            # 同人数：换入质量 = 换出质量
    d = dr_pair(y, t, e, m0, m1, pa, pb)["delta"]
    assert s["total_dr_diff"] == pytest.approx(d, abs=1e-14)
    assert sum(x["contribution"] for x in rows) == pytest.approx(d, abs=1e-14)
    assert s["gap_mean_in_minus_out"] * s["swap_mass_in"] / len(y) == pytest.approx(d, abs=1e-14)
    assert decompose(psi, pa, pa, t, e, {})[1]["total_dr_diff"] == 0         # 自比为零
    assert decompose(psi, pb, pa, t, e, {})[1]["total_dr_diff"] == pytest.approx(-d, abs=1e-15)


def test_empty_switch_group_is_not_estimable_and_different_counts_allowed():
    y, t, e, m0, m1, r, tau = _data()
    psi = aipw_psi(y, t, e, m0, m1)
    rows, _ = decompose(psi, topk_policy(r, 0.3), topk_policy(r, 0.3), t, e, {"r": r})
    sw = [x for x in rows if x["group"].startswith("switch")]
    assert all(x["status"] == "not_estimable" and x["psi_mean"] is None and x["contribution"] == 0 for x in sw)
    pa, pb = topk_policy(r, 0.1), topk_policy(tau, 0.4)                      # 不同人数：恒等式仍成立，交换量不相等
    s = decompose(psi, pa, pb, t, e, {})[1]
    assert s["total_dr_diff"] == pytest.approx(dr_pair(y, t, e, m0, m1, pa, pb)["delta"], abs=1e-14)
    assert s["swap_mass_in"] > s["swap_mass_out"]


def test_row_order_invariance_with_heavy_ties():
    y, t, e, m0, m1, r, tau = _data(seed=3, decimals=1)
    perm = np.random.default_rng(9).permutation(len(y))
    w = group_weights(topk_policy(r, 0.3), topk_policy(tau, 0.3))
    w2 = group_weights(topk_policy(r[perm], 0.3), topk_policy(tau[perm], 0.3))
    for g in GROUPS:
        assert np.allclose(w2[g], w[g][perm])


def test_gap_bootstrap_equals_expanded_copies_and_is_reproducible():
    y, t, e, m0, m1, r, tau = _data(n=600, seed=5)
    psi = aipw_psi(y, t, e, m0, m1)
    n = len(y)
    a = bootstrap_gap(psi, r, tau, [0.3], 3, seed=11)["budgets"][0.3]
    b = bootstrap_gap(psi, r, tau, [0.3], 3, seed=11)["budgets"][0.3]
    assert a == b
    rng, tot = np.random.default_rng(11), []
    for _ in range(3):                                                       # 展开成逐副本后直接取前 30%
        idx = np.repeat(np.arange(n), np.bincount(rng.integers(0, n, n), minlength=n))
        d = topk_policy(tau[idx], 0.3) - topk_policy(r[idx], 0.3)
        tot.append(float((d * psi[idx]).mean()))
    assert a["total"]["ci_low"] == pytest.approx(np.quantile(tot, 0.025)) and a["total"]["ci_high"] == pytest.approx(np.quantile(tot, 0.975))


def test_missing_predictions_listed_and_no_output(tmp_path):
    ctx = make_run(tmp_path)
    load_script("02b_select_and_freeze").select_and_freeze(ctx)
    assert missing_inputs(ctx) == []
    (ctx.processed / "preds_visit_test.parquet").unlink()
    with pytest.raises(AnalysisError, match="preds_visit_test.parquet"):
        require_inputs(ctx)
    assert not (ctx.artifacts / "analysis").exists()
