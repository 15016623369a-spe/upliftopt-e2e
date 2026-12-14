"""跨预算切点的并列得分按比例分摊：选中概率之和精确等于目标；打乱行序后按 row_id 还原，概率逐行一致。
Hillstrom 参照臂只看 Policy Valid：Test 上最优臂相反时仍用验证集选出的臂。"""
from __future__ import annotations

import numpy as np
import pytest

from src.experiment.ab_design import topk_policy
from src.policy.selector import select_reference_arm


@pytest.mark.parametrize("frac", [0.1, 0.25, 0.3, 0.77])
def test_tie_shares_sum_to_target_and_row_order_invariant(frac):
    rng = np.random.default_rng(3)
    n = 5000
    s = np.round(rng.normal(size=n), 1)                     # 大量并列
    row_id = rng.permutation(n) + 1000
    pi = topk_policy(s, frac)
    assert pi.sum() == pytest.approx(frac * n, abs=1e-9)
    assert ((pi > 0) & (pi < 1)).sum() <= np.unique(s, return_counts=True)[1].max()   # 至多一个并列组取分数
    perm = rng.permutation(n)
    pi2 = topk_policy(s[perm], frac)
    back = dict(zip(row_id[perm], pi2))
    assert np.allclose([back[r] for r in row_id], pi)


def test_reference_arm_frozen_on_valid_even_if_test_disagrees():
    rng = np.random.default_rng(0)
    n = 30000
    costs = np.array([0.12, 0.06])
    names = ["Mens E-Mail", "Womens E-Mail"]

    def sample(lift_1, lift_2):
        arm = rng.integers(0, 3, n)
        spend = rng.exponential(1.0, n) + np.where(arm == 1, lift_1, 0) + np.where(arm == 2, lift_2, 0)
        return arm, spend

    a_v, s_v = sample(0.8, 0.1)                             # 验证集：Mens 更好
    a_t, s_t = sample(0.1, 0.8)                             # 测试集：Womens 更好
    valid = select_reference_arm(a_v, s_v, costs, 0.3, names)
    test = select_reference_arm(a_t, s_t, costs, 0.3, names)
    assert valid["reference_arm"] == "Mens E-Mail" and test["reference_arm"] == "Womens E-Mail"
