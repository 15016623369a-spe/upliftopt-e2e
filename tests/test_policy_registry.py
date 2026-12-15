"""冻结文件的完整性：篡改决策、解锁、版本不符、同一 run_id 写入不同决策、冻结后改配置 / 换模型，都必须明确报错。"""
from __future__ import annotations

import pandas as pd
import pytest

from src.policy.registry import (PolicyError, build_policy, compute_fingerprints, policy_dir, require_frozen,
                                 verify_policy, write_frozen)
from src.utils.reproducibility import load_json, save_json
from tests.policy_fixture import load_script, make_run

freeze_mod = load_script("02b_select_and_freeze")


@pytest.fixture()
def frozen(tmp_path):
    ctx = make_run(tmp_path)
    pol = freeze_mod.select_and_freeze(ctx)
    return ctx, pol


def test_tampered_unlocked_or_wrong_schema_rejected(frozen):
    ctx, pol = frozen
    path = policy_dir(ctx, pol["run_id"]) / "frozen_policy.json"
    bad = load_json(path)
    bad["decisions"]["budget_fraction"] = 0.10
    save_json(bad, path)
    with pytest.raises(PolicyError, match="decision_sha256"):
        require_frozen(ctx)
    for field, value in (("locked", False), ("schema_version", 1)):
        p = dict(pol, **{field: value})
        with pytest.raises(PolicyError):
            verify_policy(p)


def test_no_silent_overwrite(frozen):
    ctx, pol = frozen
    other = dict(pol["decisions"], model="t_learner")
    clash = build_policy(ctx, other, pol["fingerprints"])
    assert clash["run_id"] == pol["run_id"]
    with pytest.raises(PolicyError, match="拒绝覆盖"):
        write_frozen(ctx, clash, pd.DataFrame())
    assert load_json(policy_dir(ctx, pol["run_id"]) / "frozen_policy.json")["decisions"]["model"] == pol["decisions"]["model"]
    same = build_policy(ctx, pol["decisions"], pol["fingerprints"])
    write_frozen(ctx, same, pd.DataFrame())                 # 决策相同：幂等复用


def test_changed_config_or_model_after_freeze_rejected(frozen):
    ctx, pol = frozen
    ctx.cfg["ab"]["policy_budget_frac"] = 0.20              # 冻结后改配置
    with pytest.raises(PolicyError, match="没有冻结策略"):
        require_frozen(ctx)
    ctx.cfg["ab"]["policy_budget_frac"] = 0.30
    require_frozen(ctx)
    p = ctx.processed / "preds_visit_test.parquet"          # 冻结后替换模型输出
    d = pd.read_parquet(p)
    d["x_learner"] = d["x_learner"][::-1].to_numpy()
    d.to_parquet(p, index=False)
    with pytest.raises(PolicyError):
        require_frozen(ctx)
    assert compute_fingerprints(ctx)["model_sha256"] != pol["fingerprints"]["model_sha256"]
