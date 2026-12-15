"""阶段 2b：在验证集上做出全部策略决策并冻结（Test 只在冻结之后参与计算）。

读取：Model Valid / Policy Valid 的预测分与标签、Policy Valid 的处理前特征、Hillstrom Policy Valid、切分清单。
不读取：任何 Test 标签文件（删掉 Test 切分文件本阶段也能完成，见 tests/test_policy_isolation.py）。
输出：artifacts/<mode>/policy/<run_id>/frozen_policy.json 与 selection_log.csv（同一 run_id 不允许不同决策覆盖），
      以及最新一份 artifacts/<mode>/frozen_policy.json。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.policy.evaluation import load_features, load_hillstrom_scored, load_scored
from src.policy.registry import build_policy, compute_fingerprints, write_frozen
from src.policy.selector import SelectionInputs, select_policy
from src.utils.config import RunContext, context_from_cli
from src.utils.reproducibility import track_stage


def select_and_freeze(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    tgt, sec = cfg["target"], cfg["secondary_target"]
    inp = SelectionInputs(
        target=tgt, secondary_target=sec,
        mv={g: load_scored(ctx, g, "model_valid") for g in (tgt, sec)},
        pv={tgt: load_scored(ctx, tgt, "policy_valid")},
        pv_features=load_features(ctx, "policy_valid", cfg["columns"]["features"]),
        hill_pv=load_hillstrom_scored(ctx, "policy_valid"))
    decisions, log = select_policy(inp, cfg)
    policy = build_policy(ctx, decisions, compute_fingerprints(ctx))
    write_frozen(ctx, policy, log)
    return policy


def main() -> None:
    ctx = context_from_cli("02b_select_and_freeze")
    with track_stage("02b_select_and_freeze", ctx.run_meta) as info:
        policy = select_and_freeze(ctx)
        d = policy["decisions"]
        info.update({"run_id": policy["run_id"], "decision_sha256": policy["decision_sha256"], "champion": d["model"],
                     "budget_fraction": d["budget_fraction"]})
    print(f"run_id={policy['run_id']} decision={policy['decision_sha256'][:12]} champion={d['model']} "
          f"budget={d['budget_fraction']:.0%} cupac={d['cupac']['covariate']} hillstrom_ref={d['hillstrom']['reference_arm']}")


if __name__ == "__main__":
    main()
