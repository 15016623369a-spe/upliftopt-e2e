"""冻结策略的登记、指纹与校验。

frozen_policy.json = {schema_version, run_id, locked, decisions, decision_sha256, fingerprints, provenance}
- decisions：只含决策字段（模型、预算、基线、并列规则、估计器、协变量、Hillstrom 参照臂、校准与画像阈值……），
  decision_sha256 = 按键排序后的 SHA256，不含时间戳、运行编号与其它元数据；
- fingerprints：data / splits / config / model 四类输入指纹。run_id 由模式与输入指纹确定，
  输入任何一项变化都会得到新的 run_id，评估阶段找不到对应的冻结文件即拒绝运行；
- Test 标签不参与任何指纹：选择阶段在读不到 Test 标签文件时也必须能完成（Test 的行标识集合哈希由切分清单约束）。
同一 run_id 下已存在冻结文件时只允许决策完全相同的复用，决策不同直接报错，绝不静默覆盖。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.loader import split_path
from src.data.splitter import SCORED_SPLITS
from src.utils.config import ROOT, RunContext
from src.utils.fingerprint import file_sha256, files_sha256, git_state, json_sha256
from src.utils.reproducibility import load_json, save_json

SCHEMA_VERSION = 2
SELECTION_DATA_SPLITS = ("train", "model_valid", "policy_valid")     # 选择阶段可见的数据文件（不含 Test）
# 决定冻结内容的代码：改动它们即视为新的输入（新 run_id），而不是覆盖旧的冻结文件
SELECTION_CODE = ("src/policy/selector.py", "src/policy/registry.py", "src/optimization/budget_allocator.py",
                  "src/experiment/ab_design.py", "src/metrics/uplift_metrics.py", "experiments/02b_select_and_freeze.py")


class PolicyError(RuntimeError):
    """策略未冻结、被篡改、版本不兼容或输入指纹不匹配。"""


def decision_sha256(decisions: dict[str, Any]) -> str:
    return json_sha256(decisions)


def pred_files(ctx: RunContext) -> list[Path]:
    cfg = ctx.cfg
    files = [ctx.processed / f"preds_{tg}_{s}.parquet" for tg in (cfg["target"], cfg["secondary_target"]) for s in SCORED_SPLITS]
    files += [ctx.processed / f"hillstrom_preds_{s}.parquet" for s in SCORED_SPLITS]
    return files


def compute_fingerprints(ctx: RunContext) -> dict[str, str]:
    """四类输入指纹；只读取选择阶段可见的文件与不含标签的预测文件。"""
    sp = load_json(ctx.artifacts / "splits.json")
    missing = [p for p in pred_files(ctx) if not p.exists()]
    if missing:
        raise PolicyError(f"缺少预测文件 {[p.name for p in missing]}，请先运行 02_baseline_vs_uplift.py --{ctx.mode}")
    data = {ds: {"version": sp[ds]["data_version"],
                 **{s: file_sha256(split_path(ctx, ds, s)) for s in SELECTION_DATA_SPLITS}} for ds in ("criteo", "hillstrom")}
    splits = {ds: {s: [v["n"], v["row_id_set_sha256"], v["row_order_sha256"]] for s, v in sp[ds]["splits"].items()}
              for ds in ("criteo", "hillstrom")}
    return {"data_sha256": json_sha256(data), "splits_sha256": json_sha256(splits),
            "config_sha256": json_sha256(ctx.cfg), "model_sha256": files_sha256(pred_files(ctx)),
            "code_sha256": files_sha256(ROOT / f for f in SELECTION_CODE)}


def run_id_for(mode: str, fingerprints: dict[str, str]) -> str:
    return f"{mode}-{json_sha256(fingerprints)[:12]}"


def policy_dir(ctx: RunContext, run_id: str) -> Path:
    return ctx.artifacts / "policy" / run_id


def build_policy(ctx: RunContext, decisions: dict[str, Any], fingerprints: dict[str, str]) -> dict[str, Any]:
    run_id = run_id_for(ctx.mode, fingerprints)
    return {"schema_version": SCHEMA_VERSION, "run_id": run_id, "mode": ctx.mode, "locked": True,
            "decisions": decisions, "decision_sha256": decision_sha256(decisions), "fingerprints": fingerprints,
            "provenance": {"git": git_state(ROOT), "frozen_at_unix": int(time.time()),
                           "data_sources": ctx.sources, "replay": "仅支持当前样本回放（预测文件哈希见 model_sha256）"}}


def write_frozen(ctx: RunContext, policy: dict[str, Any], selection_log: pd.DataFrame) -> Path:
    """写入 artifacts/<mode>/policy/<run_id>/；同一 run_id 只允许决策相同的复用。最新一份另存为 frozen_policy.json。"""
    d = policy_dir(ctx, policy["run_id"])
    path = d / "frozen_policy.json"
    if path.exists():
        old = load_json(path)
        if old.get("decision_sha256") != policy["decision_sha256"]:
            raise PolicyError(f"{path} 已存在且决策不同（{old.get('decision_sha256', '')[:12]} ≠ {policy['decision_sha256'][:12]}），"
                              "拒绝覆盖；输入不变时决策应完全可复现，请检查代码或配置改动")
        policy = old                                    # 幂等复用：保留首次冻结的时间戳与来源
    else:
        save_json(policy, path)
        selection_log.to_csv(d / "selection_log.csv", index=False)
    save_json(policy, ctx.artifacts / "frozen_policy.json")
    return path


def verify_policy(policy: dict[str, Any], fingerprints: dict[str, str] | None = None) -> dict[str, Any]:
    if policy.get("schema_version") != SCHEMA_VERSION:
        raise PolicyError(f"冻结文件版本 {policy.get('schema_version')} 与当前代码 {SCHEMA_VERSION} 不兼容")
    if policy.get("locked") is not True:
        raise PolicyError("策略未锁定")
    if decision_sha256(policy["decisions"]) != policy.get("decision_sha256"):
        raise PolicyError("决策内容与 decision_sha256 不符（冻结文件被修改）")
    if fingerprints is not None:
        bad = [k for k, v in fingerprints.items() if policy["fingerprints"].get(k) != v]
        if bad:
            raise PolicyError(f"输入指纹不匹配：{bad}（数据、切分、配置或模型在冻结后发生了变化）")
    return policy


def require_frozen(ctx: RunContext) -> dict[str, Any]:
    """评估阶段入口：按当前输入重算指纹 → 定位冻结文件 → 校验；成功后把 run_id 写入上下文（随产物落盘）。"""
    fp = compute_fingerprints(ctx)
    run_id = run_id_for(ctx.mode, fp)
    path = policy_dir(ctx, run_id) / "frozen_policy.json"
    if not path.exists():
        raise PolicyError(f"当前输入（run_id={run_id}）没有冻结策略，请先运行 02b_select_and_freeze.py --{ctx.mode}")
    policy = verify_policy(load_json(path), fp)
    ctx.run_id, ctx.decision_sha256 = policy["run_id"], policy["decision_sha256"]
    return policy
