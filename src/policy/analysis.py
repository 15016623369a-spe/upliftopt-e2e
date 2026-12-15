"""冻结策略之上的新增分析（09 决策分解、10 同货币预算）：身份、输入检查与不可覆盖的输出目录。

- parent_run_id 原样沿用冻结策略的 run_id，不修改历史值；
- analysis_id = SHA256(父运行, 决策哈希, 分析名, 独立分析配置, 分析代码指纹, 输入文件指纹)[:16]；
  独立配置不并入 ctx.cfg，因此不会改变原冻结策略的 config_sha256，也不会触发重训；
- 输出写到 artifacts/<mode>/analysis/<analysis_id>/：先写临时目录，耗时等非确定信息单独放 timing.json（不计入
  产物哈希）；目标目录已存在时，内容相同则幂等、不同则报错，绝不覆盖。
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from src.data.loader import split_path
from src.data.splitter import SCORED_SPLITS
from src.policy.registry import pred_files
from src.utils.config import ROOT, RunContext
from src.utils.fingerprint import file_sha256, files_sha256, git_state, json_sha256
from src.utils.reproducibility import save_json


class AnalysisError(RuntimeError):
    """缺少输入或输出与既有分析冲突。"""


def missing_inputs(ctx: RunContext) -> list[str]:
    """通过冻结校验与评估所需的最小文件集合；缺什么就列什么，不生成任何结果。"""
    need = [ctx.artifacts / "splits.json", ctx.artifacts / "frozen_policy.json", *pred_files(ctx)]
    need += [split_path(ctx, ds, s) for ds in ("criteo", "hillstrom") for s in ("train", *SCORED_SPLITS)]
    return [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in need if not p.exists()]


def require_inputs(ctx: RunContext) -> None:
    miss = missing_inputs(ctx)
    if miss:
        raise AnalysisError("缺少逐行预测或切分文件，无法在真实数据上复验（不会用聚合表推算）：\n  " + "\n  ".join(miss))


def analysis_identity(ctx: RunContext, policy: dict, name: str, analysis_cfg: dict, code_files: list[str],
                      input_files: list[Path]) -> dict[str, Any]:
    code = files_sha256(ROOT / f for f in code_files)
    inputs = files_sha256(input_files)
    ident = {"analysis": name, "mode": ctx.mode, "parent_run_id": policy["run_id"], "decision_sha256": policy["decision_sha256"],
             "analysis_config_sha256": json_sha256(analysis_cfg), "code_sha256": code, "inputs_sha256": inputs}
    return ident | {"analysis_id": json_sha256(ident)[:16], "code_files": code_files,
                    "input_files": sorted(p.name for p in input_files)}


def publish(ctx: RunContext, ident: dict, outputs: dict[str, Any], timing: dict) -> Path:
    """outputs: 文件名 → 写入函数 f(path)。先写临时目录再原子发布；同一 analysis_id 只允许内容完全相同的复现。"""
    base = ctx.artifacts / "analysis"
    dest = base / ident["analysis_id"]
    tmp = base / f".tmp-{ident['analysis_id']}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        for name, writer in outputs.items():
            writer(tmp / name)
        man = ident | {"outputs": {n: {"bytes": (tmp / n).stat().st_size, "sha256": file_sha256(tmp / n)} for n in outputs},
                       "data_sources": ctx.sources}
        save_json(man, tmp / "analysis_manifest.json")
        save_json(timing | {"git": git_state(ROOT), "finished_at_unix": int(time.time())}, tmp / "timing.json")
        if dest.exists():
            old = json.loads((dest / "analysis_manifest.json").read_text(encoding="utf-8"))
            if old["outputs"] != man["outputs"]:
                raise AnalysisError(f"{dest} 已存在且产物不同（分析不确定或文件被改动），拒绝覆盖")
            shutil.rmtree(tmp)
            return dest
        os.rename(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest
