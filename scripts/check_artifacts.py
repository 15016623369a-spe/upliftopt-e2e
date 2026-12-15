"""产物一致性门禁：所有 JSON 产物来自同一次冻结（run_id 一致）、合成数据标记与数据来源一致、关键文件齐全。
任何一项失败都以非零码退出。用法：python scripts/check_artifacts.py [--smoke | --dev | --full]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import SYNTHETIC_MARKER  # noqa: E402
from src.utils.reproducibility import load_json  # noqa: E402

STAGE_JSON = ["evaluation_summary.json", "segment_profile.json", "budget_optimization.json", "ab_plan.json", "policy_evaluation.json"]
REQUIRED = ["splits.json", "rct_audit.json", "model_training.json", "frozen_policy.json", *STAGE_JSON, "policy_value.csv",
            "estimator_reconciliation.csv", "propensity_sensitivity.csv", "policy_value_bootstrap.csv", "pacing_trials.csv", "ab_sample_size.csv"]


def check(mode: str) -> list[str]:
    art = ROOT / "artifacts" / ("." if mode == "full" else mode)
    errs = [f"缺少 {f}" for f in REQUIRED if not (art / f).exists()]
    if errs:
        return errs
    fp = load_json(art / "frozen_policy.json")
    for f in STAGE_JSON:
        meta = load_json(art / f)["_meta"]
        if meta.get("run_id") != fp["run_id"]:
            errs.append(f"{f} 的 run_id {meta.get('run_id')} ≠ 冻结策略 {fp['run_id']}")
        synthetic = any(v == "synthetic" for v in meta.get("data_sources", {}).values())
        if synthetic != (meta.get("warning") == SYNTHETIC_MARKER):
            errs.append(f"{f} 的合成数据标记与数据来源不一致")
        if mode == "full" and synthetic:
            errs.append(f"{f} 来自合成数据，不能用于正式报告")
    preview = ROOT / "reports" / "causal_uplift_report.md" if mode == "full" else art / "report_preview.md"
    if not preview.exists():
        errs.append(f"缺少报告 {preview.name}")
    elif any(v == "synthetic" for v in load_json(art / "ab_plan.json")["_meta"]["data_sources"].values()) and "合成数据" not in preview.read_text(encoding="utf-8")[:2000]:
        errs.append("合成数据生成的报告预览没有在开头标注")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    for m in ("smoke", "dev", "full"):
        g.add_argument(f"--{m}", dest="mode", action="store_const", const=m)
    mode = ap.parse_args().mode or "full"
    errs = check(mode)
    for e in errs:
        print("FAIL:", e)
    if errs:
        sys.exit(1)
    print(f"artifacts ok ({mode})")


if __name__ == "__main__":
    main()
