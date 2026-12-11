#!/usr/bin/env bash
# 用法：bash scripts/run_all.sh [--smoke | --dev | --full]
# 依次运行 01 → 06 并生成报告；任一阶段失败立即退出。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
for s in 01_rct_audit_and_split 02_baseline_vs_uplift 03_evaluation_and_bootstrap 04_segment_profiling 05_budget_optimization 06_online_ab_plan; do
  echo "=== $s"; "$PY" "experiments/$s.py" "$@"
done
"$PY" scripts/build_report.py "$@"
