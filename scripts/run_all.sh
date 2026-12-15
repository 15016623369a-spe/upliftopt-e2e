#!/usr/bin/env bash
# 用法：bash scripts/run_all.sh [--smoke | --dev | --full]
# 01 切分 → 02 建模 → 02b 验证集决策并冻结 → 03–06 Test 评估 → 报告；任一阶段失败立即退出。
# 02b 必须在任何读取 Test 标签的阶段之前运行；03–06 启动时校验冻结策略与输入指纹，不匹配即中止。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
for s in 01_rct_audit_and_split 02_baseline_vs_uplift 02b_select_and_freeze 03_evaluation_and_bootstrap \
         04_segment_profiling 05_budget_optimization 06_online_ab_plan 07_policy_evaluation; do
  echo "=== $s"; "$PY" "experiments/$s.py" "$@"
done
"$PY" scripts/build_report.py "$@"
"$PY" scripts/write_manifest.py "$@"
"$PY" scripts/check_artifacts.py "$@"
