#!/usr/bin/env bash
# 用法：bash scripts/run_analyses.sh [--smoke | --dev | --full]
# 在已完成 01–07 的父运行上：09 → 10 → 分别接受 → 重建报告与清单 → 校验 → 发布两次并核对副本。
# 分析编号取自两个脚本本次打印的 analysis_id=，不按目录时间挑选；任一步失败立即退出。
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:---full}"
PY="${PYTHON:-python}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT

capture() {                                  # 运行分析脚本，把唯一的编号写入 ANALYSIS_ID
  "$PY" "$@" | tee "$LOG"
  ANALYSIS_ID="$(sed -nE 's/^analysis_id=([0-9a-f]{16}) .*/\1/p' "$LOG")"
  if ! [[ "$ANALYSIS_ID" =~ ^[0-9a-f]{16}$ ]]; then
    echo "FAIL: 没有从 $1 的输出中取得唯一的 16 位分析编号：'$ANALYSIS_ID'" >&2
    exit 1
  fi
}
release() {                                  # 发布并核对实际副本，编号写入 SNAP
  "$PY" scripts/archive_run.py "$MODE" --release | tee "$LOG"
  SNAP="$(sed -nE 's/^snapshot ([0-9a-f]{16}) .*/\1/p' "$LOG")"
  "$PY" scripts/archive_run.py "$MODE" --verify-snapshot "$SNAP"
  "$PY" scripts/archive_run.py "$MODE" --verify-copy "$SNAP"
}

echo "=== 09_policy_gap";     capture experiments/09_policy_gap.py "$MODE";     GAP_ID="$ANALYSIS_ID"
echo "=== 10_monetary_budget"; capture experiments/10_monetary_budget.py "$MODE" --config configs/monetary_analysis.yaml; MONEY_ID="$ANALYSIS_ID"
[[ "$GAP_ID" != "$MONEY_ID" ]]
"$PY" scripts/archive_run.py "$MODE" --analysis "$GAP_ID"
"$PY" scripts/archive_run.py "$MODE" --analysis "$MONEY_ID"
"$PY" scripts/build_report.py "$MODE"
"$PY" scripts/write_manifest.py "$MODE"
"$PY" scripts/check_artifacts.py "$MODE"
"$PY" scripts/archive_run.py "$MODE" --verify-only
release; FIRST="$SNAP"
release                                      # 第二次发布前不重写清单：同一内容必须得到同一编号
if [[ "$SNAP" != "$FIRST" ]]; then echo "FAIL: 两次发布编号不同 $FIRST / $SNAP" >&2; exit 1; fi
echo "released ($MODE): policy_gap=$GAP_ID monetary=$MONEY_ID snapshot=$SNAP"
