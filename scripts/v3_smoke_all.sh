#!/usr/bin/env bash
# V3 合成 smoke：三臂（hillstrom 合成样本）、五臂（半合成合成协变量）与微型合成，按 M6 相同子命令贯通 M0–M7。
# 不依赖真实路径：清掉 UPLIFT_DATA_ROOT；输出写到 UPLIFT_V3_HOME（默认临时目录）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
unset UPLIFT_DATA_ROOT
export OMP_WAIT_POLICY=PASSIVE
export UPLIFT_V3_HOME="${UPLIFT_V3_HOME:-$(mktemp -d)}"
echo "V3 smoke 输出根：$UPLIFT_V3_HOME"
for ds in synthetic hillstrom semi_synthetic; do
  b=(python scripts/run_v3.py --dataset "$ds" --mode smoke --run-id ci01)
  "${b[@]}" --through M6
  "${b[@]}" --resume --freeze
  "${b[@]}" --resume --evaluate
  "${b[@]}" --resume --through M7
  "${b[@]}" --check M7
done
echo "V3 smoke M0–M7 OK"
