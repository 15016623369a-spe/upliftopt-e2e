#!/usr/bin/env bash
# V4 无数据 CI：只执行 V4 无数据测试、烟测全链（M0–M9，内部模拟签收）与篡改反例。不读真实数据；输出写临时目录。
# 必测零失败零跳过；历史包保持只读。用法：bash scripts/v4_ci.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
unset UPLIFT_DATA_ROOT
export OMP_WAIT_POLICY=PASSIVE
export UPLIFT_V4_HOME="${UPLIFT_V4_HOME:-$(mktemp -d)}"
echo "V4 CI 输出根：$UPLIFT_V4_HOME"
out="$(python -m pytest -q -W error::UserWarning tests/v4 2>&1 | tail -1)"
echo "pytest tests/v4: $out"
echo "$out" | grep -Eq "failed|skipped|error" && { echo "V4 测试有失败或跳过"; exit 1; }
r=(python scripts/run_v4.py --mode smoke --run-id ci01)
"${r[@]}" --plan > /dev/null
"${r[@]}" --through M9
"${r[@]}" --check M9
# 篡改反例：改动任一阶段产物后 --check 必须失败
D="$UPLIFT_V4_HOME/artifacts/v4/smoke/ci01"
cp -R "$D" "$UPLIFT_V4_HOME/artifacts/v4/smoke/ci02"
python - "$UPLIFT_V4_HOME/artifacts/v4/smoke/ci02" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
r = json.loads((d / "run.json").read_text()); r["run_id"] = "ci02"; (d / "run.json").write_text(json.dumps(r))
p = d / "contrasts.json"; o = json.loads(p.read_text()); o["primary"]["mean"] = 1.0; p.write_text(json.dumps(o))
PY
if python scripts/run_v4.py --mode smoke --run-id ci02 --check M6 > /dev/null 2>&1; then echo "篡改反例未被拒绝"; exit 1; fi
echo "篡改反例：--check 拒绝（符合预期）"
echo "V4 CI OK"
