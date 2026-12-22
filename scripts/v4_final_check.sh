#!/usr/bin/env bash
# V4 M9 终验回归：在包含未提交源码的无数据干净副本中运行 pytest（全部）、V2 smoke、V3 smoke 与 v4_ci.sh。
# 用法：bash scripts/v4_final_check.sh <结果 JSON 路径>。结果不含本机路径。
set -uo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?结果 JSON 路径}"
D="$(mktemp -d)"
cd "$SRC"
git ls-files -co --exclude-standard -z | xargs -0 tar -cf - | tar -xf - -C "$D"
cd "$D"
git init -q && git add -A && git -c user.name=v4-final -c user.email=v4-final@example.invalid commit -qm "v4 final check snapshot"
unset UPLIFT_DATA_ROOT UPLIFT_V4_HOME
export OMP_WAIT_POLICY=PASSIVE UPLIFT_V3_HOME="$D/v3home"
mkdir -p "$UPLIFT_V3_HOME" && cp -R artifacts/v3 "$UPLIFT_V3_HOME/" 2>/dev/null || true
[ -n "$(find data -type f ! -name .gitkeep 2>/dev/null)" ] && { echo "干净副本里出现了数据文件，拒绝"; exit 4; }
[ -d artifacts/v4 ] && [ -n "$(find artifacts/v4 -type f 2>/dev/null)" ] && { echo "干净副本里出现了 V4 运行产物，拒绝"; exit 4; }
T0=$SECONDS
run() { local name="$1"; shift; local t0=$SECONDS; "$@" > "$D/$name.log" 2>&1; local rc=$?; echo "$rc" > "$D/$name.rc"; echo "$name exit=$rc ($((SECONDS-t0))s)"; }
rc() { cat "$D/$1.rc"; }
run pytest_all python -m pytest -q
run v2_run_all_smoke bash scripts/run_all.sh --smoke
run v2_run_analyses_smoke bash scripts/run_analyses.sh --smoke
run v2_check_artifacts_smoke python scripts/check_artifacts.py --smoke
run v3_smoke_all bash scripts/v3_smoke_all.sh
run v4_ci env UPLIFT_V4_HOME="$D/v4home" bash scripts/v4_ci.sh
summary="$(tail -1 "$D/pytest_all.log")"
v4sum="$(grep 'pytest tests/v4' "$D/v4_ci.log" | tail -1)"
python - "$OUT" "$summary" "$v4sum" "$((SECONDS-T0))" "$(rc pytest_all)" "$(rc v2_run_all_smoke)" "$(rc v2_run_analyses_smoke)" \
  "$(rc v2_check_artifacts_smoke)" "$(rc v3_smoke_all)" "$(rc v4_ci)" "$(cd "$SRC" && git rev-parse HEAD)" <<'PY'
import json, sys, datetime, re
out, summary, v4sum, secs, *codes, head = sys.argv[1:]
names = ["pytest_all", "v2_run_all_smoke", "v2_run_analyses_smoke", "v2_check_artifacts_smoke", "v3_smoke_all", "v4_ci"]
codes = dict(zip(names, map(int, codes)))
cnt = lambda s: {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|warnings?)", s)}
c, c4 = cnt(summary), cnt(v4sum)
bad = lambda c: c.get("failed", 0) + c.get("skipped", 0) + c.get("error", 0) + c.get("errors", 0)
ok = all(v == 0 for v in codes.values()) and bad(c) == 0 and bad(c4) == 0 and c.get("passed", 0) > 0
json.dump({"status": "PASS" if ok else "FAIL", "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "base_commit": head, "includes_uncommitted": True, "real_data_dirs": "禁用（干净副本无 data/，UPLIFT_DATA_ROOT 未设）",
           "exit_codes": codes, "pytest": {"summary": summary, **c}, "v4_ci": {"summary": v4sum, **c4}, "seconds": int(secs)},
          open(out, "w"), ensure_ascii=False, indent=2)
print("v4 final check", "PASS" if ok else "FAIL", codes, summary)
PY
