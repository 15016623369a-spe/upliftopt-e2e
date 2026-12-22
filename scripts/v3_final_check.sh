#!/usr/bin/env bash
# M7 终验：在包含本轮未提交代码的干净副本里复跑 M0 旧 CI、全部 pytest 与 V3 合成 M0–M7。CI 禁用真实目录。
# 结果写 artifacts/v3/final_check.json（不含本机路径）。用法：bash scripts/v3_final_check.sh
set -uo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
D="$(mktemp -d)"
OUT="$SRC/artifacts/v3/final_check.json"
cd "$SRC"
# 已跟踪 + 未忽略的未跟踪文件（即含未提交修改）；data/、运行目录等被 .gitignore 排除
git ls-files -co --exclude-standard -z | xargs -0 tar -cf - | tar -xf - -C "$D"
cd "$D"
git init -q && git add -A && git -c user.name=v3-final -c user.email=v3-final@example.invalid commit -qm "v3 final check snapshot"
unset UPLIFT_DATA_ROOT
export OMP_WAIT_POLICY=PASSIVE UPLIFT_V3_HOME="$D/v3home"
mkdir -p "$UPLIFT_V3_HOME" && cp -R artifacts/v3 "$UPLIFT_V3_HOME/" 2>/dev/null || true
run() { local name="$1"; shift; local t0=$SECONDS; "$@" > "$D/$name.log" 2>&1; local rc=$?; echo "$rc" > "$D/$name.rc"; echo "$name exit=$rc ($((SECONDS-t0))s)"; }
rc() { cat "$D/$1.rc"; }
[ -n "$(find data -type f ! -name .gitkeep 2>/dev/null)" ] && { echo "干净副本里出现了数据文件，拒绝"; exit 4; }
run pytest_all python -m pytest -q
run v2_run_all_smoke bash scripts/run_all.sh --smoke
run v2_run_analyses_smoke bash scripts/run_analyses.sh --smoke
run v2_check_artifacts_smoke python scripts/check_artifacts.py --smoke
run v3_smoke_m0_m7 bash scripts/v3_smoke_all.sh
summary="$(tail -1 "$D/pytest_all.log")"
python - "$OUT" "$summary" "$(rc pytest_all)" "$(rc v2_run_all_smoke)" "$(rc v2_run_analyses_smoke)" \
  "$(rc v2_check_artifacts_smoke)" "$(rc v3_smoke_m0_m7)" "$(cd "$SRC" && git rev-parse HEAD)" <<'PY'
import json, sys, datetime, re
out, summary, *codes, head = sys.argv[1:]
names = ["pytest_all", "v2_run_all_smoke", "v2_run_analyses_smoke", "v2_check_artifacts_smoke", "v3_smoke_m0_m7"]
codes = dict(zip(names, map(int, codes)))
counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary)}
ok = all(v == 0 for v in codes.values()) and counts.get("failed", 0) == 0 and counts.get("skipped", 0) == 0 \
    and counts.get("error", 0) == counts.get("errors", 0) == 0
json.dump({"status": "PASS" if ok else "FAIL", "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "base_commit": head, "includes_uncommitted": True, "real_data_dirs": "禁用（干净副本无 data/，UPLIFT_DATA_ROOT 未设）",
           "exit_codes": codes, "pytest": {"summary": summary, **counts}}, open(out, "w"), ensure_ascii=False, indent=2)
print("final check", "PASS" if ok else "FAIL", codes, summary)
PY
