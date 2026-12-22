"""M0：在 V2 基线提交的临时副本里跑旧 CI，写 artifacts/v3/baseline.json（不含本机绝对路径）。

    python scripts/v3_baseline.py            # 默认基线提交取 configs/v3/hillstrom.yaml 的 baseline.v2_commit
    python scripts/v3_baseline.py --commit <sha>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.baseline import record_baseline  # noqa: E402
from src.v3.config import load_config  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--commit", default=load_config("hillstrom").raw["baseline"]["v2_commit"])
    p.add_argument("--keep-tmp", action="store_true", help="保留临时副本以便排查")
    ns = p.parse_args()
    rec = record_baseline(ns.commit, ROOT, keep_tmp=ns.keep_tmp)
    oc = rec["old_ci"]
    print(f"baseline {rec['status']}: commit={rec['v2_commit'][:12]} pytest='{oc['pytest']['summary_line']}' "
          f"exit_codes={oc['exit_codes']} total={oc['total_seconds']}s "
          f"v2_artifacts_unchanged={oc['v2_artifacts_unchanged_by_old_ci']} protected={len(rec['protected_v2'])}")
    return 0 if rec["status"] == "PASS" else 4


if __name__ == "__main__":
    sys.exit(main())
