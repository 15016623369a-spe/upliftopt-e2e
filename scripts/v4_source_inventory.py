"""V4 M0：只读盘点 V3.1 原树并登记 bootstrap/source_inventory.json（不写原树、不含本机绝对路径）。

    python -B scripts/v4_source_inventory.py --v3-tree ../upliftopt-v3-hs

登记：原树提交、分支、未提交差异与未跟踪文件、白名单实际文件哈希、V4 树复制核对、旧运行的 --check M7 与冻结包复验、
历史包清单（缺失标 HISTORY_UNAVAILABLE）与环境。对原树的 git 调用一律带 GIT_OPTIONAL_LOCKS=0（不刷新索引），
Python 一律 -B（不写字节码缓存）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HISTORY = ("hillstrom/full/hsF01", "semi_synthetic/full/simF01")
# 导入后 V4 有意修改的白名单文件（追加 V4 忽略规则、V4 CI 任务）；其余任何差异都视为意外
V4_INTENTIONAL = (".gitignore", ".github/workflows/ci.yml")
RO_ENV = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "PYTHONDONTWRITEBYTECODE": "1"}


def _git(tree: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=tree, capture_output=True, check=True, env=RO_ENV).stdout


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-tree", default=str(ROOT.parent / "upliftopt-v3-hs"))
    ap.add_argument("--out", default=str(ROOT / "bootstrap" / "source_inventory.json"))
    ns = ap.parse_args()
    v3 = Path(ns.v3_tree).resolve()
    names = sorted(x.decode() for x in _git(v3, "ls-files", "-co", "--exclude-standard", "-z").split(b"\0") if x)
    untracked = sorted(x.decode() for x in _git(v3, "ls-files", "-o", "--exclude-standard", "-z").split(b"\0") if x)
    diff = _git(v3, "diff", "HEAD", "--binary")
    files = {n: _sha(v3 / n) for n in names if (v3 / n).is_file()}
    copy_bad = [n for n, s in files.items() if not (ROOT / n).is_file() or _sha(ROOT / n) != s]
    links = [str(p.relative_to(v3)) for p in v3.rglob("*") if p.is_symlink() and ".git" not in p.parts]
    checks = {}
    for h in EXPECTED_HISTORY:
        ds, mode, rid = h.split("/")
        rd = v3 / "artifacts" / "v3" / ds / mode / rid
        if not (rd / "run.json").is_file():
            checks[h] = {"status": "HISTORY_UNAVAILABLE"}
            continue
        r = subprocess.run([sys.executable, "-B", "scripts/run_v3.py", "--dataset", ds, "--mode", mode, "--run-id", rid,
                            "--check", "M7"], cwd=v3, capture_output=True, text=True, env=RO_ENV)
        vf = subprocess.run([sys.executable, "-B", "-c",
                             "import json,sys;from pathlib import Path;from src.v3.freeze import verify_freeze;"
                             "from src.v3.config import load_config;"
                             f"c=verify_freeze(Path('{rd.relative_to(v3).as_posix()}'),load_config('{ds}'));"
                             "print(json.dumps({'verified':c.verified,'signoff':c.signoff,'protocol_sha256':c.protocol_sha256,"
                             "'frozen_sha256':c.frozen_policy_sha256}))"], cwd=v3, capture_output=True, text=True, env=RO_ENV)
        checks[h] = {"check_M7_exit": r.returncode, "check_M7_last": r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "",
                     "verify_freeze": json.loads(vf.stdout) if vf.returncode == 0 else {"error": vf.stderr[-500:]},
                     "report_files": sorted(p.name for p in (v3 / "reports" / "v3" / ds / mode / rid).glob("*"))}
    runs = sorted(str(p.parent.relative_to(v3 / "artifacts" / "v3")) for p in (v3 / "artifacts" / "v3").glob("*/*/*/run.json"))
    sys.path.insert(0, str(ROOT))
    from src.v3.run import environment_fingerprint
    import torch
    inv = {
        "schema": "upliftopt-v4.0/source_inventory",
        "v3_tree": {"name": v3.name, "commit": _git(v3, "rev-parse", "HEAD").decode().strip(),
                    "branch": _git(v3, "rev-parse", "--abbrev-ref", "HEAD").decode().strip(),
                    "status_porcelain": _git(v3, "status", "--porcelain", "--untracked-files=normal").decode().splitlines(),
                    "uncommitted_diff_sha256": hashlib.sha256(diff).hexdigest(), "uncommitted_diff_bytes": len(diff),
                    "untracked_files": len(untracked), "deleted_tracked": _git(v3, "ls-files", "--deleted").decode().split(),
                    "symlinks": links, "whitelist_files": len(files), "files": files},
        "v4_tree": {"name": ROOT.name, "branch": _git(ROOT, "rev-parse", "--abbrev-ref", "HEAD").decode().strip(),
                    "base_commit": _git(ROOT, "rev-parse", "HEAD").decode().strip(),
                    "modified_after_import": sorted(set(copy_bad) & set(V4_INTENTIONAL)),
                    "unexpected_mismatch": sorted(set(copy_bad) - set(V4_INTENTIONAL)),
                    "isolation": "独立克隆（--no-hardlinks，已移除远端），按白名单补入 V3.1 工作区实际文件；原树未改写、未清理、未提交"},
        "history": {"expected": checks, "all_v3_runs": runs,
                    "note": "旧 Hillstrom Test 不重开补档；缺包标 HISTORY_UNAVAILABLE 后可继续烟测"},
        "environment": environment_fingerprint() | {"torch_threads": torch.get_num_threads(), "device": "cpu"},
        "regression_reference": "V3 终验 429 项为历史参考；本轮在无数据副本重跑结果见 bootstrap/m0_regression.json",
    }
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    unexpected = sorted(set(copy_bad) - set(V4_INTENTIONAL))
    print(f"inventory: {len(files)} files, unexpected mismatch {len(unexpected)}, intentional {sorted(set(copy_bad) & set(V4_INTENTIONAL))}, history "
          f"{ {k: v.get('check_M7_exit', v.get('status')) for k, v in checks.items()} }")
    return 0 if not unexpected and all(v.get("check_M7_exit") == 0 for v in checks.values()) else 4


if __name__ == "__main__":
    sys.exit(main())
