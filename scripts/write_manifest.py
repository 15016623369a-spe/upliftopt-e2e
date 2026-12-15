"""运行清单：数据来源、代码与环境、冻结策略、切分与全部产物的指纹，写入 artifacts/<mode>/manifest.json。

用法：python scripts/write_manifest.py [--smoke | --dev | --full]（scripts/run_all.sh 在最后自动调用）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.fingerprint import file_sha256, files_sha256, git_state  # noqa: E402
from src.utils.reproducibility import hardware_info, load_json, save_json  # noqa: E402


def source_state() -> dict:
    """执行时的源代码指纹：src / experiments / scripts / configs 下所有文件的联合哈希，以及未提交改动的文件与哈希。
    工作区有改动时，仅凭提交号无法说明执行了什么，这里把改动文件的内容哈希一并记录。"""
    import subprocess
    files = sorted(p for d in ("src", "experiments", "scripts", "configs") for p in (ROOT / d).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    try:
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.splitlines()
        changed = sorted({ln[3:].strip() for ln in st if ln[3:].strip()})
    except (OSError, subprocess.CalledProcessError):
        changed = []
    return {"source_sha256": files_sha256(files), "n_source_files": len(files),
            "uncommitted": {c: file_sha256(ROOT / c) for c in changed if (ROOT / c).is_file()}}


def build_manifest(mode: str) -> dict:
    art = ROOT / "artifacts" / ("." if mode == "full" else mode)
    fp = load_json(art / "frozen_policy.json")
    audit = load_json(art / "rct_audit.json")
    files = sorted(p for p in art.iterdir() if p.is_file() and p.name != "manifest.json")
    return {"mode": mode, "run_id": fp["run_id"], "decision_sha256": fp["decision_sha256"], "fingerprints": fp["fingerprints"],
            "git": git_state(ROOT), "source": source_state(), "environment": hardware_info(),
            "data": {"criteo": audit["load"], "hillstrom": audit["hillstrom"]["load"]},
            "splits_sha256": file_sha256(art / "splits.json"),
            "artifacts": {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in files}}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    for m in ("smoke", "dev", "full"):
        g.add_argument(f"--{m}", dest="mode", action="store_const", const=m)
    mode = ap.parse_args().mode or "full"
    out = ROOT / "artifacts" / ("." if mode == "full" else mode) / "manifest.json"
    save_json(build_manifest(mode), out)
    print(f"manifest → {out}")


if __name__ == "__main__":
    main()
