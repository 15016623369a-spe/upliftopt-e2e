#!/usr/bin/env python
"""只凭冻结汇总重建一份已验收运行的报告（修订版），不重新解封、不重跑评价。

python scripts/v4_report_revision.py --mode full --run-id v4f01 --rev r1 --bench-id v4b01

先核对原运行 M6 / M9、冻结文件与 bench 证据完好；重建两次逐字节比对；与原版核心表逐列核对数字相同；
写到 reports/v4/<mode>/<run_id>-<rev>/（已存在即拒绝），原版与运行目录都不改。修订说明取自 docs/v4/revisions/<run_id>-<rev>.md。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v3.errors import AcceptanceError, V3Error  # noqa: E402
from src.v3.run import atomic_write_json, load_json, sha256_file, verify_stage  # noqa: E402
from src.v4 import protocol as PR  # noqa: E402
from src.v4 import report as RP  # noqa: E402
from src.v4.run import out_home, source_fingerprint  # noqa: E402
from src.v4.stage_m9 import _digest, scan  # noqa: E402

INPUTS = ("run.json", "contrasts.json", "eval_summary.json", "paired_reps.csv", "mechanism.csv", "oracle.csv", "diagnostics.csv",
          "engineering.csv", "policy_value.csv", "action_switch.csv", "formal/lists_manifest.json", "manifest/M6.json", "manifest/M9.json")


def _intact(rd: Path, stages: tuple[str, ...]) -> None:
    for st in stages:
        s, prob = verify_stage(rd, st)
        if s != "PASS" or prob:
            raise AcceptanceError(f"{rd.name} 的 {st} 未通过或证据损坏：{s} {prob}")


def same_numbers(old: Path, new: Path) -> list[str]:
    """原版每张核心表的每个共有列都须与修订版相同（允许新增列与新表）。返回核对过的表名。"""
    done = []
    for p in sorted((old / "tables").glob("*.csv")):
        if p.stat().st_size < 3:
            continue
        a, b = pd.read_csv(p), pd.read_csv(new / "tables" / p.name)
        cols = [c for c in a.columns if c in b.columns]
        lost = [c for c in a.columns if c not in b.columns]
        if len(a) != len(b) or lost:
            raise AcceptanceError(f"{p.name} 行数或列变化：{len(a)} → {len(b)}，缺列 {lost}")
        for c in cols:
            num = pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])
            ok = np.allclose(a[c].astype(float), b[c].astype(float), rtol=0, atol=1e-9, equal_nan=True) if num \
                else a[c].astype(str).equals(b[c].astype(str))
            if not ok:
                raise AcceptanceError(f"{p.name} 的 {c} 与原版不同：修订只能改表述，不能改数字")
        done.append(p.name)
    return done


def revise(home: Path, mode: str, run_id: str, rev: str, bench_id: str | None, note: Path) -> Path:
    rd = home / "artifacts" / "v4" / mode / run_id
    out = home / "reports" / "v4" / mode / f"{run_id}-{rev}"
    if out.exists():
        raise AcceptanceError(f"修订 {out.name} 已存在：换新的 --rev")
    if not note.is_file():
        raise AcceptanceError(f"缺修订说明 {note.name}")
    _intact(rd, ("M0", "M6", "M9"))
    man = PR.verify_freeze(rd / "freeze" if mode == "smoke" else rd)
    dirs: dict[str, Any] = {"bench_rd": None, "dev_rd": None, "pilot_rd": None}
    if mode == "full":
        if not bench_id or load_json(rd / "delivery" / "manifest.json")["bench_run"] != bench_id:
            raise AcceptanceError("--bench-id 须与原版引用的 bench 运行相同")
        dirs["bench_rd"] = home / "artifacts" / "v4" / "bench" / bench_id
        dirs["pilot_rd"] = home / "artifacts" / "v4" / "pilot" / load_json(rd / "run.json")["parent"]["run_id"]
        dirs["dev_rd"] = home / "artifacts" / "v4" / "dev" / load_json(dirs["pilot_rd"] / "lock_ref.json")["dev_run"]
        _intact(dirs["bench_rd"], ("M0", "M3", "M7", "M8"))
        for k in ("pilot_rd", "dev_rd"):
            _intact(dirs[k], ("M4", "M5"))
    log0 = sha256_file(rd / "access.jsonl")
    revision = {"id": rev, "note": note.read_text(encoding="utf-8")}
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a", Path(d) / "b"
        for x in (a, b):
            RP.build(rd, x, home=home, revision=revision, **dirs)
        if _digest(a) != _digest(b):
            raise AcceptanceError("两次重建不一致")
        tabs = same_numbers(rd / "delivery", a)
        bad = scan([p for p in a.rglob("*") if p.is_file()])
        if bad:
            raise AcceptanceError(f"交付物含禁止内容：{bad}")
        if sha256_file(rd / "access.jsonl") != log0:
            raise AcceptanceError("访问日志发生变化：修订不得读取封存数据")
        shutil.copytree(a, out)
    base = load_json(rd / "delivery" / "manifest.json")
    atomic_write_json(out / "manifest.json", {
        "schema": "upliftopt-v4.0/report_revision", "run_id": run_id, "revision": rev, "mode": mode, "label": base["label"],
        "cost_label": "SIMULATED_COST", "what": "只凭冻结汇总重建报告；没有重新解封，没有重跑评价",
        "files": {k: v for k, v in _digest(out).items() if k != "manifest.json"},
        "base": {"report_sha256": base["files"]["report.md"], "manifest_sha256": sha256_file(rd / "delivery" / "manifest.json"),
                 "evaluation_source_sha256": base["source_sha256"], "protocol_sha256": man["protocol_sha256"],
                 "frozen_sha256": man["frozen_sha256"], "bench_run": bench_id},
        "inputs": {i: sha256_file(rd / i) for i in INPUTS}, "tables_equal_to_base": tabs,
        "report_source_sha256": source_fingerprint()["source_sha256"], "access_log_unchanged": True})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--rev", required=True)
    ap.add_argument("--bench-id")
    ns = ap.parse_args(argv)
    try:
        out = revise(out_home(), ns.mode, ns.run_id, ns.rev, ns.bench_id, ROOT / "docs" / "v4" / "revisions" / f"{ns.run_id}-{ns.rev}.md")
    except V3Error as e:
        print(f"[report_revision] {type(e).__name__}: {e}", file=sys.stderr)
        return e.exit_code
    print(f"[report_revision] 已写 {out.relative_to(out_home())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
