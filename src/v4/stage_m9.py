"""V4 M9 · 终验、交付、恢复。

full：核验 M6 通过、冻结与签收未变；`--bench-id` 指向同源码 bench 运行（M0/M3/M7/M8 通过）并引用其产物；
在含未提交源码的无数据干净副本运行全部回归（scripts/v4_final_check.sh：pytest、V2 smoke、V3 smoke、v4_ci.sh）；
两次离线重建核心表逐字节一致（运行时字段单独存放）；生成 report.md / negative_results.md / model_card.md / interview.md / tables / figures / manifest.json；
扫描交付物不含 ID、逐行名单、权重、密钥与本机路径。smoke：同样生成报告与重建核对，但不递归启动 CI。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from src.v3.errors import AcceptanceError, DependencyError
from src.v3.run import StageResult, atomic_write_json, load_json, sha256_file, verify_stage
from src.v4 import protocol as PR
from src.v4 import report as RP
from src.v4.run import REPO_ROOT, RunContext

FORBIDDEN = (re.compile(r"/Users/|/home/[a-z]|/private/|[A-Za-z]:\\\\"), re.compile(r"\brow_id\b"), re.compile(r"@gmail\.com"),
             re.compile(r"(?i)api[_-]?key|secret|token="))


def scan(files: list[Path]) -> list[str]:
    bad = []
    for f in files:
        if f.suffix == ".png":                                           # 图只含聚合曲线，不做文本扫描
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for rx in FORBIDDEN:
            if rx.search(txt):
                bad.append(f"{f.name}: {rx.pattern}")
    return bad


def _digest(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file()}


def run_m9(ctx: RunContext) -> StageResult:
    rd, home = ctx.run_dir, ctx.home
    t0 = time.perf_counter()
    checks, outputs, exc = [], [], []
    for st in [s for s in ctx.cfg.stages if s != "M9"]:
        s, prob = verify_stage(rd, st)
        if s != "PASS" or prob:
            raise DependencyError(f"{st} 未通过或证据损坏（{s} {prob}）：full 未评价不得跨过 M6")
    fz = rd / "freeze" if ctx.mode == "smoke" else rd
    man = PR.verify_freeze(fz)
    checks.append(ctx.check("M9.freeze", "冻结文件与签收在评价后未变", {"protocol": man["protocol_sha256"][:16]}, True, t0=t0))
    bench_rd = dev_rd = pilot_rd = None
    if ctx.mode == "full":
        if not ctx.bench_id:
            raise DependencyError("full 的 M9 须给 --bench-id（同源码 bench 运行）")
        bench_rd = home / "artifacts" / "v4" / "bench" / ctx.bench_id
        if not (bench_rd / "run.json").is_file():
            raise AcceptanceError(f"bench 运行 {ctx.bench_id} 不存在")
        bst = {st: verify_stage(bench_rd, st) for st in ("M0", "M3", "M7", "M8")}
        me, be = load_json(rd / "run.json")["source"], load_json(bench_rd / "run.json")["source"]
        same = all(me[k] == be[k] for k in ("commit", "source_sha256", "diff_sha256"))
        ok = same and all(v[0] == "PASS" and not v[1] for v in bst.values())
        checks.append(ctx.check("M9.bench", "--bench-id 指向同源码 bench 运行，M0/M3/M7/M8 通过", {"same_source": same,
                                "stages": {k: v[0] for k, v in bst.items()}}, ok))
        par = load_json(rd / "run.json")["parent"]
        pilot_rd = home / "artifacts" / "v4" / "pilot" / par["run_id"]
        dev_rd = home / "artifacts" / "v4" / "dev" / load_json(pilot_rd / "lock_ref.json")["dev_run"]
    # 两次离线重建核心表逐字节一致
    t1 = time.perf_counter()
    a, b = rd / "m9_rebuild" / "a", rd / "m9_rebuild" / "b"
    for d in (a, b):
        if d.exists():
            shutil.rmtree(d)
        RP.build(rd, d, bench_rd=bench_rd, dev_rd=dev_rd, pilot_rd=pilot_rd, home=home)
    da, db = _digest(a), _digest(b)
    checks.append(ctx.check("M9.rebuild", "两次离线重建（只读已存聚合）核心表与报告逐字节一致", {"files": len(da)}, da == db, t0=t1))
    out = rd / "delivery"                                           # 清单只覆盖运行目录内；另拷到 reports/v4/<mode>/<run_id>/
    if out.exists():
        shutil.rmtree(out)
    files = RP.build(rd, out, bench_rd=bench_rd, dev_rd=dev_rd, pilot_rd=pilot_rd, home=home)
    shutil.rmtree(rd / "m9_rebuild")
    paths = [Path(p) for p in files.values()]
    bad = scan(paths)
    checks.append(ctx.check("M9.export", "交付物不含 ID、逐行名单、权重、密钥、本机路径与真实用户明细", bad or "clean", not bad))
    # 干净副本回归
    reg: dict[str, Any]
    if ctx.mode == "smoke":
        reg = {"status": "NOT_RUN", "note": "smoke 的 M9 不递归启动 CI（回归由 full 的 M9 与 scripts/v4_ci.sh 执行）"}
    else:
        t2 = time.perf_counter()
        rp = rd / "m9_regression.json"
        r = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "v4_final_check.sh"), str(rp)], cwd=REPO_ROOT,
                           env={k: v for k, v in os.environ.items() if k not in ("UPLIFT_DATA_ROOT", "UPLIFT_V4_HOME")},
                           capture_output=True, text=True, timeout=6 * 3600)
        ctx.log(f"干净副本回归退出码 {r.returncode}：{(r.stdout + r.stderr)[-1500:]}")
        reg = load_json(rp) if rp.is_file() else {"status": "FAIL", "note": f"回归脚本未产出结果（{r.returncode}）"}
        outputs.append(rp)
        checks.append(ctx.check("M9.regression", "无数据干净副本：pytest、V2 smoke、V3 smoke、v4_ci.sh 全部 0 失败 0 跳过",
                                {k: reg.get(k) for k in ("status", "exit_codes", "pytest", "v4_ci")}, reg.get("status") == "PASS", t0=t2,
                                evidence=rp))
    wf = REPO_ROOT / ".github" / "workflows" / "v4.yml"
    ci_ok = wf.is_file() and "v4_ci.sh" in wf.read_text() and (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file()
    checks.append(ctx.check("M9.ci", "GitHub Actions 新增不依赖真实数据的独立 V4 任务，保留旧 CI（仅本地文件，不推送）",
                            {"v4.yml": wf.is_file(), "ci.yml_kept": (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file()}, ci_ok))
    mf = out / "manifest.json"
    atomic_write_json(mf, {"schema": "upliftopt-v4.0/delivery_manifest", "run_id": ctx.run_id, "mode": ctx.mode,
                           "label": load_json(rd / "contrasts.json")["label"], "cost_label": "SIMULATED_COST",
                           "files": {k: sha256_file(Path(v)) for k, v in files.items()},
                           "protocol_sha256": man["protocol_sha256"], "frozen_sha256": man["frozen_sha256"],
                           "source_sha256": load_json(rd / "run.json")["source"]["source_sha256"],
                           "bench_run": ctx.bench_id, "regression": reg.get("status"),
                           "core_tables": [f"tables/{t}" for t in RP.CORE_TABLES]})
    rt = out / "runtime.json"
    atomic_write_json(rt, {"m9_seconds": round(time.perf_counter() - t0, 1), "regression_seconds": reg.get("seconds")})
    outputs += [*paths, mf, rt]
    if ctx.report_dir.exists():
        shutil.rmtree(ctx.report_dir)
    shutil.copytree(out, ctx.report_dir)
    return StageResult(checks, outputs, summary=f"报告 {len(files)} 个文件；回归 {reg.get('status')}", exceptions=exc)
