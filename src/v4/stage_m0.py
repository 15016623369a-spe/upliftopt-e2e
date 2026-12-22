"""V4 M0 · 保全 V3，建立可复现入口（每个运行都执行）。

检查：配置解析与严格覆盖、标签、依赖与固定运行时（种子 / 线程 / 设备 / 确定性）、V4 源码指纹（含测试、依赖与公开协议）、
V3 源码清单与旧冻结包复验、无数据回归、V3 文件在 V4 树中未被改动、运行目录、数据根、数据权限自检与运行锁。
"""
from __future__ import annotations

import os
import time
from unittest import mock

import numpy as np

from src.v3.errors import AccessDenied
from src.v3.run import StageResult, atomic_write_json, load_json, sha256_file
from src.v4.access import LabelGateV4, UnsealCredential
from src.v4.run import REPO_ROOT, RunContext, environment_fingerprint, rel_run

REQUIRED = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "torch", "PyYAML")
# 声明的例外：README 只追加 V4 一节；baseline.py 只把 V4 报告目录排除出“V2 冻结产物”（否则 V4 报告入库即被误判为改动）
V4_INTENTIONAL = (".gitignore", ".github/workflows/ci.yml", "README.md", "src/v3/baseline.py", "tests/v3/test_m0_baseline.py",
                  "reports/project2_revision_suggestions.md")             # 后两项：负责人决定移除一份个人笔记


def run_m0(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    checks, outputs, exc = [], [], []

    t0 = time.perf_counter()
    p = rd / "config.resolved.json"
    atomic_write_json(p, cfg.resolved_json())
    outputs.append(p)
    checks.append(ctx.check("M0.config", "base + 模式严格覆盖：无未知 / 重复键、NaN、路径穿越，语义一致；输出单一 JSON",
                            {"mode": cfg.mode, "canonical": cfg.canonical_sha256[:16], "files": {k: v[:12] for k, v in cfg.file_sha256.items()}},
                            True, t0=t0, evidence=p))

    t0 = time.perf_counter()
    want = cfg.raw["labels"]["synthetic"] if cfg.synthetic else cfg.raw["labels"]["semi"]
    checks.append(ctx.check("M0.labels", {"data": want, "cost": "SIMULATED_COST"}, ctx.identity["labels"],
                            ctx.identity["labels"] == {"data": want, "cost": "SIMULATED_COST"}, t0=t0))

    t0 = time.perf_counter()
    p = rd / "environment.json"
    env = load_json(p)
    outputs.append(p)
    now = environment_fingerprint(ctx.runtime)
    missing = [k for k in REQUIRED if env["packages"].get(k) is None]
    rt = env["runtime"]
    ok = (not missing and env["sha256"] == ctx.identity["environment_sha256"] == now["sha256"]
          and rt["threads"] == cfg.raw["runtime"]["threads"] and rt["device"] == "cpu" and rt["deterministic"])
    checks.append(ctx.check("M0.environment", "依赖齐全；种子、线程、设备与确定性固定且与 run.json 一致",
                            {"missing": missing, "runtime": rt, "env": env["sha256"][:16]},
                            "BLOCKED" if missing else ok, t0=t0, evidence=p, exit_code=3 if missing else 0))

    t0 = time.perf_counter()
    src = ctx.identity["source"]
    p = rd / "source_fingerprint.json"
    atomic_write_json(p, src)
    outputs.append(p)
    cover = {"src", "scripts", "configs", "tests", "docs/v4"} <= set(src["code_paths"])
    checks.append(ctx.check("M0.source", "V4 指纹覆盖源码、脚本、配置、测试、依赖与公开协议；未提交差异单独哈希",
                            {k: src[k] for k in ("commit", "dirty", "n_files", "n_untracked")} |
                            {"source": src["source_sha256"][:12], "diff": src["diff_sha256"][:12]}, cover, t0=t0, evidence=p))

    t0 = time.perf_counter()
    inv_p = REPO_ROOT / cfg.raw["v3"]["inventory"]
    if not inv_p.is_file():
        checks.append(ctx.check("M0.inventory", "bootstrap/source_inventory.json 存在", "缺失", False, t0=t0))
        inv = None
    else:
        inv = load_json(inv_p)
        hist = inv["history"]["expected"]
        ok = (not inv["v4_tree"]["unexpected_mismatch"] and inv["v3_tree"]["deleted_tracked"] == []
              and all(h.get("check_M7_exit") == 0 and h.get("verify_freeze", {}).get("verified") for h in hist.values()))
        unavailable = [k for k, h in hist.items() if h.get("status") == "HISTORY_UNAVAILABLE"]
        if unavailable:
            exc.append(f"HISTORY_UNAVAILABLE：{unavailable}（可继续烟测，不重开旧 Test 补档）")
        checks.append(ctx.check("M0.inventory", "V3 原树盘点：白名单复制无意外差异；hsF01 / simF01 的 --check M7 与冻结包复验通过",
                                {"v3_commit": inv["v3_tree"]["commit"][:12], "files": inv["v3_tree"]["whitelist_files"],
                                 "history": {k: h.get("check_M7_exit", h.get("status")) for k, h in hist.items()}},
                                ok or bool(unavailable and cfg.synthetic), t0=t0, input_sha=sha256_file(inv_p)))

    t0 = time.perf_counter()
    reg_p = REPO_ROOT / cfg.raw["v3"]["regression"]
    reg = load_json(reg_p) if reg_p.is_file() else {}
    pt = reg.get("pytest", {})
    ok = (reg.get("status") == "PASS" and all(v == 0 for v in reg.get("exit_codes", {}).values()) and pt.get("passed", 0) > 0
          and pt.get("failed", 0) == 0 and pt.get("skipped", 0) == 0)
    checks.append(ctx.check("M0.regression", "无数据干净副本中既有 V2 / V3 回归全部通过（0 失败 0 跳过）",
                            {"status": reg.get("status"), "pytest": pt.get("summary"), "exit_codes": reg.get("exit_codes")},
                            ok, t0=t0, input_sha=sha256_file(reg_p) if reg_p.is_file() else ""))

    t0 = time.perf_counter()
    if inv is not None:
        changed = sorted(n for n, s in inv["v3_tree"]["files"].items()
                         if n not in V4_INTENTIONAL and (not (REPO_ROOT / n).is_file() or sha256_file(REPO_ROOT / n) != s))
        checks.append(ctx.check("M0.protected_v3", "V4 树中导入的 V3.1 源码、配置、测试与报告未被 V4 工作改动（V4_INTENTIONAL 声明的文件除外）",
                                {"files": len(inv["v3_tree"]["files"]), "changed": changed[:5]}, not changed, t0=t0))

    t0 = time.perf_counter()
    run_rel, rep_rel = rel_run(cfg.mode, ctx.run_id)
    inside = rd.resolve().is_relative_to((ctx.home / "artifacts" / "v4").resolve())
    checks.append(ctx.check("M0.run_dir", {"run_dir": run_rel, "report_dir": rep_rel}, ctx.identity["paths"],
                            inside and ctx.identity["paths"] == {"run_dir": run_rel, "report_dir": rep_rel}, t0=t0))

    t0 = time.perf_counter()
    if cfg.synthetic:
        checks.append(ctx.check("M0.data_root", "纯合成模式不依赖真实路径", str(ctx.data_root), ctx.data_root is None, t0=t0))
    else:
        checks.append(ctx.check("M0.data_root", "数据根存在（CLI 优先于 UPLIFT_DATA_ROOT）", "已设置",
                                ctx.data_root is not None and ctx.data_root.is_dir(), t0=t0))

    t0 = time.perf_counter()
    probes = [("hillstrom", "test", "factual", "M2"), ("hillstrom", "test", "factual", "M6"), ("hillstrom", "train", "truth", "M2"),
              ("semi", "eval", "factual", "M4"), ("semi", "train", "truth", "M3"), ("semi", "eval", "truth", "M6")]
    fake = UnsealCredential("someone-else", ctx.mode, (0,), "a" * 64, "b" * 64, _verified=True)
    denied, calls = 0, 0
    for ds, part, kind, stage in probes:
        for cred in (None, fake):
            reader = mock.Mock()
            try:
                LabelGateV4(ds, ctx.mode, ctx.run_id, stage, unseal=cred).read(part, reader, expected_ids=np.array([1]),
                                                                                kind=kind)
            except AccessDenied:
                denied += 1
            calls += reader.call_count
    checks.append(ctx.check("M0.access", f"Hillstrom 旧 Test、Eval 标签与真值在无凭据或他人凭据下全部拒绝（{2 * len(probes)} 类），底层读取 0 次",
                            {"denied": denied, "reader_calls": calls}, denied == 2 * len(probes) and calls == 0, t0=t0))

    t0 = time.perf_counter()
    holder = ctx.lock.holder_pid() if ctx.lock else None
    checks.append(ctx.check("M0.lock", f"运行锁由本进程持有（pid {os.getpid()}）", f"pid {holder}", holder == os.getpid(), t0=t0))
    if ctx.identity["source"]["dirty"]:
        exc.append("源码含未提交修改（已登记 diff 哈希；M9 在含这些修改的无数据干净副本复跑）")
    return StageResult(checks, outputs, summary=f"模式 {cfg.mode}，标签 {want}", exceptions=exc)
