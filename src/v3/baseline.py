"""M0：保住 V2。

- `record_baseline`：在 V2 基线提交的临时副本里跑旧 CI（pytest + smoke 全流程 + 分析 + 产物检查），
  记录提交、解释器、依赖、耗时、测试计数、V2 冻结产物哈希与临时日志哈希，写 artifacts/v3/baseline.json；
- `run_m0`：每个运行的 M0 阶段。核对配置、标签、依赖、源码指纹、基线记录、V2 冻结产物未被覆盖、
  运行目录、数据根、标签守卫与运行锁。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from src.v3.access import LabelGate
from src.v3.config import COST_LABEL, DATA_LABELS, SYNTHETIC_LABEL
from src.v3.errors import AccessDenied, DependencyError
from src.v3.run import (REPO_ROOT, REQUIRED, RunContext, StageResult, atomic_write_json, environment_fingerprint,
                        load_json, rel_run, sha256_file, source_fingerprint, utc_now)

PROTECTED_DIRS = ("artifacts", "reports")
EXCLUDED_PREFIXES = ("artifacts/v3/", "reports/v3/", "artifacts/v4/", "reports/v4/")
# 负责人于 2026-12-22 决定移除的个人笔记；其余 V2 产物仍须与基线逐字节一致
REMOVED = ("reports/project2_revision_suggestions.md",)
OLD_CI_STEPS = (
    ("pytest", ["{py}", "-m", "pytest", "-q"]),
    ("run_all_smoke", ["bash", "scripts/run_all.sh", "--smoke"]),
    ("run_analyses_smoke", ["bash", "scripts/run_analyses.sh", "--smoke"]),
    ("check_artifacts_smoke", ["{py}", "scripts/check_artifacts.py", "--smoke"]),
)
_COUNT_RE = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?)\b")
_DUR_RE = re.compile(r"\bin ([\d.]+)s\b")


def parse_pytest_summary(text: str) -> dict[str, Any]:
    """解析 pytest 最后一行汇总（-q 与常规格式均可）。找不到汇总行视为失败。"""
    lines = [ln for ln in text.splitlines() if _DUR_RE.search(ln) and _COUNT_RE.search(ln)]
    if not lines:
        raise ValueError("pytest 输出里没有汇总行")
    last = lines[-1]
    out: dict[str, Any] = dict.fromkeys(("passed", "failed", "skipped", "errors", "xfailed", "xpassed",
                                         "deselected", "warnings"), 0)
    for n, kind in _COUNT_RE.findall(last):
        out[{"error": "errors", "warning": "warnings"}.get(kind, kind)] += int(n)
    out["duration_s"] = float(_DUR_RE.search(last).group(1))
    out["summary_line"] = last.strip("= ").strip()
    return out


def protected_files(root: Path = REPO_ROOT) -> list[str]:
    """V2 已提交的产物与报告（splits.json、frozen_policy.json、旧报告、归档清单等），不含 V3 目录。"""
    try:
        raw = subprocess.run(["git", "ls-files", "-z", "--", *PROTECTED_DIRS], cwd=root, capture_output=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise DependencyError(f"无法列出 V2 产物：{e}") from None
    return sorted(f for f in (x.decode() for x in raw.split(b"\0") if x) if not f.startswith(EXCLUDED_PREFIXES))


def hash_protected(root: Path, files: list[str]) -> dict[str, str | None]:
    return {f: (sha256_file(root / f) if (root / f).is_file() else None) for f in files}


# ---------------------------------------------------------------- 基线记录（一次性）
def record_baseline(commit: str, root: Path = REPO_ROOT, out: Path | None = None, keep_tmp: bool = False) -> dict:
    out = out or root / "artifacts" / "v3" / "baseline.json"
    log_dir = out.parent / "baseline_logs"
    tmp = Path(tempfile.mkdtemp(prefix="v3-old-ci-"))
    t_all = time.perf_counter()
    try:
        arch = subprocess.run(["git", "archive", commit], cwd=root, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-xf", "-", "-C", str(tmp)], input=arch, check=True)
        env = {**os.environ, "OMP_WAIT_POLICY": "PASSIVE"}
        steps: dict[str, Any] = {}
        failed = False
        for name, cmd in OLD_CI_STEPS:
            if failed:
                steps[name] = {"exit_code": None, "status": "NOT_RUN"}
                continue
            argv = [sys.executable if c == "{py}" else c for c in cmd]
            log = tmp / f"{name}.log"
            t0 = time.perf_counter()
            with log.open("wb") as f:
                rc = subprocess.run(argv, cwd=tmp, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            steps[name] = {"exit_code": rc, "seconds": round(time.perf_counter() - t0, 2),
                           "command": " ".join("python" if a == sys.executable else a for a in argv)}
            failed = rc != 0
        pytest_counts = parse_pytest_summary((tmp / "pytest.log").read_text(encoding="utf-8", errors="replace"))
        files = protected_files(root)
        before = hash_protected(root, files)
        after = hash_protected(tmp, files)
        log_dir.mkdir(parents=True, exist_ok=True)
        logs = {}
        for name, _ in OLD_CI_STEPS:
            src = tmp / f"{name}.log"
            if src.exists():
                shutil.copy2(src, log_dir / src.name)
                logs[name] = {"sha256": sha256_file(src), "bytes": src.stat().st_size,
                              "local_copy": f"artifacts/v3/baseline_logs/{src.name}"}
        env_fp = environment_fingerprint()
        ok = (all(s.get("exit_code") == 0 for s in steps.values()) and pytest_counts["passed"] > 0
              and pytest_counts["failed"] == pytest_counts["errors"] == pytest_counts["skipped"] == 0
              and before == after)
        rec = {
            "schema": "upliftopt-v3.1/baseline", "status": "PASS" if ok else "FAIL", "recorded_utc": utc_now(),
            "v2_commit": commit, "worktree_head": source_fingerprint(root)["commit"],
            "interpreter": {"python": env_fp["python"], "implementation": env_fp["implementation"],
                            "conda_env": env_fp["conda_env"]},
            "environment": env_fp,
            "old_ci": {"isolation": "git archive <v2_commit> 解包到临时目录；无 data/raw，smoke 自动退回合成夹具",
                       "temp_dir_name": tmp.name, "exit_codes": {k: v["exit_code"] for k, v in steps.items()},
                       "steps": steps, "pytest": pytest_counts, "logs": logs,
                       "total_seconds": round(time.perf_counter() - t_all, 2),
                       "v2_artifacts_unchanged_by_old_ci": before == after},
            "protected_v2": before,
            "note": "只验证已提交版本 cbefca2；终验（M7）还需在含本轮未提交代码的干净副本上复跑。",
        }
        atomic_write_json(out, rec)
        return rec
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 每个运行的 M0 阶段
def run_m0(ctx: RunContext) -> StageResult:
    cfg, checks, outputs = ctx.cfg, [], []
    exceptions: list[str] = []

    # 1 配置
    t0 = time.perf_counter()
    p = ctx.run_dir / "config.resolved.json"
    atomic_write_json(p, {"dataset": cfg.dataset, "file_sha256": cfg.file_sha256,
                          "canonical_sha256": cfg.canonical_sha256, "config": cfg.raw})
    outputs.append(p)
    checks.append(ctx.check("M0.config", "严格模式通过：无重复键/未知字段/非有限值/路径穿越/ID 冲突，语义一致",
                            f"通过，canonical={cfg.canonical_sha256[:16]}", True, t0=t0, evidence=p,
                            input_sha=cfg.file_sha256))

    # 2 标签
    t0 = time.perf_counter()
    want = SYNTHETIC_LABEL if cfg.mode_cfg(ctx.mode)["source"] == "synthetic" else DATA_LABELS[cfg.dataset]
    got = ctx.identity["labels"]
    checks.append(ctx.check("M0.labels", {"data": want, "cost": COST_LABEL}, got,
                            got == {"data": want, "cost": COST_LABEL}, t0=t0, evidence=ctx.run_dir / "run.json"))

    # 3 依赖与环境
    t0 = time.perf_counter()
    env = environment_fingerprint()
    p = ctx.run_dir / "environment.json"
    atomic_write_json(p, env)
    outputs.append(p)
    missing = [k for k in REQUIRED if env["packages"].get(k) is None]
    env_ok = not missing and env["sha256"] == ctx.identity["environment_sha256"]
    checks.append(ctx.check("M0.dependencies", f"必需依赖齐全 {list(REQUIRED)}，环境指纹与 run.json 一致",
                            f"缺失 {missing}" if missing else f"齐全，env={env['sha256'][:16]}",
                            "BLOCKED" if missing else env_ok, t0=t0, evidence=p, exit_code=3 if missing else 0))

    # 4 源码与未提交差异
    t0 = time.perf_counter()
    src = ctx.identity["source"]
    p = ctx.run_dir / "source.json"
    atomic_write_json(p, src)
    outputs.append(p)
    checks.append(ctx.check("M0.source", "源码、未提交差异逐项 SHA-256 已登记",
                            f"commit={src['commit'][:12]} dirty={src['dirty']} files={src['n_files']} "
                            f"source={src['source_sha256'][:12]} diff={src['diff_sha256'][:12]}", True, t0=t0,
                            evidence=p))

    # 5 V2 基线
    t0 = time.perf_counter()
    bpath = REPO_ROOT / cfg.raw["baseline"]["record"]
    base: dict[str, Any] | None = None
    if not bpath.is_file():
        actual, ok = "baseline.json 不存在：先运行 python scripts/v3_baseline.py", False
    else:
        base = load_json(bpath)
        pt = base.get("old_ci", {}).get("pytest", {})
        codes = base.get("old_ci", {}).get("exit_codes", {})
        ok = (base.get("status") == "PASS" and base.get("v2_commit") == cfg.raw["baseline"]["v2_commit"]
              and pt.get("failed") == 0 and pt.get("errors") == 0 and pt.get("skipped") == 0
              and pt.get("passed", 0) > 0 and len(codes) == 4 and all(v == 0 for v in codes.values()))
        actual = {"status": base.get("status"), "v2_commit": str(base.get("v2_commit"))[:12],
                  "pytest": pt.get("summary_line"), "exit_codes": codes}
    checks.append(ctx.check("M0.baseline", "V2 旧 CI 在基线提交的临时副本中全部通过（0 失败 0 跳过，smoke 全流程退出码 0）",
                            actual, ok, t0=t0, command="python scripts/v3_baseline.py",
                            input_sha=sha256_file(bpath) if bpath.is_file() else ""))

    # 6 V2 冻结产物未被覆盖
    t0 = time.perf_counter()
    if base is None:
        checks.append(ctx.check("M0.protected_v2", "V2 已提交产物哈希与基线一致", "无基线记录", False, t0=t0))
    else:
        files = protected_files(REPO_ROOT)
        now = hash_protected(REPO_ROOT, files)
        rec = {f: h for f, h in base.get("protected_v2", {}).items() if f not in REMOVED}
        changed = sorted(f for f in set(now) | set(rec) if now.get(f) != rec.get(f))
        checks.append(ctx.check("M0.protected_v2", f"{len(rec)} 个 V2 已提交产物（splits.json、frozen_policy.json、"
                                "旧报告、归档清单）哈希与基线一致", f"{len(now)} 个文件，变化 {changed[:5]}",
                                not changed and "artifacts/splits.json" in now, t0=t0))

    # 7 运行目录
    t0 = time.perf_counter()
    run_rel, rep_rel = rel_run(cfg.dataset, ctx.mode, ctx.run_id)
    inside = ctx.run_dir.resolve().is_relative_to((ctx.home / "artifacts" / "v3").resolve())
    checks.append(ctx.check("M0.run_dir", {"run_dir": run_rel, "report_dir": rep_rel}, ctx.identity["paths"],
                            inside and ctx.identity["paths"] == {"run_dir": run_rel, "report_dir": rep_rel}, t0=t0))

    # 8 数据根
    t0 = time.perf_counter()
    if cfg.mode_cfg(ctx.mode)["source"] == "synthetic":
        checks.append(ctx.check("M0.data_root", "smoke 不依赖真实路径（数据根为空）", str(ctx.data_root),
                                ctx.data_root is None, t0=t0))
    else:
        checks.append(ctx.check("M0.data_root", "数据根存在（--data-root 或 UPLIFT_DATA_ROOT）",
                                "已设置" if ctx.data_root else "未设置",
                                ctx.data_root is not None and ctx.data_root.is_dir(), t0=t0))

    # 9 标签守卫自检（用 mock 读取器：拒绝时底层读取次数必须为零）
    t0 = time.perf_counter()
    denied, calls = [], 0
    probes = [("test", "factual", "M2"), ("test", "factual", "M6")]
    if ctx.mode == "dev":
        probes.append(("test", "factual", "M7"))
    if cfg.dataset != "hillstrom":
        probes.append(("train", "truth", "M3"))
    for part, kind, stage in probes:
        reader = mock.Mock()
        gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, stage, data_root=ctx.data_root)
        try:
            gate.read(part, reader, expected_ids=np.array([1], dtype=np.int64), kind=kind)
        except AccessDenied:
            denied.append(f"{stage}:{part}:{kind}")
        calls += reader.call_count
    smoke_root_denied = True
    if ctx.mode == "smoke":
        try:
            LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M1").require_data_root()
            smoke_root_denied = False
        except AccessDenied:
            pass
    checks.append(ctx.check("M0.access", f"未冻结时拒绝 {len(probes)} 类越权读取且底层读取 0 次；smoke 无数据根",
                            f"拒绝 {len(denied)}/{len(probes)}，读取 {calls} 次，smoke 数据根拒绝={smoke_root_denied}",
                            len(denied) == len(probes) and calls == 0 and smoke_root_denied, t0=t0))

    # 10 运行锁
    t0 = time.perf_counter()
    holder = ctx.lock.holder_pid() if ctx.lock else None
    checks.append(ctx.check("M0.lock", f"运行锁由本进程持有（pid {os.getpid()}）", f"pid {holder}",
                            holder == os.getpid(), t0=t0))

    if ctx.identity["source"]["dirty"]:
        exceptions.append("源码含未提交修改（已登记 diff 哈希；终验须在含这些修改的干净副本复跑）")
    exceptions.append("smoke 三臂/五臂样本按 M6 子命令贯通到 M7 的验收，待 M1–M7 实现后在 M7 终验执行")
    return StageResult(checks, outputs, research_status=None,
                       summary=f"标签 {want}；V2 基线 {('PASS' if base and base.get('status') == 'PASS' else '缺失或失败')}",
                       exceptions=exceptions)
