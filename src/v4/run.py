"""V4 运行骨架与命令行合同。

    python scripts/run_v4.py --mode MODE --run-id ID (--plan | --through Mx | --check Mx | --freeze | --evaluate)
                             [--resume] [--parent-id P] [--data-root D] [--approval F] [--bench-id B]

- 运行目录 artifacts/v4/<mode>/<run_id>/，报告 reports/v4/<mode>/<run_id>/；UPLIFT_V4_HOME 默认仓库根；
- --plan 只输出输入依赖与步骤清单，不读标签、不写任何文件；--check 只读核验；
- 独占锁、同盘原子替换、阶段清单最后写（复用 V3 骨架）；续跑逐项核对配置、源码（含测试、依赖与协议）、环境与数据根；
- 固定随机性、设备与线程；禁用 latest。
退出码：0 成功，2 配置错，3 缺依赖或未实现，4 验收失败，5 待确认。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shlex
import socket  # noqa: F401  - 测试通过 R.socket 构造锁文件
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.v3.errors import (EXIT_ACCEPTANCE, EXIT_CONFIG, EXIT_DEPENDENCY, EXIT_OK, EXIT_WAIT, AcceptanceError, ConfigError,
                           DependencyError, V3Error)
from src.v3.run import (STATUSES, RunLock, StageResult, _resolve, _stage_status, atomic_write_json, atomic_write_text,
                        load_json, peak_rss_bytes, sha256_file, utc_now, verify_stage)
from src.v3.run import environment_fingerprint as v3_environment
from src.v4.config import MODES, STAGES, V4Config, load_config, validate_run_id

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_PATHS = ("src", "scripts", "configs", "tests", "docs/v4", "environment.yml", "pyproject.toml", "requirements.txt")
CHECK_FIELDS = ("check_id", "expected", "actual", "status", "evidence_path", "command", "exit_code", "seed", "elapsed_s",
                "peak_rss", "input_sha", "output_sha")
STAGE_IMPL: dict[str, str] = {"M0": "src.v4.stage_m0:run_m0", "M1": "src.v4.stage_m1:run_m1", "M2": "src.v4.stage_m2:run_m2", "M3": "src.v4.stage_m3:run_m3", "M4": "src.v4.stage_m4:run_m4", "M5": "src.v4.stage_m5:run_m5", "M6": "src.v4.stage_m6:run_m6", "M7": "src.v4.stage_m7:run_m7", "M8": "src.v4.stage_m8:run_m8", "M9": "src.v4.stage_m9:run_m9"}
MODE_IMPL: dict[tuple[str, str], str] = {("bench", "M3"): "src.v4.stage_m8:run_m3_bench"}
FREEZE_IMPL: str | None = "src.v4.stage_m6:run_freeze"
EVALUATE_IMPL: str | None = "src.v4.stage_m6:run_evaluate"
STAGE_DOC = {
    "M0": "保全 V3、建立可复现入口（配置、指纹、环境、锁、权限自检）",
    "M1": "修复审计与隔离数据（访问事件日志、真值封存、数据块与世界生成）",
    "M2": "共用因果评价与成本（交叉拟合、DR、成本表与预算）",
    "M3": "统一分配器与强对照（A0 / uniform / segment / B4 / P1-30 / D1-30）",
    "M4": "多预算训练 MB / MB-Stop / MB-Gap 与梯度验收",
    "M5": "开发选择、先导、资源与冻结准备（candidate_lock / power / resource_plan）",
    "M6": "正式评价与统计裁决（独立进程解封、配对 t、Holm、遗憾界）",
    "M7": "本地动态预算决策（重分配、SQLite 事务、故障回放）",
    "M8": "性能与演示（冷暖时延、缓存、吞吐、离线页面）",
    "M9": "终验、交付与恢复（干净副本回归、报告、清单）",
}

__all__ = ["main", "STAGES", "EXIT_OK", "EXIT_CONFIG", "EXIT_DEPENDENCY", "EXIT_ACCEPTANCE", "EXIT_WAIT"]


# ---------------------------------------------------------------- 指纹与运行时
def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout


def source_fingerprint(root: Path = REPO_ROOT, paths: tuple[str, ...] = CODE_PATHS) -> dict[str, Any]:
    """源码、配置、测试、依赖与公开协议的内容哈希（已跟踪 + 未忽略的未跟踪），另记提交与未提交差异哈希。"""
    root = Path(root)
    try:
        files = sorted(x.decode() for x in _git(root, "ls-files", "-co", "--exclude-standard", "-z", "--", *paths).split(b"\0") if x)
        commit = _git(root, "rev-parse", "HEAD").decode().strip()
        status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *paths)
        diff = _git(root, "diff", "HEAD", "--binary", "--", *paths)
        untracked = sorted(x.decode() for x in _git(root, "ls-files", "-o", "--exclude-standard", "-z", "--", *paths).split(b"\0") if x)
    except (OSError, subprocess.CalledProcessError) as e:
        raise DependencyError(f"无法读取 git 状态以计算源码指纹：{e}") from None
    h = hashlib.sha256()
    for rel in files:
        if (root / rel).is_file():
            h.update(rel.encode() + b"\0" + sha256_file(root / rel).encode() + b"\0")
    d = hashlib.sha256(diff)
    for rel in untracked:
        d.update(b"\0untracked\0" + rel.encode() + b"\0" + (root / rel).read_bytes())
    return {"commit": commit, "dirty": bool(status.strip()), "n_files": len(files), "source_sha256": h.hexdigest(),
            "diff_sha256": d.hexdigest(), "n_untracked": len(untracked), "code_paths": list(paths)}


def apply_runtime(cfg: V4Config) -> dict[str, Any]:
    """固定随机性、设备与线程；返回实际生效的设置。"""
    rt = cfg.raw["runtime"]
    seed = cfg.primary_seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(rt["threads"])
    torch.use_deterministic_algorithms(bool(rt["deterministic"]))
    return {"threads": torch.get_num_threads(), "device": rt["device"], "deterministic": torch.are_deterministic_algorithms_enabled(),
            "seed": seed, "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY")}


def environment_fingerprint(runtime: dict[str, Any]) -> dict[str, Any]:
    env = v3_environment()
    body = {k: v for k, v in env.items() if k != "sha256"} | {"runtime": runtime, "platform_release": platform.release()}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def out_home() -> Path:
    env = os.environ.get("UPLIFT_V4_HOME")
    return Path(env).absolute() if env else REPO_ROOT


def rel_run(mode: str, run_id: str) -> tuple[str, str]:
    return f"artifacts/v4/{mode}/{run_id}", f"reports/v4/{mode}/{run_id}"


# ---------------------------------------------------------------- 上下文
@dataclass
class RunContext:
    cfg: V4Config
    mode: str
    run_id: str
    home: Path
    run_dir: Path
    report_dir: Path
    data_root: Path | None
    argv: list[str]
    identity: dict[str, Any]
    lock: RunLock | None = None
    stage: str | None = None
    approval: Path | None = None
    bench_id: str | None = None
    runtime: dict[str, Any] = field(default_factory=dict)

    @property
    def seed(self) -> int:
        return self.cfg.primary_seed

    @property
    def command(self) -> str:
        return "python scripts/run_v4.py " + shlex.join(self.argv)

    def rel(self, p: Path) -> str:
        return Path(p).resolve().relative_to(self.run_dir.resolve()).as_posix()

    def log(self, msg: str, stage: str | None = None) -> None:
        p = self.run_dir / "logs" / f"{stage or self.stage or 'runner'}.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(f"{utc_now()} {msg}\n")

    def check(self, check_id: str, expected: Any, actual: Any, ok: bool | str, *, t0: float | None = None,
              evidence: Path | None = None, command: str | None = None, exit_code: int = 0, input_sha: str = "",
              output_sha: str = "") -> dict[str, Any]:
        status = ok if isinstance(ok, str) else ("PASS" if ok else "FAIL")
        if status not in STATUSES:
            raise ValueError(f"未知状态 {status}")
        if evidence is not None and not output_sha and Path(evidence).is_file():
            output_sha = sha256_file(evidence)
        txt = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)  # noqa: E731
        row = {"check_id": check_id, "expected": txt(expected), "actual": txt(actual), "status": status,
               "evidence_path": self.rel(evidence) if evidence is not None else "", "command": command or self.command,
               "exit_code": int(exit_code), "seed": self.seed,
               "elapsed_s": round(time.perf_counter() - t0, 4) if t0 is not None else 0.0, "peak_rss": peak_rss_bytes(),
               "input_sha": input_sha, "output_sha": output_sha}
        self.log(f"[{status}] {check_id}: expected={row['expected']} actual={row['actual']}")
        return row


# ---------------------------------------------------------------- 阶段执行（清单最后写）
def _append_progress(ctx: RunContext, stage: str, status: str, res: StageResult | None, next_cmd: str, note: str = "") -> None:
    p = ctx.run_dir / "progress.md"
    if not p.exists():
        atomic_write_text(p, f"# 进度 · v4/{ctx.mode}/{ctx.run_id}\n\n数据标签 {ctx.identity['labels']['data']}，成本标签 "
                             "SIMULATED_COST。本文件只追加，不参与哈希。\n")
    lines = [f"\n## {stage} · {status} · {utc_now()}\n"]
    if res is not None:
        n_pass = sum(c["status"] == "PASS" for c in res.checks)
        lines += [f"- 产出：{', '.join(ctx.rel(o) for o in res.outputs) or '无'}",
                  f"- 门槛与实测：{n_pass}/{len(res.checks)} 项 PASS；{res.summary}".rstrip("；"),
                  f"- 研究状态：{res.research_status or '不适用'}", f"- 失败与修复 / 例外：{'；'.join(res.exceptions) or '无'}",
                  f"- 需判断项：{'；'.join(res.decisions) or '无'}"]
    if note:
        lines.append(f"- 说明：{note}")
    lines.append(f"- 下一步：`{next_cmd}`")
    with p.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def execute_stage(ctx: RunContext, stage: str) -> str:
    ctx.stage = stage
    t0 = time.perf_counter()
    ctx.log(f"=== {stage} 开始 · {ctx.command}")
    res: StageResult = _resolve(MODE_IMPL.get((ctx.mode, stage), STAGE_IMPL[stage]))(ctx)
    status = _stage_status(res.checks)
    acc = ctx.run_dir / "acceptance" / f"{stage}.json"
    atomic_write_json(acc, {"stage": stage, "status": status, "research_status": res.research_status, "run_id": ctx.run_id,
                            "mode": ctx.mode, "data_label": ctx.identity["labels"]["data"], "cost_label": "SIMULATED_COST",
                            "exceptions": res.exceptions, "decisions": res.decisions, "checks": res.checks})
    elapsed = time.perf_counter() - t0
    ctx.log(f"=== {stage} 结束 · {status} · {elapsed:.2f}s")
    log = ctx.run_dir / "logs" / f"{stage}.log"
    outputs = {ctx.rel(p): sha256_file(p) for p in [*res.outputs, acc, log]}
    upstream = {"run.json": sha256_file(ctx.run_dir / "run.json")}
    prev = [s for s in ctx.cfg.stages if STAGES.index(s) < STAGES.index(stage)]
    if prev:
        upstream[prev[-1]] = sha256_file(ctx.run_dir / "manifest" / f"{prev[-1]}.json")
    from src.v4.access import verify_chain
    jc = verify_chain(ctx.run_dir / "access.jsonl")
    if not jc["ok"]:
        raise AcceptanceError(f"访问日志哈希链断裂（第 {jc['broken_at']} 行）")
    atomic_write_json(ctx.run_dir / "manifest" / f"{stage}.json",
                      {"stage": stage, "status": status, "research_status": res.research_status, "finished_utc": utc_now(),
                       "timing": {"elapsed_s": round(elapsed, 3), "peak_rss": peak_rss_bytes()}, "elapsed_s": round(elapsed, 3),
                       "peak_rss": peak_rss_bytes(), "upstream": upstream, "outputs": outputs,
                       "journal": {"n": jc["n"], "head": jc["head"]}})
    nxt = [s for s in ctx.cfg.stages if STAGES.index(s) > STAGES.index(stage)]
    base = f"python scripts/run_v4.py --mode {ctx.mode} --run-id {ctx.run_id} --resume"
    _append_progress(ctx, stage, status, res, f"{base} --through {nxt[0]}" if status == "PASS" and nxt else
                     (f"{base} --through {stage}" if status != "PASS" else f"python scripts/run_v4.py --mode {ctx.mode} "
                      f"--run-id {ctx.run_id} --check {stage}"))
    ctx.stage = None
    return status


# ---------------------------------------------------------------- 身份
IDENTITY_KEYS = (("mode",), ("run_id",), ("labels",), ("config", "file_sha256"), ("config", "canonical_sha256"),
                 ("source", "source_sha256"), ("source", "diff_sha256"), ("source", "commit"), ("environment_sha256",),
                 ("data_root",))


def _get(d: Any, keys: tuple[str, ...]) -> Any:
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def build_identity(cfg: V4Config, run_id: str, data_root: Path | None, argv: list[str], parent: dict | None,
                   env: dict[str, Any]) -> dict[str, Any]:
    run_rel, rep_rel = rel_run(cfg.mode, run_id)
    return {"schema": "upliftopt-v4.0/run", "mode": cfg.mode, "run_id": run_id, "parent": parent, "created_utc": utc_now(),
            "labels": {"data": cfg.data_label, "cost": "SIMULATED_COST"},
            "config": {"dir": _rel_or_abs(cfg.config_dir), "file_sha256": cfg.file_sha256,
                       "canonical_sha256": cfg.canonical_sha256},
            "source": source_fingerprint(REPO_ROOT), "environment_sha256": env["sha256"],
            "data_root": str(data_root) if data_root else None, "paths": {"run_dir": run_rel, "report_dir": rep_rel},
            "command": "python scripts/run_v4.py " + shlex.join(argv)}


def _rel_or_abs(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(Path(p).resolve())


def _find_parent(home: Path, parent_id: str) -> dict[str, Any]:
    hits = [p for p in (home / "artifacts" / "v4" / m / parent_id / "run.json" for m in MODES) if p.is_file()]
    if not hits:
        raise ConfigError(f"父运行 {parent_id} 不存在于 artifacts/v4/*/")
    if len(hits) > 1:
        raise ConfigError(f"父运行 ID {parent_id} 在多个模式下重复")
    return {"run_id": parent_id, "mode": hits[0].parent.parent.name, "run_json_sha256": sha256_file(hits[0])}


def resolve_data_root(arg: str | None, cfg: V4Config) -> Path | None:
    if cfg.synthetic:
        if arg:
            raise ConfigError(f"{cfg.mode} 只用纯合成数据，拒绝真实路径（--data-root）")
        return None
    raw = arg or os.environ.get("UPLIFT_DATA_ROOT")
    if not raw:
        raise DependencyError(f"{cfg.mode} 需要 --data-root 或环境变量 UPLIFT_DATA_ROOT")
    p = Path(raw).expanduser()
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    if not p.is_dir():
        raise DependencyError(f"数据根不存在：{p}")
    return p


# ---------------------------------------------------------------- 计划（只读）
def plan(cfg: V4Config, run_id: str, home: Path) -> dict[str, Any]:
    s = cfg.raw["data"]["semi"]
    inputs: list[dict[str, Any]] = [
        {"kind": "repo", "path": cfg.raw["v3"]["inventory"]}, {"kind": "repo", "path": cfg.raw["v3"]["regression"]},
        {"kind": "repo", "path": cfg.raw["v3"]["baseline"]}, {"kind": "repo", "path": "docs/v4/protocol.md"}]
    if cfg.synthetic:
        inputs.append({"kind": "generated", "what": f"纯合成三臂、五臂各 {cfg.raw['data']['synthetic']['n_rows']} 行"})
    else:
        inputs += [{"kind": "data_root", "path": s["source_file"], "columns": s["columns"], "labels": False},
                   {"kind": "data_root", "path": "processed/hillstrom_{train,model_valid,policy_valid}.parquet",
                    "note": "只读开发分区；禁止旧 Test"}]
    if cfg.mode == "pilot":
        inputs.append({"kind": "upstream", "what": "dev 运行的 candidate_lock.json（--parent-id）"})
    if cfg.mode == "full":
        inputs += [{"kind": "upstream", "what": "pilot 清单（--parent-id）"},
                   {"kind": "approval", "what": "H2 签收文件（--approval，评价时）"},
                   {"kind": "upstream", "what": "同源码 bench 产物（--bench-id，M9 时）"}]
    steps = [{"stage": st, "what": STAGE_DOC[st], "implemented": st in STAGE_IMPL} for st in cfg.stages]
    if cfg.mode == "full":
        steps.insert(1, {"stage": "freeze", "what": "冻结（只接收 pilot 清单）", "implemented": FREEZE_IMPL is not None})
    run_rel, rep_rel = rel_run(cfg.mode, run_id)
    return {"mode": cfg.mode, "run_id": run_id, "run_dir": run_rel, "report_dir": rep_rel, "data_label": cfg.data_label,
            "config_sha256": cfg.canonical_sha256, "steps": steps, "inputs": inputs, "reads_labels": False, "writes": False}


# ---------------------------------------------------------------- 命令行
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_v4.py", description="UpliftOpt V4.0 入口（M0–M9）。退出码：0 成功，2 配置错，"
                                "3 缺依赖或未实现，4 验收失败，5 待确认。")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--run-id", required=True)
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--plan", action="store_true", help="只输出输入依赖与步骤清单（不读标签、不写文件）")
    act.add_argument("--through", choices=STAGES)
    act.add_argument("--check", choices=STAGES, help="只读核验")
    act.add_argument("--freeze", action="store_true")
    act.add_argument("--evaluate", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--parent-id")
    p.add_argument("--data-root")
    p.add_argument("--approval", help="H2 签收文件（只用于 --evaluate）")
    p.add_argument("--bench-id", help="同源码 bench 运行 ID（只用于 full 的 M9）")
    p.add_argument("--config-dir", help="配置目录（默认 configs/v4）")
    return p


def _check_run(home: Path, cfg: V4Config, run_id: str, through: str) -> int:
    run_dir = home / rel_run(cfg.mode, run_id)[0]
    if not (run_dir / "run.json").is_file():
        print(f"[check] 运行不存在：{rel_run(cfg.mode, run_id)[0]}")
        return EXIT_ACCEPTANCE
    from src.v4.access import head_at, verify_chain
    ok = True
    jc = verify_chain(run_dir / "access.jsonl")
    if not jc["ok"]:
        print(f"[check] 访问日志哈希链断裂（第 {jc['broken_at']} 行）")
        ok = False
    for st in [s for s in cfg.stages if STAGES.index(s) <= STAGES.index(through)]:
        status, problems = verify_stage(run_dir, st)
        mp = run_dir / "manifest" / f"{st}.json"
        if mp.is_file() and "journal" in load_json(mp):
            j = load_json(mp)["journal"]
            if head_at(run_dir / "access.jsonl", j["n"]) != j["head"]:
                problems = [*problems, f"{st}: 访问日志前 {j['n']} 行与阶段结束时的链头不符"]
        print(f"[check] {st}: {status}" + (f" · {'；'.join(problems)}" if problems else ""))
        ok &= status == "PASS" and not problems
    print(f"[check] {'PASS' if ok else 'FAIL'}")
    return EXIT_OK if ok else EXIT_ACCEPTANCE


def _dispatch(ns: argparse.Namespace, argv: list[str]) -> int:
    run_id = validate_run_id(ns.run_id)
    parent_id = validate_run_id(ns.parent_id, "parent-id") if ns.parent_id else None
    if parent_id == run_id:
        raise ConfigError("--parent-id 不能等于 --run-id")
    if ns.approval and not ns.evaluate:
        raise ConfigError("--approval 只用于 --evaluate")
    if ns.bench_id and not (ns.through == "M9" and ns.mode == "full"):
        raise ConfigError("--bench-id 只用于 full 的 --through M9")
    if parent_id and ns.resume:
        raise ConfigError("--parent-id 只用于新建运行")
    cfg = load_config(ns.mode, ns.config_dir)
    if ns.through and ns.through not in cfg.stages:
        raise ConfigError(f"{ns.mode} 不含阶段 {ns.through}（允许 {cfg.stages}）")
    if ns.check and ns.check not in cfg.stages:
        raise ConfigError(f"{ns.mode} 不含阶段 {ns.check}")
    home = out_home()
    if ns.plan:
        print(json.dumps(plan(cfg, run_id, home), ensure_ascii=False, indent=2))
        return EXIT_OK
    if ns.check:
        return _check_run(home, cfg, run_id, ns.check)
    data_root = resolve_data_root(ns.data_root, cfg)
    run_rel, rep_rel = rel_run(cfg.mode, run_id)
    run_dir, report_dir = home / run_rel, home / rep_rel
    if not run_dir.resolve().is_relative_to((home / "artifacts" / "v4").resolve()):
        raise ConfigError("运行目录越出 artifacts/v4")
    creating = not (run_dir / "run.json").is_file()
    if ns.resume and creating:
        raise ConfigError(f"没有可续跑的运行：{run_rel}")
    if not ns.resume and not creating:
        raise ConfigError(f"运行 {run_rel} 已存在：续跑加 --resume，变更换新 --run-id 并给 --parent-id")
    if not ns.resume and not (ns.through or ns.freeze):
        raise ConfigError("新建运行只能用 --through 或（full）--freeze")
    parent = _find_parent(home, parent_id) if parent_id else None
    runtime = apply_runtime(cfg)
    env = environment_fingerprint(runtime)
    run_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(run_dir, argv, takeover_stale=ns.resume) as lock:
        current = build_identity(cfg, run_id, data_root, argv, parent, env)
        if ns.resume:
            recorded = load_json(run_dir / "run.json")
            diff = [".".join(k) for k in IDENTITY_KEYS if _get(recorded, k) != _get(current, k)]
            if diff:
                raise AcceptanceError(f"上游身份已变化（{', '.join(diff)}），拒绝续跑；请新建运行并用 --parent-id {run_id}")
            identity = recorded
        else:
            atomic_write_json(run_dir / "run.json", current)
            identity = current
        ctx = RunContext(cfg, cfg.mode, run_id, home, run_dir, report_dir, data_root, argv, identity, lock,
                         approval=Path(ns.approval) if ns.approval else None, bench_id=ns.bench_id, runtime=runtime)
        if lock.took_over:
            ctx.log(f"接管失效运行锁：{lock.took_over}", "runner")
        ctx.log(f"命令：{ctx.command}", "runner")
        if ns.through:
            return _run_through(ctx, ns.through, env)
        impl = FREEZE_IMPL if ns.freeze else EVALUATE_IMPL
        what = "--freeze" if ns.freeze else "--evaluate"
        if impl is None:
            ctx.log(f"{what} 尚未实现（NOT_RUN）", "runner")
            raise DependencyError(f"{what} 尚未实现（NOT_RUN）")
        return int(_resolve(impl)(ctx))


def _run_through(ctx: RunContext, through: str, env: dict[str, Any]) -> int:
    for stage in [s for s in ctx.cfg.stages if STAGES.index(s) <= STAGES.index(through)]:
        status, problems = verify_stage(ctx.run_dir, stage)
        mp = ctx.run_dir / "manifest" / f"{stage}.json"
        if mp.is_file() and "journal" in load_json(mp):
            from src.v4.access import head_at
            j = load_json(mp)["journal"]
            if head_at(ctx.run_dir / "access.jsonl", j["n"]) != j["head"]:
                problems = [*problems, f"{stage}: 访问日志前 {j['n']} 行被改动"]
        if problems:
            ctx.log(f"拒绝：{stage} 证据损坏 · {'；'.join(problems)}", "runner")
            raise AcceptanceError(f"{stage} 证据损坏或上游哈希变化：{'；'.join(problems)}")
        if status == "PASS":
            ctx.log(f"skip {stage}（清单与哈希核验通过）", "runner")
            continue
        if stage not in STAGE_IMPL:
            note = f"{stage} 尚未实现，状态 NOT_RUN；不得用历史诊断填成绩"
            ctx.log(note, "runner")
            _append_progress(ctx, stage, "NOT_RUN", None, f"实现 {stage} 后新建运行并用 --parent-id {ctx.run_id}", note)
            raise DependencyError(note)
        if stage == "M0":
            atomic_write_json(ctx.run_dir / "environment.json", env)
        status = execute_stage(ctx, stage)
        if status != "PASS":
            print(f"[run_v4] {stage} → {status}", file=sys.stderr)
            return {"WAIT_USER": EXIT_WAIT, "BLOCKED": EXIT_DEPENDENCY}.get(status, EXIT_ACCEPTANCE)
        print(f"[run_v4] {stage} → PASS")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        ns = build_parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else EXIT_CONFIG
    try:
        return _dispatch(ns, argv)
    except V3Error as e:
        print(f"[run_v4] {type(e).__name__}: {e}", file=sys.stderr)
        return e.exit_code
