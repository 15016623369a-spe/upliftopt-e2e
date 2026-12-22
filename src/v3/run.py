"""V3 运行骨架与命令行合同。

运行目录 artifacts/v3/<dataset>/<mode>/<run_id>/，报告目录 reports/v3/<dataset>/<mode>/<run_id>/。
- run.json 记录运行身份：配置、源码与未提交差异、环境、数据根与父运行的指纹；
- 每阶段写 logs/MX.log、acceptance/MX.json，最后原子提交 manifest/MX.json（输出文件与上游清单的 SHA-256）；
- 续跑逐项核对身份与上游哈希，任何变化都拒绝，须新建带 --parent-id 的运行；
- --check 只读核验已生成证据；写入一律同盘临时文件 + 原子替换；运行锁防并发写。

退出码：0 成功，2 配置错，3 缺依赖（含未实现阶段），4 验收失败或证据损坏，5 等待判断。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib
import importlib.metadata as im
import json
import os
import platform
import resource
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.v3.config import COST_LABEL, DATASETS, MODES, SCHEMA_ID, V3Config, load_config, validate_run_id
from src.v3.errors import (EXIT_ACCEPTANCE, EXIT_CONFIG, EXIT_DEPENDENCY, EXIT_OK, EXIT_WAIT, AcceptanceError,
                           ConfigError, DependencyError, LockHeld, V3Error)

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGES = tuple(f"M{i}" for i in range(8))
STATUSES = ("NOT_RUN", "PASS", "FAIL", "BLOCKED", "WAIT_USER")
CHECK_FIELDS = ("check_id", "expected", "actual", "status", "evidence_path", "command", "exit_code", "seed",
                "elapsed_s", "peak_rss", "input_sha", "output_sha")
CODE_PATHS = ("src", "scripts", "configs", "environment.yml", "pyproject.toml", "requirements.txt")
DEPENDENCIES = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "torch", "PyYAML", "pytest", "psutil")
REQUIRED = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "torch", "PyYAML")

# 阶段实现：按需导入，未登记的阶段视为未实现（NOT_RUN，非零退出）
STAGE_IMPL: dict[str, str] = {"M0": "src.v3.baseline:run_m0", "M1": "src.v3.stage_m1:run_m1", "M2": "src.v3.stage_m2:run_m2", "M3": "src.v3.stage_m3:run_m3", "M4": "src.v3.stage_m4:run_m4", "M5": "src.v3.stage_m5:run_m5", "M6": "src.v3.stage_m6:run_m6", "M7": "src.v3.report:run_m7"}
FREEZE_IMPL: str | None = "src.v3.freeze:run_freeze"
EVALUATE_IMPL: str | None = "src.v3.evaluation:run_evaluate"

__all__ = ["main", "STAGES", "CHECK_FIELDS", "EXIT_OK", "EXIT_CONFIG", "EXIT_DEPENDENCY", "EXIT_ACCEPTANCE", "EXIT_WAIT"]


# ---------------------------------------------------------------- 哈希与原子写入
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _fsync_dir(d: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> str:
    """同目录临时文件写入并 fsync，再 os.replace；失败时原文件不变、不留临时文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    _fsync_dir(path.parent)
    return sha256_bytes(data)


def atomic_write_text(path: Path, text: str) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"))


def dumps_json(obj: Any) -> str:
    """确定性 JSON；非有限浮点数直接报错。"""
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def atomic_write_json(path: Path, obj: Any) -> str:
    return atomic_write_text(path, dumps_json(obj))


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


# ---------------------------------------------------------------- 运行锁
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    """排他运行锁 <run_dir>/.lock。活进程持有时拒绝；失效锁只在 takeover_stale（--resume）时接管并改名留档。"""

    def __init__(self, run_dir: Path, command: list[str], takeover_stale: bool = False):
        self.path = Path(run_dir) / ".lock"
        self.command, self.takeover_stale = command, takeover_stale
        self.took_over: dict | None = None
        self._owned = False

    def _payload(self) -> bytes:
        return json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started_utc": utc_now(),
                           "command": self.command}, ensure_ascii=False).encode("utf-8")

    def _try_create(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as f:
            f.write(self._payload())
            f.flush()
            os.fsync(f.fileno())
        return True

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self._try_create():
            try:
                info = json.loads(self.path.read_text(encoding="utf-8"))
                pid, host = int(info["pid"]), str(info["host"])
            except (ValueError, KeyError, TypeError, OSError):
                raise LockHeld(f"运行锁 {self.path} 损坏，无法判断持有者；人工确认无进程运行后再处理") from None
            if host != socket.gethostname():
                raise LockHeld(f"运行锁由另一台主机持有（pid {pid}），拒绝接管")
            if _pid_alive(pid):
                raise LockHeld(f"运行锁被进程 {pid} 持有，拒绝并发写入")
            if not self.takeover_stale:
                raise LockHeld(f"发现失效运行锁（pid {pid} 已退出）；先查最后成功清单，再用 --resume 接管")
            stale = self.path.with_name(f".lock.stale.{utc_now().replace(':', '')}")
            os.replace(self.path, stale)
            self.took_over = {"pid": pid, "archived_as": stale.name}
            if not self._try_create():
                raise LockHeld("接管失效锁时被其他进程抢先")
        self._owned = True
        return self

    def holder_pid(self) -> int | None:
        try:
            return int(json.loads(self.path.read_text(encoding="utf-8"))["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def __exit__(self, *exc: Any) -> None:
        if self._owned and self.holder_pid() == os.getpid():
            self.path.unlink()
        self._owned = False


# ---------------------------------------------------------------- 指纹
def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def source_fingerprint(root: Path = REPO_ROOT) -> dict[str, Any]:
    """源码指纹：工作区中（已跟踪 + 未忽略的未跟踪）代码文件的内容哈希、提交号与未提交差异哈希。"""
    root = Path(root)
    try:
        files = sorted(x.decode() for x in _git(root, "ls-files", "-co", "--exclude-standard", "-z", "--", *CODE_PATHS)
                       .split(b"\0") if x)
        commit = _git(root, "rev-parse", "HEAD").decode().strip()
        status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
        diff = _git(root, "diff", "HEAD", "--binary", "--", *CODE_PATHS)
        untracked = sorted(x.decode() for x in _git(root, "ls-files", "-o", "--exclude-standard", "-z", "--",
                                                    *CODE_PATHS).split(b"\0") if x)
    except (OSError, subprocess.CalledProcessError) as e:
        raise DependencyError(f"无法读取 git 状态以计算源码指纹：{e}") from None
    h = hashlib.sha256()
    for rel in files:
        p = root / rel
        if p.is_file():
            h.update(rel.encode() + b"\0" + sha256_file(p).encode() + b"\0")
    d = hashlib.sha256(diff)
    for rel in untracked:
        d.update(b"\0untracked\0" + rel.encode() + b"\0" + (root / rel).read_bytes())
    return {"commit": commit, "dirty": bool(status.strip()), "n_files": len(files), "source_sha256": h.hexdigest(),
            "diff_sha256": d.hexdigest(), "n_untracked": len(untracked), "code_paths": list(CODE_PATHS)}


def environment_fingerprint() -> dict[str, Any]:
    """解释器、平台与依赖版本（不含主机名与本机路径）。"""
    pk: dict[str, str | None] = {}
    for name in DEPENDENCIES:
        try:
            pk[name] = im.version(name)
        except im.PackageNotFoundError:
            pk[name] = None
    body = {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "system": platform.system(), "machine": platform.machine(), "packages": pk,
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV")}
    body["sha256"] = sha256_bytes(json.dumps(body, sort_keys=True).encode())
    return body


# ---------------------------------------------------------------- 运行上下文
def out_home() -> Path:
    """V3 输出根：默认仓库根；UPLIFT_V3_HOME 只用于测试与隔离副本。"""
    env = os.environ.get("UPLIFT_V3_HOME")
    return Path(env).absolute() if env else REPO_ROOT


def rel_run(dataset: str, mode: str, run_id: str) -> tuple[str, str]:
    return f"artifacts/v3/{dataset}/{mode}/{run_id}", f"reports/v3/{dataset}/{mode}/{run_id}"


@dataclass
class StageResult:
    checks: list[dict[str, Any]]
    outputs: list[Path] = field(default_factory=list)
    research_status: str | None = None
    summary: str = ""
    exceptions: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)


@dataclass
class RunContext:
    cfg: V3Config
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

    @property
    def dataset(self) -> str:
        return self.cfg.dataset

    @property
    def seed(self) -> int:
        return self.cfg.primary_seed

    @property
    def command(self) -> str:
        return "python scripts/run_v3.py " + shlex.join(self.argv)

    def rel(self, p: Path) -> str:
        return Path(p).resolve().relative_to(self.run_dir.resolve()).as_posix()

    def log(self, msg: str, stage: str | None = None) -> None:
        name = stage or self.stage or "runner"
        p = self.run_dir / "logs" / f"{name}.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(f"{utc_now()} {msg}\n")

    def check(self, check_id: str, expected: Any, actual: Any, ok: bool | str, *, t0: float | None = None,
              evidence: Path | None = None, command: str | None = None, exit_code: int = 0,
              input_sha: str = "", output_sha: str = "") -> dict[str, Any]:
        """一行验收记录。ok 为布尔或显式状态字符串。"""
        status = ok if isinstance(ok, str) else ("PASS" if ok else "FAIL")
        if status not in STATUSES:
            raise ValueError(f"未知状态 {status}")
        if evidence is not None and not output_sha and Path(evidence).is_file():
            output_sha = sha256_file(evidence)
        row = {"check_id": check_id, "expected": _text(expected), "actual": _text(actual), "status": status,
               "evidence_path": self.rel(evidence) if evidence is not None else "",
               "command": command or self.command, "exit_code": int(exit_code), "seed": self.seed,
               "elapsed_s": round(time.perf_counter() - t0, 4) if t0 is not None else 0.0,
               "peak_rss": peak_rss_bytes(), "input_sha": input_sha, "output_sha": output_sha}
        self.log(f"[{status}] {check_id}: expected={row['expected']} actual={row['actual']}")
        return row


def _text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)


def _resolve(spec: str) -> Callable[..., Any]:
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


# ---------------------------------------------------------------- 阶段清单与核验
def verify_stage(run_dir: Path, stage: str) -> tuple[str, list[str]]:
    """返回 (清单状态, 问题列表)。无清单 → NOT_RUN；输出、验收单或上游清单哈希不符 → 问题。"""
    mp = run_dir / "manifest" / f"{stage}.json"
    if not mp.exists():
        return "NOT_RUN", []
    try:
        m = load_json(mp)
        status, outputs, upstream = m["status"], m["outputs"], m["upstream"]
    except (ValueError, KeyError, TypeError):
        return "FAIL", [f"{stage} 阶段清单损坏"]
    problems: list[str] = []
    for rel, sha in outputs.items():
        p = run_dir / rel
        if not p.is_file():
            problems.append(f"{stage}: 输出缺失 {rel}")
        elif sha256_file(p) != sha:
            problems.append(f"{stage}: 输出被改动 {rel}")
    for up, sha in upstream.items():
        p = run_dir / ("run.json" if up == "run.json" else f"manifest/{up}.json")
        if not p.is_file() or sha256_file(p) != sha:
            problems.append(f"{stage}: 上游 {up} 的哈希与清单记录不一致")
    acc_rel = f"acceptance/{stage}.json"
    if acc_rel not in outputs:
        problems.append(f"{stage}: 清单未登记验收单")
    elif not problems:
        acc = load_json(run_dir / acc_rel)
        if acc.get("status") != status:
            problems.append(f"{stage}: 验收单状态与清单不一致")
        for row in acc.get("checks", []):
            if tuple(row) != CHECK_FIELDS or row["status"] not in STATUSES:
                problems.append(f"{stage}: 验收行字段不完整 {row.get('check_id')}")
        if not acc.get("checks"):
            problems.append(f"{stage}: 验收单为空")
    if status not in STATUSES:
        problems.append(f"{stage}: 未知状态 {status}")
    return status, problems


def _stage_status(checks: list[dict[str, Any]]) -> str:
    st = {c["status"] for c in checks}
    if not checks or "FAIL" in st or "NOT_RUN" in st:
        return "FAIL"
    for s in ("BLOCKED", "WAIT_USER"):
        if s in st:
            return s
    return "PASS"


def _append_progress(ctx: RunContext, stage: str, status: str, res: StageResult | None, next_cmd: str,
                     note: str = "") -> None:
    p = ctx.run_dir / "progress.md"
    if not p.exists():
        head = (f"# 进度 · {ctx.dataset}/{ctx.mode}/{ctx.run_id}\n\n数据标签 {ctx.identity['labels']['data']}，"
                f"成本标签 {COST_LABEL}。本文件只追加，不参与哈希。\n")
        atomic_write_text(p, head)
    lines = [f"\n## {stage} · {status} · {utc_now()}\n"]
    if res is not None:
        n_pass = sum(c["status"] == "PASS" for c in res.checks)
        lines += [f"- 产出：{', '.join(ctx.rel(o) for o in res.outputs) or '无'}",
                  f"- 实测与门槛：{n_pass}/{len(res.checks)} 项 PASS；{res.summary or ''}".rstrip("；"),
                  f"- 研究状态：{res.research_status or '不适用'}",
                  f"- 例外：{'；'.join(res.exceptions) or '无'}",
                  f"- 需判断项：{'；'.join(res.decisions) or '无'}"]
    if note:
        lines.append(f"- 说明：{note}")
    lines.append(f"- 下一条命令：`{next_cmd}`")
    with p.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _next_command(ctx: RunContext, stage: str) -> str:
    base = f"python scripts/run_v3.py --dataset {ctx.dataset} --mode {ctx.mode} --run-id {ctx.run_id}"
    i = STAGES.index(stage)
    return f"{base} --resume --through {STAGES[i + 1]}" if i + 1 < len(STAGES) else f"{base} --check M7"


def execute_stage(ctx: RunContext, stage: str) -> str:
    ctx.stage = stage
    t0 = time.perf_counter()
    ctx.log(f"=== {stage} 开始 · {ctx.command}")
    res: StageResult = _resolve(STAGE_IMPL[stage])(ctx)
    status = _stage_status(res.checks)
    acc_path = ctx.run_dir / "acceptance" / f"{stage}.json"
    atomic_write_json(acc_path, {"stage": stage, "status": status, "research_status": res.research_status,
                                 "run_id": ctx.run_id, "dataset": ctx.dataset, "mode": ctx.mode,
                                 "data_label": ctx.identity["labels"]["data"], "cost_label": COST_LABEL,
                                 "exceptions": res.exceptions, "decisions": res.decisions, "checks": res.checks})
    ctx.log(f"=== {stage} 结束 · {status} · {time.perf_counter() - t0:.2f}s")
    log_path = ctx.run_dir / "logs" / f"{stage}.log"
    outputs = {ctx.rel(p): sha256_file(p) for p in [*res.outputs, acc_path, log_path]}
    upstream = {"run.json": sha256_file(ctx.run_dir / "run.json")}
    i = STAGES.index(stage)
    if i > 0:
        upstream[STAGES[i - 1]] = sha256_file(ctx.run_dir / "manifest" / f"{STAGES[i - 1]}.json")
    atomic_write_json(ctx.run_dir / "manifest" / f"{stage}.json",
                      {"stage": stage, "status": status, "research_status": res.research_status,
                       "finished_utc": utc_now(), "elapsed_s": round(time.perf_counter() - t0, 3),
                       "peak_rss": peak_rss_bytes(), "upstream": upstream, "outputs": outputs})
    _append_progress(ctx, stage, status, res, _next_command(ctx, stage) if status == "PASS" else
                     f"python scripts/run_v3.py --dataset {ctx.dataset} --mode {ctx.mode} --run-id {ctx.run_id} "
                     f"--resume --through {stage}")
    ctx.stage = None
    return status


# ---------------------------------------------------------------- 身份
def _config_path_text(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p.resolve())


def build_identity(cfg: V3Config, mode: str, run_id: str, data_root: Path | None, argv: list[str],
                   parent: dict | None) -> dict[str, Any]:
    env = environment_fingerprint()
    run_rel, rep_rel = rel_run(cfg.dataset, mode, run_id)
    return {"schema": SCHEMA_ID, "dataset": cfg.dataset, "mode": mode, "run_id": run_id, "parent": parent,
            "created_utc": utc_now(), "labels": {"data": cfg.data_label(mode), "cost": COST_LABEL},
            "config": {"path": _config_path_text(cfg.path), "file_sha256": cfg.file_sha256,
                       "canonical_sha256": cfg.canonical_sha256},
            "source": source_fingerprint(REPO_ROOT), "environment_sha256": env["sha256"],
            "data_root": str(data_root) if data_root else None,
            "paths": {"run_dir": run_rel, "report_dir": rep_rel},
            "command": "python scripts/run_v3.py " + shlex.join(argv)}


IDENTITY_KEYS = (("dataset",), ("mode",), ("run_id",), ("labels",), ("config", "file_sha256"),
                 ("config", "canonical_sha256"), ("source", "source_sha256"), ("source", "diff_sha256"),
                 ("source", "commit"), ("environment_sha256",), ("data_root",))


def _get(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def identity_diff(recorded: dict, current: dict) -> list[str]:
    return [".".join(k) for k in IDENTITY_KEYS if _get(recorded, k) != _get(current, k)]


def _find_parent(home: Path, dataset: str, parent_id: str) -> dict[str, Any]:
    hits = [home / "artifacts" / "v3" / dataset / m / parent_id / "run.json" for m in MODES]
    hits = [p for p in hits if p.is_file()]
    if not hits:
        raise ConfigError(f"父运行 {parent_id} 不存在于 artifacts/v3/{dataset}/*/")
    if len(hits) > 1:
        raise ConfigError(f"父运行 ID {parent_id} 在多个模式下重复，无法确定")
    return {"run_id": parent_id, "mode": hits[0].parent.parent.name, "run_json_sha256": sha256_file(hits[0])}


def resolve_data_root(arg: str | None, cfg: V3Config, mode: str) -> Path | None:
    if cfg.mode_cfg(mode)["source"] == "synthetic":
        if arg:
            raise ConfigError(f"{mode} 使用合成数据，不依赖真实路径，不接受 --data-root")
        return None
    raw = arg or os.environ.get("UPLIFT_DATA_ROOT")
    if not raw:
        raise DependencyError(f"{mode} 模式需要 --data-root 或环境变量 UPLIFT_DATA_ROOT")
    p = Path(raw).expanduser()
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    if not p.is_dir():
        raise DependencyError(f"数据根不存在：{p}")
    return p


# ---------------------------------------------------------------- 命令行
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_v3.py", description="UpliftOpt-E2E V3.1 运行入口（M0–M7）。退出码：0 成功，"
                                "2 配置错，3 缺依赖或未实现阶段，4 验收失败，5 等待判断。")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--run-id", required=True, help="运行 ID（[A-Za-z0-9_-]，不得为 latest）")
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--through", choices=STAGES, help="顺序运行到指定阶段")
    act.add_argument("--check", choices=STAGES, help="只读核验到指定阶段的已生成证据")
    act.add_argument("--freeze", action="store_true", help="生成冻结包（需 --resume）")
    act.add_argument("--evaluate", action="store_true", help="独立评估（需 --resume）")
    p.add_argument("--resume", action="store_true", help="续跑已有运行：逐项校验身份与上游哈希")
    p.add_argument("--parent-id", help="新建运行时登记父运行（配置、代码或环境变化后必须新建）")
    p.add_argument("--data-root", help="数据根，默认取 UPLIFT_DATA_ROOT；smoke 不接受")
    p.add_argument("--config-dir", help="配置目录（默认 configs/v3），读取其中 <dataset>.yaml")
    return p


def _check_run(home: Path, cfg: V3Config, mode: str, run_id: str, through: str) -> int:
    run_dir = home / "artifacts" / "v3" / cfg.dataset / mode / run_id
    if not (run_dir / "run.json").is_file():
        print(f"[check] 运行不存在：{rel_run(cfg.dataset, mode, run_id)[0]}")
        return EXIT_ACCEPTANCE
    ok = True
    for stage in STAGES[:STAGES.index(through) + 1]:
        status, problems = verify_stage(run_dir, stage)
        print(f"[check] {stage}: {status}" + (f" · {'；'.join(problems)}" if problems else ""))
        ok &= status == "PASS" and not problems
    rec = load_json(run_dir / "run.json")
    if rec.get("config", {}).get("file_sha256") != cfg.file_sha256:
        print("[check] 提示：当前配置文件与运行登记的不同（不影响已生成证据的核验）")
    if (run_dir / ".lock").exists():
        print("[check] 提示：运行锁存在，可能有进程正在写入")
    print(f"[check] {'PASS' if ok else 'FAIL'}")
    return EXIT_OK if ok else EXIT_ACCEPTANCE


def _dispatch(ns: argparse.Namespace, argv: list[str]) -> int:
    run_id = validate_run_id(ns.run_id)
    parent_id = validate_run_id(ns.parent_id, "parent-id") if ns.parent_id else None
    if parent_id == run_id:
        raise ConfigError("--parent-id 不能等于 --run-id")
    if (ns.freeze or ns.evaluate) and not ns.resume:
        raise ConfigError("--freeze / --evaluate 只作用于已有运行，须同时给 --resume")
    if parent_id and ns.resume:
        raise ConfigError("--parent-id 只用于新建运行")
    cfg = load_config(ns.dataset, ns.config_dir)
    cfg.mode_cfg(ns.mode)
    home = out_home()
    if ns.check:
        return _check_run(home, cfg, ns.mode, run_id, ns.check)
    data_root = resolve_data_root(ns.data_root, cfg, ns.mode)
    run_rel, rep_rel = rel_run(cfg.dataset, ns.mode, run_id)
    run_dir, report_dir = home / run_rel, home / rep_rel
    if not run_dir.resolve().is_relative_to((home / "artifacts" / "v3").resolve()):
        raise ConfigError("运行目录越出 artifacts/v3")
    if ns.resume and not (run_dir / "run.json").is_file():
        raise ConfigError(f"没有可续跑的运行：{run_rel}")
    if not ns.resume and run_dir.exists():
        raise ConfigError(f"运行 {run_rel} 已存在：续跑请加 --resume，变更请换新 --run-id 并给 --parent-id")
    parent = _find_parent(home, cfg.dataset, parent_id) if parent_id else None
    run_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(run_dir, argv, takeover_stale=ns.resume) as lock:
        current = build_identity(cfg, ns.mode, run_id, data_root, argv, parent)
        if ns.resume:
            recorded = load_json(run_dir / "run.json")
            diff = identity_diff(recorded, current)
            if diff:
                raise AcceptanceError(f"上游身份已变化（{', '.join(diff)}），拒绝续跑；请新建运行并用 --parent-id "
                                      f"{run_id} 登记父运行")
            identity = recorded
        else:
            atomic_write_json(run_dir / "run.json", current)
            identity = current
        ctx = RunContext(cfg, ns.mode, run_id, home, run_dir, report_dir, data_root, argv, identity, lock)
        if lock.took_over:
            ctx.log(f"接管失效运行锁：{lock.took_over}", "runner")
        ctx.log(f"命令：{ctx.command}", "runner")
        if ns.through:
            return _run_through(ctx, ns.through)
        impl = FREEZE_IMPL if ns.freeze else EVALUATE_IMPL
        what = "--freeze" if ns.freeze else "--evaluate"
        if impl is None:
            ctx.log(f"{what} 尚未实现（NOT_RUN）", "runner")
            raise DependencyError(f"{what} 尚未实现（NOT_RUN）")
        return int(_resolve(impl)(ctx))


def _run_through(ctx: RunContext, through: str) -> int:
    for stage in STAGES[:STAGES.index(through) + 1]:
        status, problems = verify_stage(ctx.run_dir, stage)
        if problems:
            ctx.log(f"拒绝：{stage} 证据损坏 · {'；'.join(problems)}", "runner")
            raise AcceptanceError(f"{stage} 证据损坏或上游哈希变化：{'；'.join(problems)}")
        if status == "PASS":
            ctx.log(f"skip {stage}（清单与哈希核验通过）", "runner")
            continue
        if stage not in STAGE_IMPL:
            note = f"{stage} 尚未实现，状态 NOT_RUN；不得用历史诊断填成绩"
            ctx.log(note, "runner")
            _append_progress(ctx, stage, "NOT_RUN", None, f"实现 {stage} 后：python scripts/run_v3.py --dataset "
                             f"{ctx.dataset} --mode {ctx.mode} --run-id <新ID> --parent-id {ctx.run_id} "
                             f"--through {stage}", note)
            raise DependencyError(note)
        status = execute_stage(ctx, stage)
        if status != "PASS":
            code = {"WAIT_USER": EXIT_WAIT, "BLOCKED": EXIT_DEPENDENCY}.get(status, EXIT_ACCEPTANCE)
            print(f"[run_v3] {stage} → {status}", file=sys.stderr)
            return code
        print(f"[run_v3] {stage} → PASS")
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
        print(f"[run_v3] {type(e).__name__}: {e}", file=sys.stderr)
        return e.exit_code
