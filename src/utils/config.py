"""配置加载、路径管理与运行上下文（smoke / dev / full 三档产物严格隔离）。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.utils.reproducibility import available_memory_gb, save_json, set_seed

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SYNTHETIC_MARKER = "SYNTHETIC_DO_NOT_REPORT"


@dataclass
class RunContext:
    cfg: dict[str, Any]
    mode: str                                   # smoke | dev | full
    artifacts: Path
    processed: Path
    sources: dict[str, str] = field(default_factory=dict)   # {"criteo": "real"|"synthetic", "hillstrom": ...}
    args: dict[str, Any] = field(default_factory=dict)      # 各脚本自定义的命令行参数
    run_id: str | None = None                               # 冻结策略的运行编号（评估阶段由 require_frozen 设置）
    decision_sha256: str | None = None

    @property
    def mcfg(self) -> dict[str, Any]:
        return self.cfg["modes"][self.mode]

    @property
    def seed(self) -> int:
        return int(self.cfg["seed"])

    @property
    def run_meta(self) -> Path:
        return self.artifacts / "run_meta.json"

    @property
    def is_synthetic(self) -> bool:
        return any(v == "synthetic" for v in self.sources.values())

    def save(self, obj: dict[str, Any], name: str) -> Path:
        """落盘指标，强制附带数据来源与模式标记，防止合成或抽样结果冒充正式结果。"""
        meta = {"mode": self.mode, "data_sources": self.sources, "seed": self.seed,
                "target": self.cfg["target"]}
        if self.is_synthetic:
            meta["warning"] = SYNTHETIC_MARKER
        if self.run_id:
            meta |= {"run_id": self.run_id, "decision_sha256": self.decision_sha256}
        path = self.artifacts / name
        save_json({"_meta": meta, **obj}, path)
        return path


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def raw_path(cfg: dict[str, Any], dataset: str) -> Path:
    return RAW_DIR / cfg["data"][dataset]["raw_file"]


def make_context(mode: str, cfg: dict[str, Any] | None = None) -> RunContext:
    """dev / full 只接受 data/raw 下的真实数据；smoke 在缺真实数据时退回带标注的合成夹具。"""
    cfg = cfg or load_config()
    set_seed(int(cfg["seed"]))
    sources: dict[str, str] = {}
    for ds in ("criteo", "hillstrom"):
        if raw_path(cfg, ds).exists():
            sources[ds] = "real"
        elif mode == "smoke":
            sources[ds] = "synthetic"
        else:
            raise FileNotFoundError(f"缺少 {raw_path(cfg, ds)}；{mode} 模式禁止使用合成数据，"
                                    "请按 scripts/download_instructions.md 放置真实数据。")
    if mode == "full":
        free = available_memory_gb()
        if free == free and free < cfg["runtime"]["min_free_memory_gb"]:   # free == free 排除 NaN
            raise MemoryError(f"可用内存 {free:.1f} GB 低于 {cfg['runtime']['min_free_memory_gb']} GB，请改用 --dev")
    sub = Path(".") if mode == "full" else Path(mode)
    ctx = RunContext(cfg, mode, ROOT / "artifacts" / sub, ROOT / "data" / "processed" / sub, sources)
    ctx.artifacts.mkdir(parents=True, exist_ok=True)
    ctx.processed.mkdir(parents=True, exist_ok=True)
    return ctx


def context_from_cli(description: str, add_args=None) -> RunContext:
    """解析 --smoke / --dev / --full；add_args(parser) 可追加脚本自己的参数，解析结果放进 ctx.args。"""
    p = argparse.ArgumentParser(description=description)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", dest="mode", action="store_const", const="smoke", help="5 万行联合分层样本（CI 烟测）")
    g.add_argument("--dev", dest="mode", action="store_const", const="dev", help="100 万行联合分层样本")
    g.add_argument("--full", dest="mode", action="store_const", const="full", help="全量 1398 万行（默认）")
    if add_args is not None:
        add_args(p)
    ns = vars(p.parse_args())
    ctx = make_context(ns.pop("mode") or "full")
    ctx.args = ns
    print(f"[{description}] mode={ctx.mode} sources={ctx.sources}", flush=True)
    return ctx
