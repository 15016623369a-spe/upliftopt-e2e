"""已接受分析（09 决策分解、10 同货币预算）的登记：按父运行隔离，报告、校验、接收与发布共用这一个读取入口。

- 当前身份 = mode + run_id + decision_sha256，取自该模式的 frozen_policy.json；
- 每个身份一份登记：analysis/accepted/<run_id>/<decision_sha256>.json（模式由上层目录区分）。换父运行后新登记为空，
  可以先生成基础报告；旧父运行的登记原样保留，切回去仍可核对；
- V2.1 的单一登记 analysis/accepted.json 只作兼容入口：当前身份还没有自己的登记时，读取其中属于当前父运行的条目，
  身份以分析清单为准；首次接受新分析时把这些条目一并写入新登记，旧文件不改写；
- 属于当前父运行的条目若缺文件、哈希不符或身份不一致，直接报错；从不按修改时间挑选，也不跳过父运行检查。
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, NamedTuple

from src.utils.fingerprint import file_sha256, json_sha256
from src.utils.reproducibility import load_json, save_json

ANALYSES = {"policy_gap": "附录 B", "monetary": "附录 C"}            # 可接受的分析名 → 报告中的位置
IDENTITY_KEYS = ("analysis", "mode", "parent_run_id", "decision_sha256", "analysis_config_sha256", "code_sha256", "inputs_sha256")
LEGACY = "accepted.json"


class AcceptedError(RuntimeError):
    """分析身份不符、产物缺失或被改动，或登记与当前父运行冲突。"""


class Identity(NamedTuple):
    mode: str
    run_id: str
    decision_sha256: str


def _read(path: Path) -> dict[str, Any]:
    try:
        return load_json(path)
    except ValueError as exc:
        raise AcceptedError(f"{path.name} 无法解析：{exc}") from exc


def current_identity(art: Path, mode: str | None = None) -> Identity:
    """该产物目录当前冻结策略的身份；给出 mode 时要求一致。"""
    pol = _read(art / "frozen_policy.json")
    if mode is not None and pol.get("mode") != mode:
        raise AcceptedError(f"冻结策略的模式 {pol.get('mode')} ≠ {mode}")
    return Identity(pol["mode"], pol["run_id"], pol["decision_sha256"])


def registry_path(art: Path, ident: Identity) -> Path:
    return art / "analysis" / "accepted" / ident.run_id / f"{ident.decision_sha256}.json"


def validate_analysis(art: Path, ident: Identity, analysis_id: str, name: str | None = None) -> tuple[list[Path], dict[str, Any]]:
    """核对分析名、编号、模式、父运行、决策与每个产物的哈希；返回（文件列表, 分析清单）。"""
    if not re.fullmatch(r"[0-9a-f]{16}", str(analysis_id)):
        raise AcceptedError(f"分析编号 {analysis_id!r} 不是 16 位十六进制")
    d = art / "analysis" / analysis_id
    man = d / "analysis_manifest.json"
    if not man.is_file():
        raise AcceptedError(f"分析 {analysis_id}：缺少 analysis_manifest.json")
    m = _read(man)
    if m.get("analysis") not in ANALYSES or (name is not None and m["analysis"] != name):
        raise AcceptedError(f"分析 {analysis_id}：分析名 {m.get('analysis')!r} 与预期 {name or sorted(ANALYSES)} 不符")
    if (m.get("mode"), m.get("parent_run_id"), m.get("decision_sha256")) != tuple(ident):
        raise AcceptedError(f"分析 {analysis_id}：模式、父运行或决策哈希（{m.get('mode')} / {m.get('parent_run_id')} / "
                            f"{str(m.get('decision_sha256'))[:12]}）与当前 {ident.mode} / {ident.run_id} / {ident.decision_sha256[:12]} 不一致")
    if m.get("analysis_id") != analysis_id or json_sha256({k: m.get(k) for k in IDENTITY_KEYS})[:16] != analysis_id:
        raise AcceptedError(f"分析 {analysis_id}：清单中的身份字段算不出这个编号")
    if not m.get("outputs"):
        raise AcceptedError(f"分析 {analysis_id}：清单没有登记任何产物")
    bad = [n for n, exp in m["outputs"].items()
           if not (d / n).is_file() or (d / n).stat().st_size != exp["bytes"] or file_sha256(d / n) != exp["sha256"]]
    if bad:
        raise AcceptedError(f"分析 {analysis_id}：产物缺失或已改变 {bad}")
    return sorted([man, *(d / n for n in m["outputs"])]), m


def registry_file(art: Path, ident: Identity) -> Path | None:
    """当前身份实际生效的登记文件；两处都没有时返回 None。"""
    for p in (registry_path(art, ident), art / "analysis" / LEGACY):
        if p.is_file():
            return p
    return None


def load_accepted(art: Path, ident: Identity) -> dict[str, str]:
    """当前身份已接受的 {分析名: 编号}，逐项重新校验；没有登记返回空。其他父运行的条目不会混入。"""
    p = registry_file(art, ident)
    if p is None:
        return {}
    reg = _read(p)
    if p.name == LEGACY:
        entries = {k: v["analysis_id"] for k, v in reg.items() if v.get("parent_run_id") == ident.run_id}
    else:
        if (reg.get("mode"), reg.get("parent_run_id"), reg.get("decision_sha256")) != tuple(ident):
            raise AcceptedError(f"登记 {p.name} 的内容与所在路径的身份不一致")
        entries = reg["analyses"]
    errs = []
    for name, aid in entries.items():
        try:
            validate_analysis(art, ident, aid, name)
        except AcceptedError as exc:
            errs.append(str(exc))
    if errs:
        raise AcceptedError("；".join(errs))
    return dict(entries)


def accept(art: Path, ident: Identity, analysis_id: str) -> dict[str, str]:
    """校验候选后写入当前身份的登记（临时文件 + 原子替换）；任何一步失败都不改动现有登记。"""
    _, m = validate_analysis(art, ident, analysis_id)
    entries = load_accepted(art, ident) | {m["analysis"]: analysis_id}
    p = registry_path(art, ident)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".json.tmp-{os.getpid()}")
    save_json({"schema_version": 1, "mode": ident.mode, "parent_run_id": ident.run_id, "decision_sha256": ident.decision_sha256,
               "analyses": entries}, tmp)
    os.replace(tmp, p)
    return entries


def citation_errors(text: str, accepted: dict[str, str]) -> list[str]:
    """报告与登记必须一一对应：已接受的分析要在对应附录的标题里写明编号；没有接受的分析不得出现附录。"""
    heads = {name: next((ln for ln in text.splitlines() if ln.startswith(f"## {app}.")), None) for name, app in ANALYSES.items()}
    errs = []
    for name, app in ANALYSES.items():
        if name in accepted and (heads[name] is None or accepted[name] not in heads[name]):
            errs.append(f"报告没有引用已接受的分析 {name}（{accepted[name]}）")
        if name not in accepted and heads[name] is not None:
            errs.append(f"报告的{app}没有对应的已接受分析（当前父运行尚未接受 {name}）")
    return errs
