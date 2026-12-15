"""轻量归档：校验并归档已完成的运行，不迁移现有训练目录。

两个标识：parent_run_id = 冻结策略的 run_id（原样沿用）；snapshot_id = 待归档文件的（相对路径, 字节数, SHA256）清单的摘要
（snapshot.json 自身不计入）。快照写入 artifacts/archive/<mode>/<parent_run_id>/<snapshot_id>/，保留 artifacts/ 与 reports/
的相对位置；先复制到同文件系统的临时目录、逐项复核、检查报告里的本地图片，再原子改名发布。相同内容重复归档幂等，
同一路径出现不同内容直接失败；成功后才更新 LATEST_<kind>.json 指针，失败不动旧快照与指针。

用法：
  python scripts/archive_run.py --full --verify-only            # 只校验（清单哈希、冻结策略、报告图片）
  python scripts/archive_run.py --full --baseline-only          # 归档当前 V2 运行（产物 + 冻结目录 + 报告 + README + 配置）
  python scripts/archive_run.py --full --analysis <analysis_id> # 校验并归档一个新增分析，写入 analysis/accepted.json
  python scripts/archive_run.py --full --release                # 最终发布快照：基线文件 + 已接受的分析
  python scripts/archive_run.py --full --verify-snapshot <id>   # 用快照清单核对当前工作区文件
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.fingerprint import file_sha256, git_state, json_sha256  # noqa: E402


class ArchiveError(RuntimeError):
    """校验失败、内容冲突或归档不完整。"""


def art_dir(root: Path, mode: str) -> Path:
    return root / "artifacts" / ("." if mode == "full" else mode)


def report_path(root: Path, mode: str) -> Path:
    return root / "reports" / "causal_uplift_report.md" if mode == "full" else art_dir(root, mode) / "report_preview.md"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def report_images(report: Path, base: Path | None = None) -> list[Path]:
    """报告中引用的本地图片（默认相对报告所在目录解析；README 预览块按仓库根目录解析）。"""
    out = []
    for target in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", report.read_text(encoding="utf-8")):
        if not re.match(r"^[a-z]+://", target):
            out.append(((base or report.parent) / target).resolve())
    return out


def verify(root: Path, mode: str) -> list[str]:
    """重算清单中每个产物的哈希与字节数，核对清单与冻结策略、冻结目录与报告图片。返回错误列表。"""
    errs: list[str] = []
    ad = art_dir(root, mode)
    mp, fp = ad / "manifest.json", ad / "frozen_policy.json"
    if not mp.exists() or not fp.exists():
        return [f"缺少 {mp.name if not mp.exists() else fp.name}"]
    man, pol = _load(mp), _load(fp)
    for k in ("run_id", "decision_sha256", "fingerprints"):
        if man.get(k) != pol.get(k):
            errs.append(f"manifest 与 frozen_policy 的 {k} 不一致")
    if man.get("mode") != mode:
        errs.append(f"manifest 的模式 {man.get('mode')} ≠ {mode}")
    for name, exp in man["artifacts"].items():
        f = (ad / name).resolve()
        if not f.is_relative_to(ad.resolve()) or not f.is_file():
            errs.append(f"缺少产物 {name}")
        elif f.stat().st_size != exp["bytes"] or file_sha256(f) != exp["sha256"]:
            errs.append(f"产物已改变 {name}")
    if not (ad / "policy" / pol["run_id"] / "frozen_policy.json").exists():
        errs.append(f"缺少冻结目录 policy/{pol['run_id']}")
    rp = report_path(root, mode)
    if not rp.exists():
        errs.append(f"缺少报告 {rp.name}")
    else:
        errs += [f"报告引用的图片不存在 {p.name}" for p in report_images(rp) if not p.is_file()]
    return errs


def baseline_files(root: Path, mode: str) -> list[Path]:
    """V2 运行快照：清单登记的同级产物与清单本身、冻结目录、报告及其图片、README（full）与配置。"""
    ad = art_dir(root, mode)
    man, pol = _load(ad / "manifest.json"), _load(ad / "frozen_policy.json")
    files = {ad / n for n in man["artifacts"]} | {ad / "manifest.json"}
    files |= set((ad / "policy" / pol["run_id"]).glob("*"))
    rp = report_path(root, mode)
    files |= {rp, *report_images(rp), root / "configs" / "config.yaml"}
    if mode == "full":
        files.add(root / "README.md")
    return sorted({f.resolve() for f in files if f.is_file()})


def listing(root: Path, files: list[Path]) -> list[dict]:
    rows = []
    for f in files:
        rel = f.resolve().relative_to(root.resolve()).as_posix()
        if rel.startswith("artifacts/archive/"):
            raise ArchiveError(f"不得把归档目录自身计入快照：{rel}")
        rows.append({"path": rel, "bytes": f.stat().st_size, "sha256": file_sha256(f)})
    return sorted(rows, key=lambda r: r["path"])


def archive(root: Path, mode: str, files: list[Path], kind: str, parent_run_id: str, meta: dict | None = None) -> dict:
    """复制到临时目录 → 逐项复核 → 原子发布 → 更新指针。返回 snapshot.json 内容。"""
    rows = listing(root, files)
    snapshot_id = json_sha256(rows)[:16]
    base = root / "artifacts" / "archive" / mode / parent_run_id
    dest = base / snapshot_id
    if dest.exists():
        old = _load(dest / "snapshot.json")
        if old["files"] != rows:
            raise ArchiveError(f"{dest} 已存在且内容不同，拒绝覆盖")
        _point(root, mode, kind, old)
        return old
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / f".tmp-{snapshot_id}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        for r in rows:
            out = tmp / r["path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / r["path"], out)
            if out.stat().st_size != r["bytes"] or file_sha256(out) != r["sha256"]:
                raise ArchiveError(f"复制后哈希不一致：{r['path']}")
        for r in rows:                                      # 快照内的 Markdown 本地图片必须能打开
            if r["path"].endswith(".md"):
                base = tmp if r["path"].endswith("readme_block_preview.md") else None
                missing = [p for p in report_images(tmp / r["path"], base) if not p.is_file()]
                if missing:
                    raise ArchiveError(f"{r['path']} 引用的图片未进入快照：{[p.name for p in missing]}")
        snap = {"snapshot_id": snapshot_id, "kind": kind, "mode": mode, "parent_run_id": parent_run_id, "files": rows,
                "n_files": len(rows), "bytes": sum(r["bytes"] for r in rows), "archived_at_unix": int(time.time()),
                "git": git_state(root), **(meta or {})}
        (tmp / "snapshot.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        os.rename(tmp, dest)                                # 同文件系统内原子发布
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _point(root, mode, kind, snap)
    return snap


def _point(root: Path, mode: str, kind: str, snap: dict) -> None:
    p = root / "artifacts" / "archive" / mode / f"LATEST_{kind}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"snapshot_id": snap["snapshot_id"], "parent_run_id": snap["parent_run_id"],
                               "path": f"{snap['parent_run_id']}/{snap['snapshot_id']}", "kind": kind},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def verify_snapshot(root: Path, mode: str, snapshot_id: str) -> list[str]:
    """用快照清单核对当前工作区文件（git 检出后可在任何克隆上复核）。"""
    hits = list((root / "artifacts" / "archive" / mode).glob(f"*/{snapshot_id}/snapshot.json"))
    if len(hits) != 1:
        return [f"找不到唯一的快照 {snapshot_id}"]
    errs = []
    for r in _load(hits[0])["files"]:
        f = root / r["path"]
        if not f.is_file():
            errs.append(f"缺少 {r['path']}")
        elif f.stat().st_size != r["bytes"] or file_sha256(f) != r["sha256"]:
            errs.append(f"已改变 {r['path']}")
    return errs


def analysis_files(root: Path, mode: str, analysis_id: str) -> tuple[list[Path], dict]:
    """新增分析目录：按其 analysis_manifest.json 逐项核对，并确认父运行与当前冻结策略一致。"""
    d = art_dir(root, mode) / "analysis" / analysis_id
    am = d / "analysis_manifest.json"
    if not am.exists():
        raise ArchiveError(f"缺少 {am}")
    m = _load(am)
    pol = _load(art_dir(root, mode) / "frozen_policy.json")
    if m["analysis_id"] != analysis_id or m["parent_run_id"] != pol["run_id"] or m["decision_sha256"] != pol["decision_sha256"]:
        raise ArchiveError("分析的父运行或决策哈希与当前冻结策略不一致")
    if m["mode"] != mode:
        raise ArchiveError(f"分析的模式 {m['mode']} ≠ {mode}")
    for name, exp in m["outputs"].items():
        f = d / name
        if not f.is_file() or f.stat().st_size != exp["bytes"] or file_sha256(f) != exp["sha256"]:
            raise ArchiveError(f"分析产物缺失或已改变：{name}")
    return sorted([am, *(d / n for n in m["outputs"])]), m


def accept_analysis(root: Path, mode: str, m: dict) -> None:
    p = art_dir(root, mode) / "analysis" / "accepted.json"
    acc = _load(p) if p.exists() else {}
    acc[m["analysis"]] = {"analysis_id": m["analysis_id"], "parent_run_id": m["parent_run_id"]}
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    for md in ("smoke", "dev", "full"):
        g.add_argument(f"--{md}", dest="mode", action="store_const", const=md)
    act = ap.add_mutually_exclusive_group(required=True)
    act.add_argument("--verify-only", action="store_true")
    act.add_argument("--baseline-only", action="store_true")
    act.add_argument("--release", action="store_true")
    act.add_argument("--analysis", metavar="ANALYSIS_ID")
    act.add_argument("--verify-snapshot", metavar="SNAPSHOT_ID")
    a = ap.parse_args()
    mode = a.mode or "full"
    if a.verify_snapshot:
        errs = verify_snapshot(ROOT, mode, a.verify_snapshot)
    else:
        errs = verify(ROOT, mode)
        from scripts.check_artifacts import check
        errs += check(mode, cited=a.analysis is None)       # 接受分析在重建报告之前
    for e in errs:
        print("FAIL:", e)
    if errs:
        sys.exit(1)
    if a.verify_only or a.verify_snapshot:
        print(f"verified ({mode})")
        return
    pol = _load(art_dir(ROOT, mode) / "frozen_policy.json")
    if a.release:
        acc = art_dir(ROOT, mode) / "analysis" / "accepted.json"
        files, ids = set(baseline_files(ROOT, mode)), {}
        for name, v in (_load(acc) if acc.exists() else {}).items():
            files |= {f.resolve() for f in analysis_files(ROOT, mode, v["analysis_id"])[0]}
            ids[name] = v["analysis_id"]
        if acc.exists():
            files.add(acc.resolve())
        snap = archive(ROOT, mode, sorted(files), "release", pol["run_id"], {"decision_sha256": pol["decision_sha256"], "analyses": ids})
    elif a.baseline_only:
        snap = archive(ROOT, mode, baseline_files(ROOT, mode), "baseline", pol["run_id"],
                       {"decision_sha256": pol["decision_sha256"]})
    else:
        files, m = analysis_files(ROOT, mode, a.analysis)
        snap = archive(ROOT, mode, files, f"analysis_{m['analysis']}", pol["run_id"],
                       {"decision_sha256": pol["decision_sha256"], "analysis_id": m["analysis_id"], "analysis": m["analysis"]})
        accept_analysis(ROOT, mode, m)
    print(f"snapshot {snap['snapshot_id']} ({snap['n_files']} files, {snap['bytes'] / 1e6:.1f} MB) → "
          f"artifacts/archive/{mode}/{snap['parent_run_id']}/{snap['snapshot_id']}")


if __name__ == "__main__":
    main()
