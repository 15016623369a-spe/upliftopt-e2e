"""轻量归档：校验并归档已完成的运行，不迁移现有训练目录。

两个标识：parent_run_id = 冻结策略的 run_id（原样沿用）；snapshot_id = 待归档文件的（相对路径, 字节数, SHA256）清单的摘要
（snapshot.json 自身不计入）。快照写入 artifacts/archive/<mode>/<parent_run_id>/<snapshot_id>/，保留 artifacts/ 与 reports/
的相对位置；先复制到同文件系统的临时目录、逐项复核、检查报告里的本地图片，再原子改名发布。

Git 只提交清单（snapshot.json），文件副本只留在生成归档的机器上。因此“目录已存在”不等于“副本存在”：
  - 副本完整：逐项核对大小与 SHA256，不重复复制；
  - 只有清单（例如新克隆）：先确认工作区内容与清单一致，再补齐全部副本，清单原文不改写；
  - 部分缺失、内容改变或元数据冲突：报出路径并失败，保留现场，不覆盖。
全部核对通过后才更新 LATEST_<kind>.json 指针。一份内容只属于一种归档用途（kind）。

用法：
  python scripts/archive_run.py --full --verify-only            # 只校验工作区（清单哈希、冻结策略、报告图片、已接受的分析）
  python scripts/archive_run.py --full --baseline-only          # 归档当前 V2 运行（产物 + 冻结目录 + 报告 + README + 配置）
  python scripts/archive_run.py --full --analysis <analysis_id> # 校验、归档一个新增分析并写入当前父运行的登记
  python scripts/archive_run.py --full --release                # 发布快照：基线文件 + 已接受的 09 与 10（两项都必须存在）
  python scripts/archive_run.py --full --verify-snapshot <id>   # 用快照清单核对当前工作区文件（不检查副本）
  python scripts/archive_run.py --full --verify-copy <id>       # 核对本机归档目录里的实际副本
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

from src.policy.accepted import (ANALYSES, AcceptedError, accept, citation_errors, current_identity, load_accepted,  # noqa: E402
                                 registry_file, validate_analysis)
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


def _same(f: Path, row: dict) -> bool:
    return f.is_file() and f.stat().st_size == row["bytes"] and file_sha256(f) == row["sha256"]


def copy_state(dest: Path, rows: list[dict]) -> tuple[list[str], list[str]]:
    """归档目录里实际副本的（缺失路径, 内容改变路径）；越出归档目录的路径一律视为改变。"""
    missing, changed = [], []
    for r in rows:
        f = dest / r["path"]
        if not f.resolve().is_relative_to(dest.resolve()):
            changed.append(r["path"])
        elif not f.is_file():
            missing.append(r["path"])
        elif not _same(f, r):
            changed.append(r["path"])
    return missing, changed


def metadata_errors(snap: dict, dest: Path, want: dict) -> list[str]:
    """清单自身是否自洽（编号 = 文件清单的摘要 = 目录名、计数一致），以及与期望的模式、父运行、用途等是否冲突。"""
    rows = snap.get("files") or []
    errs = []
    if not rows or snap.get("snapshot_id") != dest.name or json_sha256(rows)[:16] != dest.name:
        errs.append(f"文件清单算不出编号 {dest.name}")
    if snap.get("n_files") != len(rows) or snap.get("bytes") != sum(r["bytes"] for r in rows):
        errs.append("文件数或总字节数与清单不符")
    return errs + [f"{k} 为 {snap.get(k)!r}，期望 {v!r}" for k, v in want.items() if snap.get(k) != v]


def copy_errors(dest: Path, want: dict) -> list[str]:
    """一个归档目录的元数据与全部实际副本；返回错误列表。"""
    try:
        snap = _load(dest / "snapshot.json")
    except (OSError, ValueError) as exc:
        return [f"无法读取 {dest.name}/snapshot.json：{exc}"]
    missing, changed = copy_state(dest, snap.get("files") or [])
    return ([f"快照元数据冲突：{e}" for e in metadata_errors(snap, dest, want)]
            + [f"副本缺失 {p}" for p in missing] + [f"副本已改变 {p}" for p in changed])


def verify_copy(root: Path, mode: str, snapshot_id: str) -> list[str]:
    """核对本机归档目录里的实际副本：元数据、每一项的大小与 SHA256。"""
    hits = list((root / "artifacts" / "archive" / mode).glob(f"*/{snapshot_id}/snapshot.json"))
    if len(hits) != 1:
        return [f"找不到唯一的快照 {snapshot_id}"]
    dest = hits[0].parent
    return copy_errors(dest, {"mode": mode, "parent_run_id": dest.parent.name})


def _build_copy(root: Path, rows: list[dict], tmp: Path, snapshot_json: bytes) -> None:
    """把工作区文件复制到 tmp 并逐项复核；快照内的 Markdown 本地图片必须能打开。"""
    for r in rows:
        out = tmp / r["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / r["path"], out)
        if not _same(out, r):
            raise ArchiveError(f"复制后哈希不一致：{r['path']}")
    for r in rows:
        if r["path"].endswith(".md"):
            img_root = tmp if r["path"].endswith("readme_block_preview.md") else None
            missing = [p for p in report_images(tmp / r["path"], img_root) if not p.is_file()]
            if missing:
                raise ArchiveError(f"{r['path']} 引用的图片未进入快照：{[p.name for p in missing]}")
    (tmp / "snapshot.json").write_bytes(snapshot_json)


def archive(root: Path, mode: str, files: list[Path], kind: str, parent_run_id: str, meta: dict | None = None) -> dict:
    """归档或核对一份快照，全部副本核对通过后才更新指针。返回 snapshot.json 内容。"""
    rows = listing(root, files)
    snapshot_id = json_sha256(rows)[:16]
    base = root / "artifacts" / "archive" / mode / parent_run_id
    dest = base / snapshot_id
    want = {"kind": kind, "mode": mode, "parent_run_id": parent_run_id, **(meta or {})}
    snapshot_json = None
    if dest.exists():
        if not (dest / "snapshot.json").is_file():
            raise ArchiveError(f"{dest} 已存在但没有 snapshot.json，拒绝覆盖")
        raw = (dest / "snapshot.json").read_bytes()
        try:
            snap = json.loads(raw)
        except ValueError as exc:
            raise ArchiveError(f"{dest}/snapshot.json 无法解析，拒绝覆盖：{exc}") from exc
        conflicts = metadata_errors(snap, dest, want)
        if conflicts or snap["files"] != rows:
            raise ArchiveError(f"{dest} 已存在且元数据冲突，拒绝覆盖：{'；'.join(conflicts) or '文件清单不同'}")
        missing, changed = copy_state(dest, rows)
        if changed or 0 < len(missing) < len(rows):
            raise ArchiveError(f"{dest} 的副本已损坏，拒绝覆盖；缺失 {missing}，内容改变 {changed}。恢复方法：把该目录移走备查，"
                               "用 git checkout 取回其中的 snapshot.json（若已提交），再重新运行同一条归档命令")
        if missing:                                         # 只有清单：来源已按同一份清单核对过，补齐全部副本
            snapshot_json = raw
    else:
        snap = {"snapshot_id": snapshot_id, **want, "files": rows, "n_files": len(rows), "bytes": sum(r["bytes"] for r in rows),
                "archived_at_unix": int(time.time()), "git": git_state(root)}
        snapshot_json = json.dumps(snap, ensure_ascii=False, indent=2).encode("utf-8")
    if snapshot_json is not None:
        base.mkdir(parents=True, exist_ok=True)
        tmp, old = base / f".tmp-{snapshot_id}-{os.getpid()}", base / f".old-{snapshot_id}-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            tmp.mkdir()
            _build_copy(root, rows, tmp, snapshot_json)
            if dest.exists():                               # 仅含清单的目录：整体换成完整副本，失败则换回
                os.rename(dest, old)
                try:
                    os.rename(tmp, dest)
                except BaseException:
                    os.rename(old, dest)
                    raise
                shutil.rmtree(old)
            else:
                os.rename(tmp, dest)                        # 同文件系统内原子发布
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    errs = copy_errors(dest, want)
    if errs:
        raise ArchiveError(f"{dest} 副本核验失败：{'；'.join(errs)}")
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


def accept_candidate(root: Path, mode: str, analysis_id: str) -> dict:
    """候选分析：核对身份与产物 → 归档并核对副本 → 写入当前父运行的登记。前一步失败就不进行下一步。"""
    art = art_dir(root, mode)
    ident = current_identity(art, mode)
    load_accepted(art, ident)                               # 当前登记若已损坏，先报错，不用新候选掩盖
    files, m = validate_analysis(art, ident, analysis_id)
    snap = archive(root, mode, files, f"analysis_{m['analysis']}", ident.run_id,
                   {"decision_sha256": ident.decision_sha256, "analysis_id": analysis_id, "analysis": m["analysis"]})
    accept(art, ident, analysis_id)
    return snap


# 正式报告的附录 A 读取 Dev 稳定性结果，发布快照要能独立说明这些数字
DEV_INPUTS = ("robustness.json", "seed_model_comparison.csv", "seed_summary.csv", "robustness_seeds.png")


def release(root: Path, mode: str) -> dict:
    """发布快照：基线文件 + 登记 + 已接受的 09 与 10 + 独立分析配置 +（full）附录 A 依赖的 Dev 结果。"""
    art = art_dir(root, mode)
    ident = current_identity(art, mode)
    acc = load_accepted(art, ident)
    miss = [f"{n}（{app}）" for n, app in ANALYSES.items() if n not in acc]
    if miss:
        raise ArchiveError(f"完整发布需要当前父运行 {ident.run_id} 的 09 与 10 都已接受，缺少 {'、'.join(miss)}")
    errs = citation_errors(report_path(root, mode).read_text(encoding="utf-8"), acc)
    if errs:
        raise ArchiveError("；".join(errs))
    files = set(baseline_files(root, mode)) | {registry_file(art, ident), root / "configs" / "monetary_analysis.yaml"}
    for aid in acc.values():
        files |= set(validate_analysis(art, ident, aid)[0])
    dev = art_dir(root, "dev")
    if mode == "full" and (dev / "robustness.json").is_file():
        files |= {dev / n for n in DEV_INPUTS}
    absent = [str(f.relative_to(root)) for f in files if not f.is_file()]
    if absent:
        raise ArchiveError(f"发布所需文件缺失：{absent}")
    return archive(root, mode, sorted({f.resolve() for f in files}), "release", ident.run_id,
                   {"decision_sha256": ident.decision_sha256, "analyses": acc})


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
    act.add_argument("--verify-copy", metavar="SNAPSHOT_ID")
    a = ap.parse_args()
    mode = a.mode or "full"
    if a.verify_snapshot:
        errs = verify_snapshot(ROOT, mode, a.verify_snapshot)
        ok = f"verified ({mode})：快照 {a.verify_snapshot} 的清单与当前工作区一致（未检查归档副本，需要时用 --verify-copy）"
    elif a.verify_copy:
        errs = verify_copy(ROOT, mode, a.verify_copy)
        ok = f"verified ({mode})：快照 {a.verify_copy} 在本机的副本完整"
    else:
        from scripts.check_artifacts import check
        errs = verify(ROOT, mode) + check(mode, cited=a.analysis is None)       # 接受分析在重建报告之前
        ok = f"verified ({mode})"
    for e in errs:
        print("FAIL:", e)
    if errs:
        sys.exit(1)
    if a.verify_only or a.verify_snapshot or a.verify_copy:
        print(ok)
        return
    try:
        if a.release:
            snap = release(ROOT, mode)
        elif a.baseline_only:
            pol = _load(art_dir(ROOT, mode) / "frozen_policy.json")
            snap = archive(ROOT, mode, baseline_files(ROOT, mode), "baseline", pol["run_id"], {"decision_sha256": pol["decision_sha256"]})
        else:
            snap = accept_candidate(ROOT, mode, a.analysis)
    except (ArchiveError, AcceptedError) as exc:
        print("FAIL:", exc)
        sys.exit(1)
    print(f"snapshot {snap['snapshot_id']} ({snap['n_files']} files, {snap['bytes'] / 1e6:.1f} MB) → "
          f"artifacts/archive/{mode}/{snap['parent_run_id']}/{snap['snapshot_id']}")


if __name__ == "__main__":
    main()
