"""轻量归档（T11、T12）：改一个字节或删掉必要图表即失败且旧快照与指针不变；重复归档幂等；新内容得到新快照；模式不串用。"""
from __future__ import annotations

import json
import shutil

import pytest

from scripts import check_artifacts
from scripts.archive_run import (ArchiveError, accept_candidate, archive, baseline_files, release, verify, verify_copy,
                                 verify_snapshot)
from src.policy.accepted import ANALYSES, AcceptedError, Identity, accept, load_accepted
from src.utils.fingerprint import file_sha256, json_sha256


def _write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _manifest(art, names, mode="full", run="full-abc"):
    fp = {"run_id": run, "decision_sha256": "d" * 64, "fingerprints": {"x": "1"}}
    _write(art / "frozen_policy.json", json.dumps(fp))
    _write(art / "policy" / run / "frozen_policy.json", json.dumps(fp))
    files = {n: {"bytes": (art / n).stat().st_size, "sha256": file_sha256(art / n)} for n in [*names, "frozen_policy.json"]}
    _write(art / "manifest.json", json.dumps(fp | {"mode": mode, "artifacts": files}))


@pytest.fixture()
def repo(tmp_path):
    art = tmp_path / "artifacts"
    _write(art / "policy_value.csv", "a,b\n1,2\n")
    _write(art / "fig.png", "PNG")
    _write(tmp_path / "reports" / "causal_uplift_report.md", "# r\n![f](../artifacts/fig.png)\n")
    _write(tmp_path / "README.md", "![f](artifacts/fig.png)\n")
    _write(tmp_path / "configs" / "config.yaml", "seed: 42\n")
    _manifest(art, ["policy_value.csv", "fig.png"])
    return tmp_path


def _pointer(root):
    return json.loads((root / "artifacts" / "archive" / "full" / "LATEST_baseline.json").read_text())


def test_archive_idempotent_and_new_content_gets_new_snapshot(repo):
    assert verify(repo, "full") == []
    s1 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    s2 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    assert s1["snapshot_id"] == s2["snapshot_id"] and verify_snapshot(repo, "full", s1["snapshot_id"]) == []
    assert "artifacts/policy_value.csv" in {f["path"] for f in s1["files"]}
    _write(repo / "README.md", "new text\n![f](artifacts/fig.png)\n")
    s3 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    assert s3["snapshot_id"] != s1["snapshot_id"] and _pointer(repo)["snapshot_id"] == s3["snapshot_id"]
    old = repo / "artifacts" / "archive" / "full" / "full-abc" / s1["snapshot_id"]
    assert (old / "README.md").read_text() == "![f](artifacts/fig.png)\n"      # 旧快照保留原文
    assert verify_snapshot(repo, "full", s1["snapshot_id"]) == ["已改变 README.md"]


def test_changed_byte_or_missing_figure_fails_and_keeps_pointer(repo):
    s1 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    (repo / "artifacts" / "policy_value.csv").write_text("a,b\n1,3\n")
    assert any("policy_value.csv" in e for e in verify(repo, "full"))
    (repo / "artifacts" / "policy_value.csv").write_text("a,b\n1,2\n")
    (repo / "artifacts" / "fig.png").unlink()
    errs = verify(repo, "full")
    assert any("缺少产物 fig.png" in e for e in errs) and any("图片不存在" in e for e in errs)
    with pytest.raises(ArchiveError, match="图片未进入快照"):                  # 即使绕过校验，归档自身也拒绝并清理临时目录
        archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    d = repo / "artifacts" / "archive" / "full" / "full-abc"
    assert [p.name for p in d.iterdir()] == [s1["snapshot_id"]] and _pointer(repo)["snapshot_id"] == s1["snapshot_id"]


def test_tampered_snapshot_and_mode_mixups_rejected(repo):
    s1 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    sj = repo / "artifacts" / "archive" / "full" / "full-abc" / s1["snapshot_id"] / "snapshot.json"
    t = json.loads(sj.read_text())
    t["files"][0]["bytes"] += 1
    sj.write_text(json.dumps(t))
    with pytest.raises(ArchiveError, match="拒绝覆盖"):
        archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    _manifest(repo / "artifacts", ["policy_value.csv", "fig.png"], mode="dev")
    assert any("模式" in e for e in verify(repo, "full"))
    assert verify(repo, "dev") == ["缺少 manifest.json"]


def _copies(repo, snap):
    """快照目录里除 snapshot.json 外的副本文件。"""
    d = repo / "artifacts" / "archive" / "full" / "full-abc" / snap["snapshot_id"]
    return d, sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name != "snapshot.json")


def test_manifest_only_snapshot_is_completed_not_reported_as_done(repo):
    """R04：Git 只提交清单。目录仅有清单时，重新归档必须从已核对的工作区补齐副本，编号与清单原文不变；完整归档重复发布幂等。"""
    s1 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    d, files = _copies(repo, s1)
    assert files == [r["path"] for r in s1["files"]]
    raw = (d / "snapshot.json").read_bytes()
    for p in d.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        elif p.name != "snapshot.json":
            p.unlink()
    assert _copies(repo, s1)[1] == []
    s2 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    assert s2["snapshot_id"] == s1["snapshot_id"] and _copies(repo, s1)[1] == files
    assert (d / "snapshot.json").read_bytes() == raw                           # 已提交的清单不被改写
    mtimes = {f: (d / f).stat().st_mtime_ns for f in files}
    archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    assert mtimes == {f: (d / f).stat().st_mtime_ns for f in files}            # 副本完整时只核对、不重复复制
    assert sorted(p.name for p in d.parent.iterdir()) == [s1["snapshot_id"]]


@pytest.mark.parametrize("damage", ["delete", "flip_byte"])
def test_damaged_copy_is_refused_located_and_left_in_place(repo, damage):
    """R05：副本缺一份或改一个字节（大小不变）即失败，报出路径，保留现场，成功指针不动。"""
    s1 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    d, _ = _copies(repo, s1)
    ptr = repo / "artifacts" / "archive" / "full" / "LATEST_baseline.json"
    ptr.write_text('{"snapshot_id": "previous-good"}')
    f = d / "artifacts" / "policy_value.csv"
    if damage == "delete":
        f.unlink()
    else:
        f.write_text("a,b\n1,9\n")
    before = _copies(repo, s1)[1]
    with pytest.raises(ArchiveError, match="artifacts/policy_value.csv"):
        archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    assert ptr.read_text() == '{"snapshot_id": "previous-good"}' and _copies(repo, s1)[1] == before
    assert damage == "delete" or f.read_text() == "a,b\n1,9\n"


@pytest.mark.parametrize("state", ["new", "manifest_only"])
def test_interrupted_copy_leaves_no_partial_snapshot(repo, monkeypatch, state):
    """R05：复制中断时只清理本次临时目录；已有清单与成功指针保持原样。"""
    if state == "manifest_only":
        s1 = archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
        d, _ = _copies(repo, s1)
        for p in d.iterdir():
            shutil.rmtree(p) if p.is_dir() else (p.unlink() if p.name != "snapshot.json" else None)
        raw = (d / "snapshot.json").read_bytes()
    base = repo / "artifacts" / "archive" / "full"
    base.mkdir(parents=True, exist_ok=True)
    (base / "LATEST_baseline.json").write_text('{"snapshot_id": "previous-good"}')
    real, calls = shutil.copy2, []

    def flaky(src, dst, *a, **k):
        calls.append(src)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(shutil, "copy2", flaky)
    with pytest.raises(OSError, match="disk full"):
        archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc")
    assert (base / "LATEST_baseline.json").read_text() == '{"snapshot_id": "previous-good"}'
    left = [p.name for p in (base / "full-abc").iterdir()] if (base / "full-abc").exists() else []
    if state == "new":
        assert left == []
    else:
        assert left == [s1["snapshot_id"]] and (d / "snapshot.json").read_bytes() == raw and _copies(repo, s1)[1] == []


def test_same_content_cannot_be_relabelled_as_another_kind(repo):
    """同一内容只能属于一种归档用途；用途或决策哈希与既有清单冲突时拒绝，而不是悄悄更新另一个指针。"""
    archive(repo, "full", baseline_files(repo, "full"), "baseline", "full-abc", {"decision_sha256": "d" * 64})
    for kind, meta in (("release", {"decision_sha256": "d" * 64}), ("baseline", {"decision_sha256": "e" * 64})):
        with pytest.raises(ArchiveError, match="元数据"):
            archive(repo, "full", baseline_files(repo, "full"), kind, "full-abc", meta)
    assert not (repo / "artifacts" / "archive" / "full" / "LATEST_release.json").exists()


# ---------------------------------------------------------------- 已接受分析的登记（R06、R07）

def _freeze(repo, run, dec, mode="full"):
    """切换当前冻结策略（等价于同一目录里换了父运行）。"""
    fp = {"mode": mode, "run_id": run, "decision_sha256": dec, "fingerprints": {"x": "1"}}
    _write(repo / "artifacts" / "frozen_policy.json", json.dumps(fp))
    _write(repo / "artifacts" / "policy" / run / "frozen_policy.json", json.dumps(fp))
    _manifest_for(repo, fp, mode)
    return Identity(mode, run, dec)


def _manifest_for(repo, fp, mode="full"):
    art = repo / "artifacts"
    files = {n: {"bytes": (art / n).stat().st_size, "sha256": file_sha256(art / n)} for n in ("policy_value.csv", "fig.png", "frozen_policy.json")}
    _write(art / "manifest.json", json.dumps(fp | {"mode": mode, "artifacts": files}))


def _analysis(repo, ident, name, content="x\n1\n", **override):
    """写一个身份自洽的分析目录，返回编号。"""
    m = {"analysis": name, "mode": ident.mode, "parent_run_id": ident.run_id, "decision_sha256": ident.decision_sha256,
         "analysis_config_sha256": "c", "code_sha256": content, "inputs_sha256": "i"}
    aid = json_sha256(m)[:16]
    d = repo / "artifacts" / "analysis" / aid
    _write(d / "out.csv", content)
    _write(d / "analysis_manifest.json", json.dumps(m | {"analysis_id": aid, "outputs": {
        "out.csv": {"bytes": len(content), "sha256": file_sha256(d / "out.csv")}}} | override))
    return aid


def _report(repo, acc):
    heads = "".join(f"## {ANALYSES[n]}. 标题（分析 `{i}`）\n" for n, i in acc.items())
    _write(repo / "reports" / "causal_uplift_report.md", "# r\n![f](../artifacts/fig.png)\n" + heads)


def _state(repo):
    """登记、指针与快照的全部内容，用来断言失败不留痕迹。"""
    roots = (repo / "artifacts" / "analysis", repo / "artifacts" / "archive")
    return {p.relative_to(repo).as_posix(): p.read_bytes() for r in roots if r.exists() for p in r.rglob("*")
            if p.is_file() and (p.name.startswith("LATEST_") or "accepted" in p.as_posix() or p.name == "snapshot.json")}


def test_two_parent_runs_keep_separate_registries(repo):
    """R06：同一目录先 A 后 B。B 初始为空、看不到 A 的分析；B 接受自己的两项后可以发布；切回 A 仍可核对。"""
    _write(repo / "configs" / "monetary_analysis.yaml", "schema_version: 1\n")
    art = repo / "artifacts"
    acc = {}
    for run, dec in (("full-a", "a" * 64), ("full-b", "b" * 64)):
        ident = _freeze(repo, run, dec)
        assert load_accepted(art, ident) == {} and check_artifacts.check_analyses(art, "full", "基础报告") == []
        with pytest.raises(ArchiveError, match="缺少 policy_gap"):              # 完整发布要求两项都在
            release(repo, "full")
        for name in ("policy_gap", "monetary"):
            accept_candidate(repo, "full", _analysis(repo, ident, name, f"{run}\n"))
        acc[run] = load_accepted(art, ident)
        assert set(acc[run]) == set(ANALYSES)
        with pytest.raises(ArchiveError, match="没有引用"):                     # 报告还是旧的
            release(repo, "full")
        _report(repo, acc[run])
        s1, s2 = release(repo, "full"), release(repo, "full")
        assert s1["snapshot_id"] == s2["snapshot_id"] and verify_copy(repo, "full", s1["snapshot_id"]) == []
        assert s1["analyses"] == acc[run] and "configs/monetary_analysis.yaml" in {f["path"] for f in s1["files"]}
    assert not set(acc["full-a"].values()) & set(acc["full-b"].values())
    a = _freeze(repo, "full-a", "a" * 64)
    assert load_accepted(art, a) == acc["full-a"]
    assert any("没有引用" in e for e in check_artifacts.check_analyses(art, "full", (repo / "reports" / "causal_uplift_report.md").read_text()))


def test_foreign_or_tampered_candidate_changes_nothing(repo):
    """R07：把 A 的编号交给 B、篡改产物或清单、未知分析名、非法编号，都被拒绝；登记、指针与快照逐字节不变。"""
    a = _freeze(repo, "full-a", "a" * 64)
    foreign = _analysis(repo, a, "monetary", "a\n")
    b = _freeze(repo, "full-b", "b" * 64)
    good = _analysis(repo, b, "monetary", "b\n")
    accept_candidate(repo, "full", good)
    before = _state(repo)
    changed = _analysis(repo, b, "policy_gap", "b1\n")
    (repo / "artifacts" / "analysis" / changed / "out.csv").write_text("b2\n")
    forged = _analysis(repo, b, "policy_gap", "b3\n", code_sha256="other")      # 编号与身份字段对不上
    for bad, why in ((foreign, "不一致"), (changed, "已改变"), (forged, "算不出"), (_analysis(repo, b, "surprise"), "分析名"),
                     ("../../etc", "16 位"), ("0" * 16, "缺少 analysis_manifest")):
        with pytest.raises(AcceptedError, match=why):
            accept_candidate(repo, "full", bad)
        assert _state(repo) == before
    (repo / "artifacts" / "analysis" / good / "out.csv").write_text("z\n")        # 已接受的产物被改：当前父运行直接报错
    with pytest.raises(AcceptedError, match="已改变"):
        load_accepted(repo / "artifacts", b)
    assert any("已改变" in e for e in check_artifacts.check_analyses(repo / "artifacts", "full", "", cited=False))
    assert load_accepted(repo / "artifacts", a) == {}                            # 与其他父运行无关


def test_legacy_registry_is_read_by_identity_and_migrated_without_rewrite(repo):
    """V2.1 的 analysis/accepted.json：只有属于当前父运行的条目生效；首次接受新分析时迁入新登记，旧文件不改写。"""
    art = repo / "artifacts"
    old = _freeze(repo, "full-a", "a" * 64)
    gap, money = _analysis(repo, old, "policy_gap", "g\n"), _analysis(repo, old, "monetary", "m\n")
    legacy = _write(art / "analysis" / "accepted.json", json.dumps(
        {"policy_gap": {"analysis_id": gap, "parent_run_id": "full-a"}, "monetary": {"analysis_id": money, "parent_run_id": "full-a"}}))
    raw = legacy.read_bytes()
    assert load_accepted(art, old) == {"policy_gap": gap, "monetary": money}
    assert load_accepted(art, _freeze(repo, "full-b", "b" * 64)) == {}             # 换父运行：旧条目被隔离而不是阻塞
    _freeze(repo, "full-a", "a" * 64)
    money2 = _analysis(repo, old, "monetary", "m2\n")
    accept_candidate(repo, "full", money2)
    assert load_accepted(art, old) == {"policy_gap": gap, "monetary": money2} and legacy.read_bytes() == raw


def test_accept_step_does_not_require_report_citation_but_release_does(repo):
    """先接受、后重建报告：接受时报告还没有引用新编号；发布与只校验时，附录标题必须与登记一一对应。"""
    art, ident = repo / "artifacts", _freeze(repo, "full-a", "a" * 64)
    aid = _analysis(repo, ident, "policy_gap")
    accept(art, ident, aid)
    chk = check_artifacts.check_analyses
    assert chk(art, "full", "无引用", cited=False) == []
    assert any("没有引用" in e for e in chk(art, "full", f"正文提到 {aid} 但没有附录"))
    assert chk(art, "full", f"## 附录 B. 标题（分析 `{aid}`）") == []
    assert any("没有对应的已接受分析" in e for e in chk(art, "full", f"## 附录 B. 标题（分析 `{aid}`）\n## 附录 C. 残留（分析 `{'0' * 16}`）"))
