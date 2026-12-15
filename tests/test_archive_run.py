"""轻量归档（T11、T12）：改一个字节或删掉必要图表即失败且旧快照与指针不变；重复归档幂等；新内容得到新快照；模式不串用。"""
from __future__ import annotations

import json

import pytest

from scripts.archive_run import (ArchiveError, analysis_files, archive, baseline_files, verify, verify_snapshot)
from src.utils.fingerprint import file_sha256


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


def test_analysis_must_match_parent_and_outputs(repo):
    d = repo / "artifacts" / "analysis" / "a1"
    _write(d / "out.csv", "x\n1\n")
    man = {"analysis_id": "a1", "analysis": "monetary", "mode": "full", "parent_run_id": "full-abc", "decision_sha256": "d" * 64,
           "outputs": {"out.csv": {"bytes": 4, "sha256": file_sha256(d / "out.csv")}}}
    _write(d / "analysis_manifest.json", json.dumps(man))
    files, m = analysis_files(repo, "full", "a1")
    assert len(files) == 2 and m["analysis"] == "monetary"
    (d / "out.csv").write_text("x\n2\n")
    with pytest.raises(ArchiveError, match="已改变"):
        analysis_files(repo, "full", "a1")
    _write(d / "analysis_manifest.json", json.dumps(man | {"parent_run_id": "full-old"}))
    with pytest.raises(ArchiveError, match="父运行"):
        analysis_files(repo, "full", "a1")
    with pytest.raises(ArchiveError):
        analysis_files(repo, "full", "does-not-exist")


def test_accept_step_does_not_require_report_citation_but_release_does(repo, monkeypatch):
    """先接受、后重建报告：接受时报告还没有引用新编号；发布与只校验时必须引用。"""
    from scripts import check_artifacts
    monkeypatch.setattr(check_artifacts, "ROOT", repo)
    art = repo / "artifacts"
    d = _write(art / "analysis" / "a1" / "out.csv", "x\n1\n").parent
    _write(d / "analysis_manifest.json", json.dumps({
        "analysis_id": "a1", "analysis": "policy_gap", "mode": "full", "parent_run_id": "full-abc", "decision_sha256": "d" * 64,
        "outputs": {"out.csv": {"bytes": 4, "sha256": file_sha256(d / "out.csv")}}}))
    _write(art / "analysis" / "accepted.json", json.dumps({"policy_gap": {"analysis_id": "a1", "parent_run_id": "full-abc"}}))
    assert check_artifacts.check_analyses(art, "full", {}, "无引用", cited=False) == []
    assert any("没有引用" in e for e in check_artifacts.check_analyses(art, "full", {}, "无引用"))
    assert check_artifacts.check_analyses(art, "full", {}, "分析 `a1`") == []
    (d / "out.csv").write_text("x\n2\n")                                       # 放宽引用不等于放宽产物哈希
    assert any("已改变" in e for e in check_artifacts.check_analyses(art, "full", {}, "无引用", cited=False))
