"""M0 · V2 基线：旧回归记录完整且通过，V2 冻结产物未被覆盖。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.v3.baseline import REMOVED, hash_protected, parse_pytest_summary, protected_files

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "artifacts" / "v3" / "baseline.json"


@pytest.mark.parametrize("text,expected", [
    ("191 passed in 53.23s", {"passed": 191, "failed": 0, "skipped": 0, "errors": 0}),
    ("3 failed, 10 passed, 2 skipped in 1.0s", {"passed": 10, "failed": 3, "skipped": 2, "errors": 0}),
    ("1 error in 0.1s", {"passed": 0, "failed": 0, "skipped": 0, "errors": 1}),
])
def test_parse_pytest_summary(text, expected):
    got = parse_pytest_summary("....\n" + text + "\n")
    assert {k: got[k] for k in expected} == expected


def test_parse_pytest_summary_requires_summary_line():
    with pytest.raises(ValueError):
        parse_pytest_summary("no summary here")


def test_baseline_record_passes():
    b = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert b["status"] == "PASS"
    assert b["v2_commit"] == "cbefca2757c31061f9e130c189f7063e17d87f61"
    t = b["old_ci"]["pytest"]
    assert t["passed"] > 0 and t["failed"] == 0 and t["errors"] == 0 and t["skipped"] == 0
    for step in ("pytest", "run_all_smoke", "run_analyses_smoke", "check_artifacts_smoke"):
        assert b["old_ci"]["exit_codes"][step] == 0
    assert "/Users/" not in BASELINE.read_text(encoding="utf-8"), "基线不得写入本机绝对路径"


def test_protected_v2_files_unchanged():
    b = json.loads(BASELINE.read_text(encoding="utf-8"))
    files = protected_files(REPO)
    assert "artifacts/splits.json" in files and "artifacts/frozen_policy.json" in files
    assert not any(f.startswith(("artifacts/v3/", "reports/v3/")) for f in files)
    assert hash_protected(REPO, files) == {f: h for f, h in b["protected_v2"].items() if f not in REMOVED}
    assert all(f in b["protected_v2"] and not (REPO / f).exists() for f in REMOVED)
