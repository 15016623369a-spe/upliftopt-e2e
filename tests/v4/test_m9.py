"""V4 M9 · smoke 全链到 M9：报告只读聚合、两次重建逐字节一致、交付物不含 ID / 路径；smoke 不递归启动 CI。"""
from __future__ import annotations

import json

from src.v4.run import main
from src.v4.stage_m9 import scan
from tests.v4.conftest import run_dir


def test_smoke_through_m9(v4home):
    assert main(["--mode", "smoke", "--run-id", "m9", "--through", "M9"]) == 0
    d = run_dir(v4home, "smoke", "m9")
    acc = json.loads((d / "acceptance" / "M9.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    rep = v4home / "reports" / "v4" / "smoke" / "m9"
    for f in ("report.md", "negative_results.md", "model_card.md", "interview.md", "manifest.json", "tables/primary.csv"):
        assert (rep / f).is_file(), f
    txt = (rep / "report.md").read_text()
    assert "SYNTHETIC_DO_NOT_REPORT" in txt and "不得报告" in txt
    assert not scan(list(rep.rglob("*.md")) + list(rep.rglob("*.csv")))
    assert json.loads((rep / "manifest.json").read_text())["regression"] == "NOT_RUN"
    assert main(["--mode", "smoke", "--run-id", "m9", "--check", "M9"]) == 0


def test_scan_flags_paths(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("see /Users/someone/file and row_id 3")
    assert len(scan([p])) == 2
