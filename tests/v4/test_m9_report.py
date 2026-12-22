"""V4 M9 · 报告判定文字与修订版：显著为负单独写明；超参不同不得归因；修订只改表述、不碰封存数据。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts.v4_report_revision import revise, same_numbers
from src.v3.errors import AcceptanceError
from src.v4.report import CORE_TABLES, recipe_differs, verdict
from src.v4.run import main
from tests.v4.conftest import run_dir


def _s(ci, p, supported=False, degenerate=False):
    return {"ci": ci, "p_holm": p, "supported": supported, "degenerate": degenerate}


@pytest.mark.parametrize("s,want", [
    (_s([-0.22, -0.07], 0.003), "显著为负"),
    (_s([-0.025, -0.002], 0.052), "校正后不显著（未校正区间在零的下方）"),
    (_s([-0.02, 0.002], 0.09), "证据不足"),
    (_s([17.9, 18.1], 1e-9, supported=True), "支持"),
    (_s([0.0, 0.0], 1.0, degenerate=True), "完全相同"),
])
def test_verdict(s, want):
    assert want in verdict(s, 0.05)


def test_recipe_difference_is_flagged():
    m = {"MB": {"T": 0.2, "alpha": 0.1}, "D1-30": {"T": 0.2, "alpha": 1.0}, "MB-Stop": {"T": 0.2, "alpha": 0.1}}
    assert recipe_differs(m, "MB", "D1-30") == ["alpha"] and recipe_differs(m, "MB", "MB-Stop") == []


def test_revision_from_frozen_aggregates(v4home, tmp_path):
    assert main(["--mode", "smoke", "--run-id", "rv", "--through", "M9"]) == 0
    d = run_dir(v4home, "smoke", "rv")
    base = v4home / "reports" / "v4" / "smoke" / "rv"
    before = {p.relative_to(v4home): p.read_bytes() for r in (d, base) for p in r.rglob("*") if p.is_file()}
    note = tmp_path / "n.md"
    note.write_text("只改表述。")
    out = revise(v4home, "smoke", "rv", "r1", None, note)
    assert before == {p.relative_to(v4home): p.read_bytes() for r in (d, base) for p in r.rglob("*") if p.is_file()}   # 原版与运行目录不变
    txt = (out / "report.md").read_text()
    assert "修订 r1" in txt and "只改表述。" in txt
    assert all((out / "tables" / t).is_file() for t in CORE_TABLES) and (out / "figures" / "budget_value.png").stat().st_size > 5000
    man = json.loads((out / "manifest.json").read_text())
    assert man["access_log_unchanged"] and "primary.csv" in man["tables_equal_to_base"]
    with pytest.raises(AcceptanceError, match="已存在"):
        revise(v4home, "smoke", "rv", "r1", None, note)
    p = out / "tables" / "primary.csv"                                   # 改了数字的“修订”必须被发现
    t = pd.read_csv(p)
    t["mean_per_1000"] += 0.01
    t.to_csv(p, index=False)
    with pytest.raises(AcceptanceError, match="不能改数字"):
        same_numbers(d / "delivery", out)
    c = d / "contrasts.json"
    c.write_text(c.read_text().replace('"R"', '"R" ', 1))
    with pytest.raises(AcceptanceError, match="证据损坏"):
        revise(v4home, "smoke", "rv", "r2", None, note)
