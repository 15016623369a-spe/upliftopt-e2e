"""README 的 V4 数字与正式报告的表格一致；链接都指向仓库内存在的文件。"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "v4" / "full" / "v4f01-r1"


def _section() -> str:
    t = (ROOT / "README.md").read_text(encoding="utf-8")
    return t.split("## V4：", 1)[1].split("\n## ", 1)[0]


def test_readme_numbers_match_report_tables():
    txt = _section()
    p = pd.read_csv(REP / "tables" / "primary.csv").iloc[0]
    rows = [p, *[r for _, r in pd.read_csv(REP / "tables" / "secondary.csv").iterrows()
                 if r.contrast in ("MB − D1-30", "MB-Gap − MB", "MB-Gap − MB-Gap-single")]]
    assert len(rows) == 4
    for r in rows:
        assert f"| {r.mean_per_1000:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] |" in txt, r.contrast
    bv = pd.read_csv(REP / "tables" / "budget_value.csv")
    s = bv[(bv.method == "B4-Neural") & bv.q.isin([8, 22, 40])].share_of_oracle
    assert f"{s.min():.0%}–{s.max():.0%}" in txt


def test_readme_links_exist():
    for link in re.findall(r"\]\(([^)#]+)\)", _section()):
        assert (ROOT / link).exists(), link
