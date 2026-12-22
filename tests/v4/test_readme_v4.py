"""README 开头与 V4 一节的数字与报告表格一致；链接与页内锚点都有效。"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "reports" / "v4" / "full"
TXT = (ROOT / "README.md").read_text(encoding="utf-8")
HEAD = TXT.split("## 整体流程", 1)[0]
SEC = TXT.split("## 多种优惠的预算分配（V4）", 1)[1].split("\n## ", 1)[0]


def test_v4_numbers_match_report_tables():
    p = pd.read_csv(V4 / "v4f01-r1" / "tables" / "primary.csv").iloc[0]
    rows = [p, *[r for _, r in pd.read_csv(V4 / "v4f01-r1" / "tables" / "secondary.csv").iterrows()
                 if r.contrast in ("MB − D1-30", "MB-Gap − MB", "MB-Gap − MB-Gap-single")]]
    assert len(rows) == 4
    for r in rows:
        assert f"| {r.mean_per_1000:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] |" in SEC, r.contrast
    bv = pd.read_csv(V4 / "v4f01-r1" / "tables" / "budget_value.csv")
    s = bv[(bv.method == "B4-Neural") & bv.q.isin([8, 22, 40])].share_of_oracle
    assert f"{s.min():.0%}–{s.max():.0%}" in SEC


def test_headline_numbers_have_a_source():
    r = pd.read_csv(V4 / "v4f01-supplement" / "baseline_vs_rules.csv").set_index("rule").loc["segment"]
    assert f"多约 {r.relative:.0%}" in HEAD and r.positive_repeats == r.R == 20 and "20 次独立重复全部更好" in HEAD
    assert f"多 {r.diff_per_1000:.1f} 个事件" in SEC
    bv = pd.read_csv(V4 / "v4f01-r1" / "tables" / "budget_value.csv").set_index(["method", "q"]).gain_per_1000
    assert abs(bv["B4-Neural"][[8, 22, 40]].mean() - r.b4_gain_per_1000) < 1e-3     # 与正式报告同源
    auto = TXT.split("<!-- RESULTS:START -->", 1)[1].split("<!-- RESULTS:END -->", 1)[0]
    assert "Qini 差为 +0.0112（Holm 校正后显著）" in auto and "ΔQini +0.0112" in HEAD
    assert "区间跨 0" in auto and "区间跨 0" in HEAD                                  # 开头同样写明边界
    assert "1,850 份正式名单零超支" in HEAD and "1850 份名单，超支 0" in (V4 / "v4f01-r1" / "report.md").read_text(encoding="utf-8")


def _slug(h: str) -> str:
    return re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")


def test_links_and_anchors():
    heads = {_slug(h) for h in re.findall(r"^#+ (.+)$", TXT, re.M)}
    for link in re.findall(r"\]\(([^)]+)\)", HEAD + SEC):
        if link.startswith("#"):
            assert link[1:] in heads, link
        elif not link.startswith("http"):
            assert (ROOT / link).exists(), link
