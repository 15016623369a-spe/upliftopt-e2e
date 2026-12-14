"""报告只展示冻结预算下的主结果：主预算 30%、扫描最佳 10%、主效果为负时，摘要仍以 30% 为主并写出不确定性。"""
from __future__ import annotations

from scripts.build_report import exploratory_text, primary_text


def _plan(abs_diff: float, lo: float, hi: float) -> dict:
    scan = [{"budget_frac": b, "abs_diff": d, "relative": d / 0.047, "significant": d > 0.0005}
            for b, d in ((0.1, 0.00089), (0.2, 0.0002), (0.3, abs_diff), (0.5, 0.00007))]
    return {"primary_result": {"budget_frac": 0.30, "budget_source": "ab.policy_budget_frac", "abs": abs_diff,
                               "ci_low": lo, "ci_high": hi, "relative": abs_diff / 0.047},
            "exploratory_results": scan}


def test_negative_primary_is_reported_not_replaced():
    P = _plan(-0.0012, -0.0030, -0.0002)
    txt = primary_text(P)
    assert "30%" in txt and "10%" not in txt and "整体为负" in txt and "-0.120 pp" in txt
    ex = exploratory_text(P)
    assert "10%" in ex and "选择偏差" in ex


def test_insignificant_and_positive_primary():
    assert "跨 0" in primary_text(_plan(0.00004, -0.00024, 0.00032))
    assert "不含 0" in primary_text(_plan(0.0009, 0.0005, 0.0013))
    assert exploratory_text({"exploratory_results": []}) == ""
