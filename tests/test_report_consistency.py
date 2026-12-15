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


def test_build_report_never_rebinds_run_mode():
    """回归：曾有循环变量叫 mode，覆盖运行模式后附录 A 与多种子负结果静默消失。"""
    import ast

    from src.utils.config import ROOT
    tree = ast.parse((ROOT / "scripts" / "build_report.py").read_text(encoding="utf-8"))
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ("build", "readme_block")):
        stores = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "mode" and isinstance(n.ctx, ast.Store)]
        assert not stores, f"{fn.name} 第 {stores[0].lineno} 行重新绑定了 mode"


def test_appendix_bullets_do_not_replace_frozen_main_result():
    """T14：附录里有显著格子时，README 仍以冻结预算为主结果，新增条目只说参考对照并注明不替换主结果。"""
    from scripts.build_report import gap_bullet, money_bullet
    P = _plan(0.00004, -0.00024, 0.00032)
    assert "30%" in primary_text(P) and "跨 0" in primary_text(P)
    M = {"reference": {"definition": {"budget_fraction": 0.30}, "value_per_visit": 3.0, "d_net_profit_per_1k": -0.4,
                       "batch_bootstrap": {"ci": [-9.0, 2.0], "ci_per_1k": [-1.1, 0.3]}},
         "family_main_pair": {"positive@10%": {"significant_holm": True, "d_net_profit": 900.0}}}
    t = money_bullet(M)
    assert "不替换" in t and "30%" in t and "10%" not in t and "跨 0" in t and "模拟成本" in t
    g = {"primary_budget": 0.30, "primary": {"gap_mean_ci_low": -0.0002, "gap_mean_ci_high": 0.0012, "contrib_in": 0.0010, "contrib_out": -0.00097,
                                             "swap_mass_in": 160000, "common_share_of_b_selected": 0.81, "n": 2_800_000, "total_dr_count": 84,
                                             "gap_mean_in_minus_out": 0.0005}}
    assert "大部分相抵" in gap_bullet(g) and "跨 0" in gap_bullet(g)
    g["primary"]["contrib_out"] = -0.0001
    assert "相抵" not in gap_bullet(g)
