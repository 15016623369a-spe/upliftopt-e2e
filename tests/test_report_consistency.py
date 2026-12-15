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
    M = {"analysis_id": "a" * 16, "reference": {"definition": {"budget_fraction": 0.30}, "value_per_visit": 3.0, "d_net_profit_per_1k": -0.4,
                       "batch_bootstrap": {"ci": [-9.0, 2.0], "ci_per_1k": [-1.1, 0.3]}},
         "family_main_pair": {"positive@10%": {"significant_holm": True, "d_net_profit": 900.0}}}
    t = money_bullet(M)
    assert "不替换" in t and "全员触达总成本的 30%" in t and "10%" not in t and "跨 0" in t and "模拟假设" in t and "每千名候选人" in t
    assert "a" * 16 in t
    g = {"analysis_id": "b" * 16, "primary_budget": 0.30, "primary": {"gap_mean_ci_low": -0.0002, "gap_mean_ci_high": 0.0012, "contrib_in": 0.0010, "contrib_out": -0.00097,
                                             "swap_mass_in": 160000, "common_share_of_b_selected": 0.81, "n": 2_800_000, "total_dr_count": 84,
                                             "gap_mean_in_minus_out": 0.0005}}
    assert "大部分相抵" in gap_bullet(g) and "跨 0" in gap_bullet(g) and "b" * 16 in gap_bullet(g)
    g["primary"]["contrib_out"] = -0.0001
    assert "相抵" not in gap_bullet(g)


def _headline(hajek, dr, scan_sig=(0.1,)):
    from scripts.build_report import headline
    E = {"primary_target": "visit", "visit": {"champion": "x_learner", "bootstrap": {"champion_vs_others": {"qini": {
        "response": {"diff_observed": 0.0112, "p_holm": 0.004}}}}}}
    P = {"primary_result": {"budget_frac": 0.30, "abs": hajek[0], "ci_low": hajek[1], "ci_high": hajek[2]},
         "exploratory_results": [{"budget_frac": b, "significant": b in scan_sig} for b in (0.1, 0.2, 0.3, 0.5)]}
    return headline(E, P, {"primary": {"dr": {"delta": dr[0], "ci_low": dr[1], "ci_high": dr[2]}}})


def test_headline_follows_data_and_never_promotes_exploratory_budget():
    """R08：10% 显著、30% 跨零时，首页仍以 30% 触达人数为主并写明证据不足；方向与判断随数据改变，不写死。"""
    zero, up, down = (0.00005, -0.0002, 0.0003), (0.0009, 0.0005, 0.0013), (-0.0009, -0.0013, -0.0005)
    t = _headline(zero, zero)
    assert t.index("30%") < t.index("10%") and "证据不足以确认" in t and "10% 触达的结果是探索性的" in t and t.count("区间跨 0") == 2
    assert "支持" in _headline(up, up) and "更差" in _headline(down, down)
    assert "不足以确认" in _headline(up, zero)                                  # 两种估计不一致时不升级结论
    assert "10%" not in _headline(zero, zero, scan_sig=())


def test_published_report_separates_both_30_percents_and_keeps_boundaries():
    """R08 端到端：从已提交的全量产物重新生成报告与 README，主次结果、分母与推断范围都在。"""
    import json

    from scripts.build_report import render
    from src.utils.config import ROOT
    P = json.loads((ROOT / "artifacts" / "ab_plan.json").read_text(encoding="utf-8"))
    assert {r["budget_frac"]: r["significant"] for r in P["exploratory_results"]}[0.1]       # 数据确实是“10% 显著、30% 跨零”
    r = P["primary_result"]
    assert r["budget_frac"] == 0.30 and r["ci_low"] < 0 < r["ci_high"]
    out = {p.name: t for p, t in render("full").items()}
    rep, readme = out["causal_uplift_report.md"], out["README.md"]
    for t in (rep, readme):
        lead = next(ln for ln in t.splitlines() if ln.startswith("> 在已观察过的"))
        assert "冻结触达人数比例为 30%" in lead and "证据不足以确认" in lead
        assert "全员触达总成本的 30%" in t and "每千名候选人" in t and "模拟假设" in t
        for phrase in ("错误业务基线", "会被高估", "被高估的幅度", "没有额外信息可挖", "不随重抽样次数改变", "更像样本规模问题"):
            assert phrase not in t, phrase
    for phrase in ("真实偏差方向尚未识别", "不能把差异单独归因于训练规模", "批次级配对 Bootstrap", "固定名单的线性化诊断", "非均匀子抽样",
                   "稀疏 conversion 的方差与选模噪声", "区间跨零不代表两种规则等效"):
        assert phrase in rep, phrase
    assert "<analysis_id>   #" not in rep                                     # 复现命令不再让读者照抄占位符


def test_report_is_written_only_after_everything_rendered(tmp_path, monkeypatch):
    """登记损坏或 README 标记缺失时，报告文件保持原样，不留下新旧混用的结果。"""
    import sys

    import pytest

    import scripts.build_report as br
    from src.policy.accepted import AcceptedError
    (tmp_path / "reports").mkdir()
    rep, readme = tmp_path / "reports" / "causal_uplift_report.md", tmp_path / "README.md"
    rep.write_text("old report", encoding="utf-8")
    readme.write_text("old readme without markers", encoding="utf-8")
    monkeypatch.setattr(br, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_report.py", "--full"])
    monkeypatch.setattr(br, "build", lambda mode: "new report")
    monkeypatch.setattr(br, "readme_block", lambda mode: "block")
    with pytest.raises(SystemExit, match="RESULTS"):
        br.main()

    def broken(mode):
        raise AcceptedError("产物已改变")
    monkeypatch.setattr(br, "readme_block", broken)
    with pytest.raises(AcceptedError):
        br.main()
    assert rep.read_text(encoding="utf-8") == "old report" and readme.read_text(encoding="utf-8") == "old readme without markers"
