"""由 artifacts/*.json 生成复盘报告：所有数字都从产物读取，定性结论（显著与否、排名）也由数据计算得出。

用法：python scripts/build_report.py [--smoke | --dev | --full]
  --full  → reports/causal_uplift_report.md（正式报告，拒绝合成数据）
  其他    → artifacts/<mode>/report_preview.md（预览）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.policy.accepted import current_identity, load_accepted  # noqa: E402
from src.utils.config import SYNTHETIC_MARKER, load_config  # noqa: E402
from src.utils.reproducibility import load_json  # noqa: E402

LBL = {"response": "Response 模型", "s_learner": "S-Learner", "t_learner": "T-Learner", "x_learner": "X-Learner",
       "dr_learner": "DR-Learner", "ipw_to": "IPW-TO", "causal_forest": "Causal Forest", "dragonnet": "DragonNet",
       "random": "Random"}
ALPHA = 0.05
TEST_SEEN = ("这份 Test 在 V1（提交 `b4f8a60`）中已经被看过：V1 的摘要预算、Hillstrom 随机基线臂与 CUPAC 协变量都曾在它上面挑选。"
             "V2 的冻结流程保证本次所有决策都没有读取 Test，但同一份 Test 只能验证代码隔离与结果可重复，"
             "不能当作从未被探索过的确认性证据；确认性结论需要新的数据或预先设计的线上实验。")
TEST_SEEN_SHORT = "这份 Test 在 V1 中已被看过，本次结果只说明隔离后能复现，确认性结论需要新数据或预先设计的线上实验。"
CRITEO_PAGE = "https://ailab.criteo.com/criteo-uplift-prediction-dataset/"
CRITEO_CARD = "https://huggingface.co/datasets/criteo/criteo-uplift"


def pct(x: float | None, d: int = 2) -> str:
    return "—" if x is None else f"{x * 100:.{d}f}%"


def pp(x: float | None, d: int = 2) -> str:
    return "—" if x is None else f"{x * 100:.{d}f} pp"           # None：小样本下某层某臂为空，估计不可得


def num(x: float | None, d: int = 4) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def intc(x: float) -> str:
    return f"{x:,.0f}"


def ci(lo: float, hi: float, f=num) -> str:
    return f"[{f(lo)}, {f(hi)}]"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pholm(v: dict) -> str:
    """Holm 校正后的 p 值；原始 p 已到重抽样下限 2/(B+1) 时写成“≤”，因为真实值可能更小。"""
    at_floor = "n_boot" in v and v["p_value"] <= 2 / (v["n_boot"] + 1) + 1e-12
    return ("≤ " if at_floor else "") + pval(v["p_holm"])


def pct_small(x: float) -> str:
    """极小的比例用科学计数法显示，避免 0.000%。"""
    return f"{x * 100:.1e}%" if 0 < abs(x) < 1e-5 else pct(x, 3)


def sig(p: float) -> str:
    return "显著" if p < ALPHA else "不显著"


def pd_frame(rows: list[dict]):
    import pandas as pd
    return pd.DataFrame(rows)


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def primary_text(P: dict) -> str:
    """冻结预算下的主结果（允许为负、接近零或区间跨零），从不用扫描中的最大值替换。"""
    r = P["primary_result"]
    ci_txt = ci(r["ci_low"] * 100, r["ci_high"] * 100, lambda v: f"{v:+.3f}")
    if r["ci_low"] > 0:
        verdict = "区间不含 0，离线证据支持提升"
    elif r["ci_high"] < 0:
        verdict = "区间整体为负，离线证据显示冻结策略更差"
    else:
        verdict = "区间跨 0，证据不足以确认提升"
    return (f"按冻结的 {r['budget_frac']:.0%} 触达预算（{r['budget_source']}），冠军策略与响应模型策略的全体访问率差为 "
            f"{r['abs'] * 100:+.3f} pp（95% CI {ci_txt} pp，相对 {r['relative'] * 100:+.2f}%），{verdict}")


def headline(E: dict, P: dict, PE: dict | None) -> str:
    """首页主结论：排序差异、冻结人数预算下 Hájek 与 DR 的策略差、证据判断与探索性线索；方向与是否跨零全部由数据决定。"""
    ev = E[E["primary_target"]]
    champ = ev["champion"]
    v = ev["bootstrap"]["champion_vs_others"]["qini"].get("response")
    out = (f"在已观察过的 Criteo 测试样本中，{LBL[champ]} 相对 Response 的 Qini 差为 {v['diff_observed']:+.4f}"
           f"（Holm 校正后{sig(v['p_holm'])}）。" if v else "")
    r = P["primary_result"]
    est = [("Hájek", r["abs"], r["ci_low"], r["ci_high"])]
    if PE:
        d = PE["primary"]["dr"]
        est.append(("DR", d["delta"], d["ci_low"], d["ci_high"]))
    out += f"冻结触达人数比例为 {r['budget_frac']:.0%} 时，两种策略的全体访问率差" + "；".join(
        f"{'经 ' if i == 0 else ''}{n} 估计为 {x * 100:+.4f} 个百分点，95% 置信区间 {ci(lo * 100, hi * 100, lambda z: f'{z:+.4f}')}，{cover_txt(lo, hi)}"
        for i, (n, x, lo, hi) in enumerate(est)) + "。"
    if all(lo > 0 for _, _, lo, _ in est):
        out += "离线证据支持该预算下的策略提升，但仍是回顾性估计，需要独立样本复验。"
    elif all(hi < 0 for *_, hi in est):
        out += "离线证据显示冻结策略在该预算下更差。"
    else:
        out += "当前证据不足以确认该预算下的策略提升。"
    s = [f"{q['budget_frac']:.0%}" for q in P.get("exploratory_results") or [] if q["significant"]]
    return out + (f"{'、'.join(s)} 触达的结果是探索性的，需要独立样本复验。" if s else "")


def exploratory_text(P: dict) -> str:
    """探索性扫描中相对差最大的预算：只作复验线索，明确标注选最大值带来的赢家诅咒。"""
    scan = P.get("exploratory_results") or []
    if not scan:
        return ""
    best = max(scan, key=lambda r: r["relative"])
    return (f"探索性扫描（{'、'.join(f'{r['budget_frac']:.0%}' for r in scan)}）中相对差最大的是 {best['budget_frac']:.0%} 预算"
            f"（{best['abs_diff'] * 100:+.3f} pp，相对 {best['relative'] * 100:+.2f}%，{'CI 不含 0' if best['significant'] else 'CI 含 0'}）；"
            "它是在 Test 上从多个预算里挑出的最大值，幅度存在选择偏差，只能作为冻结策略后独立复验的候选")


def bench_text(path: Path) -> str:
    if not path.exists():
        return "。"
    b = load_json(path)
    d, q = b["runs"][0], b["runs"][1]
    ratio = b["slowdown_default_vs_passive"]
    head = (f"（`engineering_benchmark.json`：{intc(d['rows'])} 行真实数据、系统 1 分钟负载 {d['loadavg_1m_before']:.0f}–{q['loadavg_1m_before']:.0f}，"
            f"默认 {d['fit_seconds']:.1f} 秒 vs PASSIVE {q['fit_seconds']:.1f} 秒，比值 {ratio:.2f}）")
    if ratio < 1.5:
        return (head + "。开发中曾在合成数据上观察到默认设置下因果森林明显变慢，但这个受控基准没有复现，"
                "因此它只是一个无代价的防护（PASSIVE 下拟合没有变慢），不作为结论。")
    return head + "。"


def accepted_analyses(art: Path) -> dict[str, Path]:
    """当前父运行已接受的分析 → 目录。登记按父运行隔离并逐项重新校验；没有登记时为空，只生成基础报告。"""
    ident = current_identity(art)
    return {name: art / "analysis" / aid for name, aid in load_accepted(art, ident).items()}


def cover_txt(lo: float, hi: float) -> str:
    return "区间不含 0（为正）" if lo > 0 else "区间不含 0（为负）" if hi < 0 else "区间跨 0"


def aid_txt(S: dict) -> str:
    return f"（分析 `{S['analysis_id']}`）"


def gap_bullet(G: dict) -> str:
    """README：分歧分解一句话（冻结预算），不替换主结果。"""
    g = G["primary"]
    near = g["gap_mean_ci_low"] <= 0 <= g["gap_mean_ci_high"]
    gi, go = g["contrib_in"], -g["contrib_out"]
    offset = "两者接近、大部分相抵，" if max(abs(gi), abs(go)) > 0 and abs(gi - go) < 0.25 * max(abs(gi), abs(go)) else ""
    return (f"- **排序优势为什么没有体现为可确认的收益**{aid_txt(G)}：冻结的 {G['primary_budget']:.0%} 触达人数预算下，两种策略各自换掉约 {g['swap_mass_in'] / 1e4:.1f} 万人（选中名单重合 {pct(g['common_share_of_b_selected'], 1)}）。"
            f"换入人群的估计增益约 {intc(g['contrib_in'] * g['n'])} 次访问，放弃人群原本约 {intc(-g['contrib_out'] * g['n'])} 次，{offset}"
            f"净 {g['total_dr_count']:+,.0f} 次，人均增益差 {g['gap_mean_in_minus_out'] * 100:+.3f} pp（95% CI {ci(g['gap_mean_ci_low'] * 100, g['gap_mean_ci_high'] * 100, lambda v: f'{v:+.3f}')}，{'跨 0' if near else '不含 0'}）。")


def money_bullet(M: dict) -> str:
    """README：同货币预算参考对照一句话；即使附录里有显著格子，也只报告预先写定的参考对照，不替换主结果。"""
    r = M["reference"]
    b = r["batch_bootstrap"]
    return (f"- **同一资金上限的回顾性对照**{aid_txt(M)}：成本与单位访问价值都是模拟假设（V = {r['value_per_visit']:g} / 次访问）。预先写定的参考对照是独立随机成本、"
            f"资金上限为全员触达总成本的 {r['definition']['budget_fraction']:.0%}（不是触达人数比例），按 增益/成本 与按 响应/成本 选人的离线净收益差为每千名候选人 {r['d_net_profit_per_1k']:+.2f}"
            f"（批次级配对 Bootstrap 95% CI {ci(*b['ci_per_1k'], lambda v: f'{v:+.2f}')}，{cover_txt(*b['ci'])}）。它不替换上面的冻结主结果。")


def v21_appendix(art: Path, imgp: str) -> str:
    """附录 B / C：决策分歧分解与同货币预算实验。"""
    import pandas as pd
    acc = accepted_analyses(art)
    out: list[str] = []
    w = out.append
    GN = {"common": "共同选中", "switch_in": "B 新增", "switch_out": "B 放弃", "neither": "共同未选"}
    if "policy_gap" in acc:
        d = acc["policy_gap"]
        G, T = load_json(d / "policy_gap_summary.json"), pd.read_csv(d / "policy_gap.csv")
        g, n = G["primary"], G["primary"]["n"]
        A, Bm = LBL.get(G["policy_a"], G["policy_a"]), LBL.get(G["policy_b"], G["policy_b"])
        w(f"## 附录 B. 排序优势为什么没有体现为可确认的策略收益（`09_policy_gap.py`，分析 `{G['analysis_id']}`）\n")
        w(f"Qini 汇总所有投放深度的排序表现，并不保证在某一个切点上有收益。这里把同人数策略的配对 DR 差拆成两部分：{Bm}（B）比 {A}（A）多选的人带来的增益，"
          "减去 B 放弃的人原本的增益；共同选中与共同未选的人在差值中相消。并列得分按比例分摊，一个“用户当量”是概率质量 1。"
          f"每一档都与 `dr_pair` 和 `policy_value.csv` 对账到舍入误差。区间为重算切点的 {intc(G['n_boot'])} 次配对 Bootstrap。这份 Test 在 V1 已被看过，本附录是回顾性解释。\n")
        rows = []
        for r in T.to_dict("records"):
            star = " ★" if r["role"] == "primary" else ""
            f = lambda k, sg=1: f"{sg * r[k] * n:,.0f} {ci(*sorted((sg * r[k + '_ci_low'] * n, sg * r[k + '_ci_high'] * n)), lambda v: f'{v:,.0f}')}"  # noqa: B023,E731
            rows.append([f"{r['budget_frac']:.0%}{star}", intc(r["swap_mass_in"]), pct(r["common_share_of_b_selected"], 1), f("contrib_in"), f("contrib_out", -1),
                         f"{r['total_dr_count']:+,.0f} {ci(r['total_ci_low'] * n, r['total_ci_high'] * n, lambda v: f'{v:+,.0f}')}",
                         f"{r['gap_mean_in_minus_out'] * 100:+.3f} {ci(r['gap_mean_ci_low'] * 100, r['gap_mean_ci_high'] * 100, lambda v: f'{v:+.3f}')}"])
        w(table(["人数预算", "每侧交换的用户当量", "共同选中占比", "换入增益（访问数）[95% CI]", "换出机会成本（访问数）[95% CI]", "净差（访问数）[95% CI]",
                 "换入 − 换出 人均增益差（pp）[95% CI]"], rows))
        w(f"\n★ 为冻结预算。冻结预算下四组用户的构成（分母为全体 {intc(n)} 人）：\n")
        w(table(["组别", "概率质量占比", "非零权重行数", "处理 / 对照行数", "对照臂有效样本量", "平均响应得分", "平均预测增益", "平均 DR 增益 ± SE（pp）"],
                [[GN[q["group"]], pct(q["mass_share"], 2), intc(q["n_nonzero"]), f"{intc(q['n_treated'])} / {intc(q['n_control'])}", intc(q["ess_control_ipw"]),
                  num(q["response_score_mean"]), f"{q['uplift_pred_mean'] * 100:+.3f} pp",
                  "不可估计" if q["psi_mean"] is None else f"{q['psi_mean'] * 100:+.3f} ± {q['psi_mean_se'] * 100:.3f}"] for q in G["groups_primary"]]))
        by = {q["group"]: q for q in G["groups_primary"]}
        pred_gap, dr_gap = by["switch_in"]["uplift_pred_mean"] - by["switch_out"]["uplift_pred_mean"], g["gap_mean_in_minus_out"]
        w(f"\n冻结预算下两种策略确实换掉了一批人（每侧 {intc(g['swap_mass_in'])} 个用户当量，占各自选中名单的 {pct(1 - g['common_share_of_b_selected'], 1)}），并非因为名单相同才没有差异。"
          f"冠军模型预测换入人群的增益比换出人群高 {pred_gap * 100:.3f} pp；DR 估计的差为 {dr_gap * 100:+.3f} pp"
          f"（95% CI {ci(g['gap_mean_ci_low'] * 100, g['gap_mean_ci_high'] * 100, lambda v: f'{v:+.3f}')}，{cover_txt(g['gap_mean_ci_low'], g['gap_mean_ci_high'])}）："
          + (f"在 {G['primary_budget']:.0%} 这一深度，数据不足以确认模型预测的边际差异" + ("，点估计也明显小于模型预测。" if dr_gap < 0.5 * pred_gap else "。")
             if g["gap_mean_ci_low"] <= 0 else f"在 {G['primary_budget']:.0%} 这一深度，数据支持换入人群的平均增益更高。"))
        oth = [r for r in T.to_dict("records") if r["role"] != "primary"]
        sig_b = [f"{r['budget_frac']:.0%}" for r in oth if r["total_ci_low"] > 0 or r["total_ci_high"] < 0]
        w((f"探索性的 {'、'.join(sig_b)} 预算下净差的区间不含 0，排序优势集中在名单头部；" if sig_b else "其余预算下净差的区间也都跨 0；")
          + "这些档位是在看过 Test 之后比较的，只能作为独立复验的线索。组内均值是观察平均，不是每个用户的真实反事实；区间跨 0 也不等于两种策略等效。")
        if g.get("warnings") and isinstance(g["warnings"], str):
            w(f"支持度警告：{g['warnings']}。")
        w(f"\n![gap]({imgp}analysis/{d.name}/policy_gap.png)\n\n![switch]({imgp}analysis/{d.name}/switch_contribution.png)\n")
    if "monetary" in acc:
        d = acc["monetary"]
        M, PT, CD, VS = load_json(d / "monetary_summary.json"), pd.read_csv(d / "monetary_pairs.csv"), pd.read_csv(d / "cost_diagnostics.csv"), pd.read_csv(d / "value_sensitivity.csv")
        PO = pd.read_csv(d / "monetary_policy.csv")
        r = M["reference"]
        b, n, V = r["batch_bootstrap"], r["n_users"], r["value_per_visit"]
        bf = r["definition"]["budget_fraction"]
        SN = {"fixed": "固定成本", "independent": "独立随机成本", "positive": "与响应正相关（V2 假设）", "negative": "与响应负相关"}
        k1 = lambda v: f"{v / n * 1000:+.2f}"                # noqa: E731
        w(f"## 附录 C. 同一资金上限下的比较（`10_monetary_budget.py`，分析 `{M['analysis_id']}`）\n")
        w("问题：花同样多的钱，按预测增益选人是否比按预测响应选人带来更高的离线估计净收益，差异有多少来自成本假设和分配规则？"
          "四种规则只改变排序（响应 r、增益 τ̂、r/c、V·τ̂/c），共用同一批用户、同一个逐用户整数成本向量、同一资金上限、同一并列哈希和同一“放不下就跳过”的补齐逻辑，"
          "也不给增益规则单独加正收益过滤器。"
          f"**这里的 {bf:.0%} 是全员触达总成本的 {bf:.0%}**（资金上限 = 比例 × 同一场景下全员触达总成本），主结果的比例是触达人数；两种约束下选出的人不同，不能合并成一个结论。"
          f"净收益按每千名候选人报告，分母是全部 {intc(n)} 名候选人，不是被选中的人。"
          f"净收益 P = V·I − S：I 为 DR 相对不投放的增量访问，S 为实际模拟支出，V = {V:g} / 次访问。成本是模拟假设，不是采购价，净收益也不是线上利润。\n")
        w("**参考对照（运行前写入 `configs/monetary_analysis.yaml`）**："
          f"独立随机成本、资金上限为全员触达总成本的 {bf:.0%}、A = r/c、B = V·τ̂/c，比较方向 B − A，对 {len(r['cost_seeds'])} 个成本种子逐用户取平均。\n")
        w(table(["量", "取值"], [
            ["净收益差 ΔP（B − A）", f"{r['d_net_profit']:+,.1f}（每千名候选人 {k1(r['d_net_profit'])}）"],
            [f"批次级配对 Bootstrap 95% CI（实际 {intc(b['n_boot'])} 次）", f"每千名候选人 {ci(*b['ci_per_1k'], lambda v: f'{v:+.2f}')}，{cover_txt(*b['ci'])}"],
            ["固定名单诊断区间", f"每千名候选人 {ci(*(v / n * 1000 for v in r['fixed_list_ci']), lambda v: f'{v:+.2f}')}"],
            ["成本种子间范围（不是抽样区间）", f"每千名候选人 {ci(*(v / n * 1000 for v in r['cost_seed_range']), lambda v: f'{v:+.2f}')}"],
            ["增量访问差 ΔI", f"{r['d_visits']:+,.0f} {ci(*b['d_visits_ci'], lambda v: f'{v:+,.0f}')}"],
            ["A / B 实际支出", f"{r['spend_a']:,.1f} / {r['spend_b']:,.1f}"],
            ["A / B 触达人数", f"{intc(r['n_selected_a'])} / {intc(r['n_selected_b'])}"]]))
        w(f"\n批次级 Bootstrap 对用户有放回抽样，A / B 与全部成本场景共享同一组抽样，每轮重算总成本、资金上限与选择边界；同一用户的多个成本场景先取平均，样本量仍是 {intc(n)}。"
          + (f"配置的目标轮数是 {intc(M['config']['bootstrap_reps'])}，按试跑耗时与时限降到 {intc(b['n_boot'])}。" if b["n_boot"] < M["config"]["bootstrap_reps"] else "") + "\n")
        F = M["family_main_pair"]
        budgets = M["config"]["budget_fractions"]
        w("**四种成本场景 × 四档资金上限：V·τ̂/c − r/c 的净收益差（每千名候选人）**\n")
        w(table(["成本场景", "成本与响应得分的相关"] + [f"{x:.0%}" for x in budgets],
                [[SN[sc], "—" if CD.loc[CD["cost_scenario"] == sc, "corr_response_score"].isna().all() else f"{CD.loc[CD['cost_scenario'] == sc, 'corr_response_score'].mean():+.2f}"]
                 + [f"{k1(F[f'{sc}@{x:.0%}']['d_net_profit'])} {ci(F[f'{sc}@{x:.0%}']['ci_low'] / n * 1000, F[f'{sc}@{x:.0%}']['ci_high'] / n * 1000, lambda v: f'{v:+.2f}')}"
                    + (" †" if F[f"{sc}@{x:.0%}"]["significant_holm"] else "") for x in budgets] for sc in M["config"]["cost_scenarios"]]))
        sig = [k for k, v in F.items() if v["significant_holm"]]
        w(f"\n这 {len(F)} 格的区间与 p 值来自固定名单的线性化诊断，不含批次重新分配的波动，与参考对照的批次级 Bootstrap 区间是两种口径。"
          f"† 表示在预先列出的 {len(F)} 项检验族内 Holm 校正后 p < {ALPHA}：{len(sig)} / {len(F)} 格（{'、'.join(sig) if sig else '无'}）。"
          "这些格子是看过 Test 之后的敏感性分析，只能作为独立复验的线索，不能从中挑一个替换参考对照。\n")
        at = {sc: F[f"{sc}@{bf:.0%}"]["d_net_profit"] / n * 1000 for sc in M["config"]["cost_scenarios"]}
        w(f"资金上限 {bf:.0%} 时四种成本构造下的点估计为 " + "、".join(f"{SN[k]} {v:+.2f}" for k, v in at.items())
          + ("，方向一致。" if len({v > 0 for v in at.values()}) == 1 else "，方向随成本假设改变：结论对“谁更贵”的人为设定敏感。"))
        g = PT[(PT["cost_scenario"] == r["definition"]["cost"]) & np_close(PT["budget_frac"], bf)].groupby("pair")["d_net_profit_per_1k"].mean()
        w(f"同一参考设定下，把成本纳入排序本身的作用：响应规则从 r 换成 r/c 为每千名候选人 {g['cost_adjust_response']:+.2f}，增益规则从 τ̂ 换成 V·τ̂/c 为 {g['cost_adjust_uplift']:+.2f}；"
          f"两种规则都不看成本时 τ̂ − r 为 {g['raw_ranking']:+.2f}。"
          + ("成本信息带来的改善大于换用增益模型带来的差异，不能把它算作 Uplift 的功劳。" if min(g["cost_adjust_response"], g["cost_adjust_uplift"]) > abs(g["main"]) else ""))
        neg = PO[(PO["policy"] == "uplift_per_cost") & (PO["cost_scenario"] == r["definition"]["cost"])].groupby("budget_frac")["n_selected_negative_uplift"].mean()
        w("独立成本下 V·τ̂/c 规则选中的预测负增益人数：" + "、".join(f"{k:.0%} 上限 {intc(v)} 人" for k, v in neg.items()) + "（未加过滤器，如实记录）。\n")
        vs = VS[(VS["cost_scenario"] == r["definition"]["cost"]) & np_close(VS["budget_frac"], bf) & (VS["pair"] == "main")].groupby("value_per_visit")["d_net_profit_per_1k"].mean()
        w("**单位访问价值敏感性**（四种规则的名单不随 V 改变，直接复算）：参考设定的 ΔP 为 " + "、".join(f"V = {v:g} 时每千名候选人 {x:+.2f}" for v, x in vs.items()) + "。"
          + ("两种规则的实际支出几乎相同，因此 ΔP 近似与 V 成正比，改变 V 不会改变方向。\n" if abs(r["d_spend"]) < 0.01 * max(r["spend_a"], 1e-9) else "\n"))
        w(f"![profit]({imgp}analysis/{d.name}/net_profit_by_budget.png)\n")
        w("**边界**：" + "；".join(M["limits"]) + "。\n")
    return "\n".join(out)


def np_close(s, v):
    return (s - v).abs() < 1e-9


def build(mode: str) -> str:
    art = ROOT / "artifacts" / ("." if mode == "full" else mode)
    cfg = load_config()
    A = load_json(art / "rct_audit.json")
    M = load_json(art / "model_training.json")
    E = load_json(art / "evaluation_summary.json")
    S = load_json(art / "segment_profile.json")
    B = load_json(art / "budget_optimization.json")
    P = load_json(art / "ab_plan.json")
    PE = load_json(art / "policy_evaluation.json") if (art / "policy_evaluation.json").exists() else None
    R = load_json(art / "run_meta.json")
    F = load_json(art / "frozen_policy.json")
    D = F["decisions"]
    for j in (A, M, E, S, B, P, *([PE] if PE else [])):
        if j["_meta"].get("run_id") not in (None, F["run_id"]):
            raise SystemExit(f"产物来自另一次冻结（{j['_meta'].get('run_id')} ≠ {F['run_id']}），请按顺序重跑 02b → 06")
    for j in (A, M, E, S, B, P):
        if j["_meta"].get("warning") == SYNTHETIC_MARKER and mode == "full":
            raise SystemExit("产物来自合成数据，禁止生成正式报告")
    tgt, sec = E["primary_target"], E["secondary_target"]
    # 图片路径相对报告所在目录：正式报告在 reports/，预览在 artifacts/<mode>/ 与图片同级
    IMGP = "../artifacts/" if mode == "full" else ""
    ev, evs = E[tgt], E[sec]
    champ = ev["champion"]
    models = ev["models"]
    c = A["criteo"]
    pop, eff = c["population"], c["effects"]
    hw = R["hardware"]
    total_sec = sum(s["seconds"] for s in R["stages"].values())
    L: list[str] = []
    w = L.append

    # ------------------------------------------------------------ 标题与元信息
    w("# UpliftOpt-E2E 因果增益建模、预算分配与上线验证复盘报告\n")
    if any(v == "synthetic" for v in A["_meta"].get("data_sources", {}).values()):
        w("> ⚠️ **本预览由带标注的合成数据生成**（缺少真实数据时的接口烟测），数字不代表 Criteo 千万级真实样本的结果，不得引用。\n")
    w(f"> 本报告由 `scripts/build_report.py` 从 `artifacts/{'' if mode == 'full' else mode + '/'}*.json` 自动生成，"
      "文中每个数字都能在对应 JSON / CSV 中找到；定性结论（是否显著、排名）同样由数据计算得出。\n")
    w(table(["项目", "取值"], [
        ["运行模式", f"`--{mode}`"],
        ["Criteo 数据", f"{A['load']['raw_file'] if 'raw_file' in A['load'] else A['load']['source']}，加载 {intc(A['load']['n_loaded'])} / {intc(A['load']['n_population'])} 行（抽样比例 {pct(A['load']['sampling_ratio'], 1)}）"],
        ["Hillstrom 数据", f"{intc(A['hillstrom']['n'])} 行，三臂 RCT"],
        ["主目标 / 消融目标", f"`{tgt}` / `{sec}`"],
        ["切分", f"Train / Model Valid / Policy Valid / Test = {cfg['split']['train']:.0%} / {cfg['split']['valid'] * cfg['valid_split']['model_valid']:.0%} / "
               f"{cfg['split']['valid'] * cfg['valid_split']['policy_valid']:.0%} / {cfg['split']['test']:.0%}，分层键 `{c['split']['stratify_key']}`"],
        ["冻结策略", f"run_id `{F['run_id']}`，decision_sha256 `{F['decision_sha256'][:16]}…`（`frozen_policy.json`）"],
        ["随机种子", str(A["_meta"]["seed"])],
        ["硬件", f"{hw['machine']}，{hw['cpu_count']} 核，内存 {hw['memory_total_gb'] / 1.073741824:.1f} GiB，Python {hw['python']}，"
                 f"LightGBM {hw['packages']['lightgbm']}，econml {hw['packages']['econml']}"],
        ["全流程耗时", f"{total_sec / 60:.1f} 分钟（各阶段见 `run_meta.json`）"],
    ]))
    w("")

    w(f"> **关于 Test 的说明**：{TEST_SEEN}\n")

    # ------------------------------------------------------------ 摘要
    ci_v = ev["bootstrap"]["ci"]
    ranked = sorted(models, key=lambda m: -ev["test"][m]["qini"])
    best_test = ranked[0]
    vs = ev["bootstrap"]["champion_vs_others"]["qini"]
    sig_better = [m for m, v in vs.items() if v["significant_holm"] and v["diff_observed"] > 0]
    sig_worse = [m for m, v in vs.items() if v["significant_holm"] and v["diff_observed"] < 0]
    resp_vs = vs.get("response")
    fr = B["criteo"]["frontier"]
    f_ch = {r["budget_frac"]: r for r in fr[champ]}
    f_rs = {r["budget_frac"]: r for r in fr["response"]}
    f_rd = {r["budget_frac"]: r for r in fr["random"]}
    abd = P["uplift_vs_response_policy"]
    Bp = P["primary_result"]["budget_frac"]
    w("## 0. 结论摘要\n")
    w(f"> {headline(E, P, PE)}\n")
    late_v = eff[tgt]["late"]
    w(f"1. **随机化可信，但有可度量的轻微不平衡**：P(T=1) = {num(pop['p_treat'])}（设计 {c['srm']['design_p_treat']}，SRM p = {pval(c['srm']['p_value'])}）；"
      f"12 个特征最大 |SMD| = {num(c['balance']['max_abs_smd'])}（`{c['balance']['worst_feature']}`），"
      f"{'全部低于' if c['balance']['all_balanced'] else '未全部低于'} 0.05 门槛，但 {c['balance']['n_significant_smd_at_0.001']} 个特征在 0.001 水平统计显著，"
      f"交叉拟合倾向得分模型在 Model Valid 上的 AUC = {num(M[tgt]['nuisance']['propensity_auc_valid'])}，因此 X / DR / IPW 全部使用估计的 e(X) 而非常数 0.85。")
    ate_w = P.get("estimator_check", {}).get("ate")
    wv = eff[tgt].get("weighted")
    if wv:
        it_n, it_w = eff[tgt]["itt"]["estimate"], wv["itt"]["estimate"]
        w(f"2. **ITT 远小于 LATE，且效应量对调整方法敏感**：处理组实际曝光率只有 {pct(late_v['compliance_rate'])}。"
          f"{tgt} 的朴素组间差 ITT = {pp(it_n, 3)}，用交叉拟合 e(X) 加权后为 {pp(it_w, 3)}（95% CI {ci(wv['itt']['ci_low'] * 100, wv['itt']['ci_high'] * 100, lambda v: f'{v:.3f}')} pp）；"
          f"LATE 分别为 {pp(late_v['late'])} 与 {pp(wv['late']['estimate'])}（{ci(wv['late']['ci_low'] * 100, wv['late']['ci_high'] * 100, lambda v: f'{v:.2f}')} pp）。"
          f"由朴素改为加权，ITT 下降 {(1 - it_w / it_n) * 100:.1f}%（以朴素值为分母）；反过来朴素值比加权值高 {(it_n / it_w - 1) * 100:.1f}%（以加权值为分母）。"
          "这说明结论对协变量调整敏感，但不能把差异全部归因于子实验分配率，也不能把加权值当作已知真值（见 1.3 节与参考资料）。"
          "全报告以加权口径为主、并列朴素值。")
    else:
        w(f"2. **ITT 远小于 LATE**：{tgt} 的 ITT = {pp(eff[tgt]['itt']['estimate'], 3)}，处理组实际曝光率只有 {pct(late_v['compliance_rate'])}，"
          f"Wald 估计的 LATE = {pp(late_v['late'])}（95% CI {ci(late_v['ci_low'] * 100, late_v['ci_high'] * 100, lambda v: f'{v:.2f}')} pp）。")
    rest = [m for m in vs if m not in sig_better + sig_worse]
    w(f"3. **模型对比**：02b 按 Model Valid Qini 冻结的冠军是 **{LBL[champ]}**（Model Valid Qini {num(ev['valid_qini'][champ])}）；"
      f"Test 上 Qini 最高的是 **{LBL[best_test]}**（{num(ev['test'][best_test]['qini'])}）。"
      f"配对 Bootstrap（{ev['bootstrap']['n_boot']} 次，Holm 校正）下，冠军显著优于：{('、'.join(LBL[m] for m in sig_better)) or '无'}；"
      f"显著劣于：{('、'.join(LBL[m] for m in sig_worse)) or '无'}"
      + (f"；与 {'、'.join(LBL[m] for m in rest)} 的差异不显著。" if rest else "。"))
    if resp_vs:
        w(f"4. **对按响应率排序的业务基线**：Response 模型优化的是响应概率 P(Y=1|X)，不是增量，因此评价时另看增量收益。冠军相对 Response 模型的 ΔQini = {num(resp_vs['diff_observed'])}（95% CI {ci(resp_vs['ci_low'], resp_vs['ci_high'])}，Holm p = {pholm(resp_vs)}，{sig(resp_vs['p_holm'])}）。"
          + (f"在冻结的 {Bp:.0%} 预算下（5.1 节，e(X) 加权），冠军带来 {intc(f_ch[Bp]['incremental'])} 次增量访问，Response 模型 {intc(f_rs[Bp]['incremental'])} 次"
             f"（{(f_ch[Bp]['incremental'] / f_rs[Bp]['incremental'] - 1) * 100:+.1f}%），随机投放 {intc(f_rd[Bp]['incremental'])} 次；其余预算见 5.1 节前沿（探索性）。" if Bp in f_ch else ""))
    scan = P.get("exploratory_results", [])
    ex = exploratory_text(P)
    w(f"5. **主结果（冻结策略）**：{primary_text(P)}。{TEST_SEEN_SHORT}" + (f"{ex}。" if ex else "")
      + f"CUPAC 协变量（{P['cuped']['chosen']}）在 Policy Valid 上选定，按其估计的方差缩减 {pct(P['cuped']['planned_variance_reduction'], 1)} 规划样本量"
      f"（Test 实际缩减 {pct(P['cuped']['test_variance_reduction'], 1)}）。")
    w("")

    # ------------------------------------------------------------ 1. RCT 审计
    w("## 1. RCT 随机化审计（`01_rct_audit_and_split.py` → `rct_audit.json`）\n")
    w("### 1.1 样本比例与结果率\n")
    w(table(["指标", "全体", "处理组", "对照组"], [
        ["样本数", intc(pop["n"]), intc(pop["n_treated"]), intc(pop["n_control"])],
        ["visit 率", pct(pop["visit_rate"], 3), pct(pop["visit_rate_treated"], 3), pct(pop["visit_rate_control"], 3)],
        ["conversion 率", pct(pop["conversion_rate"], 3), pct(pop["conversion_rate_treated"], 3), pct(pop["conversion_rate_control"], 3)],
        ["exposure 率", "", pct(c["exposure_check"]["exposure_rate_treated"], 3), pct(c["exposure_check"]["exposure_rate_control"], 3)],
    ]))
    w(f"\nSRM 卡方检验（期望 {c['srm']['expected_ratio'][1]:.2f} / {c['srm']['expected_ratio'][0]:.2f}）：χ² = {c['srm']['chi2']:.3f}，p = {pval(c['srm']['p_value'])}。"
      f"对照组曝光率为 {pct(c['exposure_check']['exposure_rate_control'], 3)}，属于**单边不依从**，LATE 的单调性假设天然成立。\n")
    w("### 1.2 协变量平衡（SMD 与 KS）\n")
    w(table(["特征", "SMD", "z 值", "KS D", "|SMD|<0.05"],
            [[r["feature"], f"{r['smd']:+.4f}", f"{r['smd_z']:+.1f}", num(r["ks_stat"]), "是" if r["balanced"] else "**否**"] for r in c["balance"]["table"]]))
    w(f"\n![balance]({IMGP}rct_balance_smd_ks.png)\n")
    w(f"解读：|SMD| 全部{'低于' if c['balance']['all_balanced'] else '未全部低于'} 0.05 的实质平衡门槛；但样本量巨大（SMD 标准误约 {num(c['balance']['table'][0]['smd_se'])}），"
      f"有 {c['balance']['n_significant_smd_at_0.001']} 个特征的差异统计显著。Criteo 官方说明数据由多个增量实验拼接而成 [1]；"
      "如果各实验的处理比例不同，拼接后特征就会携带少量处理信息——官方没有公布各实验的处理比例，这只是与 1.3 节交叉拟合倾向模型结果一致的一种解释。对应处理：(1) 倾向得分用交叉拟合 LightGBM 估计并裁剪到 "
      f"{cfg['causal']['propensity_clip']}；(2) 第 3 节用 e(X) 逆概率加权重算 Qini 做稳健性检验。\n")
    w("### 1.3 ITT 与 LATE（Wald / IV）拆解\n")
    rows = []
    for y in ("visit", "conversion"):
        e = eff[y]
        wy = e.get("weighted")
        rows.append([y,
                     f"**{pp(wy['itt']['estimate'], 3)}** {ci(wy['itt']['ci_low'] * 100, wy['itt']['ci_high'] * 100, lambda v: f'{v:.3f}')}" if wy else "—",
                     f"{pp(e['itt']['estimate'], 3)} {ci(e['itt']['ci_low'] * 100, e['itt']['ci_high'] * 100, lambda v: f'{v:.3f}')}",
                     pct(e["late"]["compliance_rate"]),
                     f"**{pp(wy['late']['estimate'])}** {ci(wy['late']['ci_low'] * 100, wy['late']['ci_high'] * 100, lambda v: f'{v:.2f}')}" if wy else "—",
                     f"{pp(e['late']['late'])} {ci(e['late']['ci_low'] * 100, e['late']['ci_high'] * 100, lambda v: f'{v:.2f}')}",
                     pp(e["naive_exposed_vs_unexposed"]["naive_diff"]),
                     f"{pct(e['compliers']['complier_y0'], 2)} → {pct(e['compliers']['complier_y1'], 2)}"])
    w(table(["结果", "ITT，e(X) 加权（95% CI, pp）", "ITT，朴素组间差", "依从率", "LATE，e(X) 加权", "LATE，朴素",
             "朴素 曝光 vs 未曝光", "依从者 Y(0)→Y(1)（朴素）"], rows))
    w(f"\n![itt]({IMGP}rct_itt_vs_late.png)\n")
    cv = eff[tgt]["compliers"]
    w(f"- **为什么 LATE 远大于 ITT**：ITT 是“被分配到处理组”的平均效应，{pct(1 - late_v['compliance_rate'], 1)} 的处理组用户根本没看到广告（效应为 0），把真实效应稀释了。"
      f"Wald 估计量 = ITT / 依从率，只在“会被曝光的依从者”上求平均，因此放大约 {late_v['late_over_itt']:.0f} 倍。")
    w(f"- **为什么不能直接比较曝光 vs 未曝光**：曝光是处理后变量，会被曝光的人本身访问倾向就高——依从者在**未处理**状态下的访问率已有 {pct(cv['complier_y0'])}，"
      f"而总体对照组只有 {pct(pop[f'{tgt}_rate_control'])}。朴素差值 {pp(eff[tgt]['naive_exposed_vs_unexposed']['naive_diff'])} 中混入了这部分选择偏差（碰撞偏倚）。"
      "这也是 exposure 必须被 `causal_guard` 拦在特征之外的原因。")
    w("- LATE 只对依从者成立，不能外推到“被分配却不会被曝光”的人；投放决策（是否分配到处理）对应的是 ITT 口径的 CATE，因此后续所有模型都以 ITT 为目标。")
    ap = c.get("audit_propensity")
    if ap and wv:
        it_n, it_w = eff[tgt]["itt"]["estimate"], wv["itt"]["estimate"]
        w(f"- **两种口径为何不同（可能的解释）**：Criteo 官方说明数据由多个增量实验拼接而成 [1]，随机化只在各实验内部成立；"
          f"交叉拟合倾向模型显示处理概率随 X 有微弱变化（e(X) 用 {ap['n_folds']} 折交叉拟合的 LightGBM 估计，每行的 e 来自没见过该行的模型，"
          f"OOF AUC = {num(ap['oof_auc'])}，裁剪到 {ap['clip']}，只用于本节审计）。一种与此一致的解释是各实验的处理比例不同、处理组在高访问率人群中占比略高，"
          "朴素组间差因此混入了实验之间的基线差异；但官方没有公布各实验的处理比例，这一点无法直接核实。"
          "加权估计的分子分母都按 e(X) 加权、各臂自归一化，比值的 SE 用影响函数（delta 法）。"
          f"由朴素改为加权，{tgt} 的 ITT 下降 {(1 - it_w / it_n) * 100:.1f}%、LATE 下降 {(1 - wv['late']['estimate'] / eff[tgt]['late']['late']) * 100:.1f}%（均以朴素值为分母）；"
          f"反过来朴素 ITT 比加权值高 {(it_n / it_w - 1) * 100:.1f}%（以加权值为分母）。")
        w("- **能下什么结论、不能下什么结论**：两种口径的差距说明估计对协变量调整敏感。仅凭这些数字不能把差异全部归因于子实验分配率，"
          "也不能把加权值当作原始业务的真实增量——公开数据经过非均匀子抽样，原始增量水平无法从中推出 [2]。另外，官方勘误指出初版数据因各广告主的增量水平不一致而存在泄漏，"
          f"本项目使用的是修正后的 {intc(cfg['data']['criteo']['expected_rows'])} 行版本 [1]。后文效应量（Uplift@K、分位表、人群画像、预算前沿、策略价值）"
          "以同一类加权估计为主口径，第 7 节给出倾向模型与裁剪区间的敏感性。")
    w("")
    w("### 1.4 联合分层切分核查\n")
    sp = c["split"]
    w(table(["切分", "样本数", "P(T=1)", "visit 率", "conversion 率", "SRM p"],
            [[s, intc(v["n"]), num(v["p_treat"]), pct(v["visit_rate"], 3), pct(v["conversion_rate"], 3), pval(sp["srm_per_split"][s])] for s, v in sp["summary"].items()]))
    w(f"\n三段处理比例与全体的最大偏差 {sp['max_abs_diff_p_treat']:.2e}，{tgt} 率最大偏差 {sp['max_abs_diff_target_rate']:.2e}；`assert_disjoint_splits` 校验三段零重叠且恰好覆盖全部样本。\n")

    # ------------------------------------------------------------ 2. 模型
    mt = M[tgt]
    w("## 2. 模型训练（`02_baseline_vs_uplift.py` → `model_training.json`）\n")
    tu = mt["tuning"]
    w(f"- **统一底座**：LightGBM，在 Train 的 {intc(tu['n_tune_rows'])} 行分层子样本上拟合 P(Y|X,T)，按 Model Valid logloss 从 {len(tu['grid_results'])} 组网格中选出 "
      f"`{tu['best_params']}`（最佳迭代 {tu['best_iter']}）。所有学习器共用这组树参数，迭代数各自在 Model Valid 上早停，Policy Valid 与 Test 不参与。")
    nu = mt["nuisance"]
    w(f"- **交叉拟合 nuisance**：{nu['n_folds']} 折 OOF 拟合 μ0、μ1、e，耗时 {nu['seconds']:.0f} 秒。e(X) 的 OOF 均值 {num(nu['e_oof_mean'])}，"
      f"范围 [{num(nu['e_oof_min'])}, {num(nu['e_oof_max'])}]，被裁剪比例 {pct(nu['e_clipped_share'], 3)}；Model Valid AUC {num(nu['propensity_auc_valid'])}。")
    w(f"- **防同样本过拟合**：X-Learner 的 D1 = Y − μ0⁽⁻ᵏ⁾(X)、D0 = μ1⁽⁻ᵏ⁾(X) − Y，DR 的 AIPW 伪结果、IPW-TO 的 Y* 全部用 OOF 预测构造（`tests/test_meta_learners.py` 用纯噪声验证 OOF 预测与自身标签无关）。")
    w(f"- **Response 模型的定位**：只在处理组上拟合 P(Y=1 | X, T=1)，模拟业务中最常见的“按历史已触达用户的转化率打分、从高到低投放”的基线。"
      "它回答的是“谁会访问”而不是“谁会因为广告才访问”，作为对照用来量化把预算花在自然转化人群上的浪费。")
    dn = mt["models"].get("dragonnet")
    if dn:
        inf = next(iter(dn.get("inference", {}).values()), {})
        w(f"- **DragonNet（PyTorch）**：共享表征 3×{dn['params']['hidden']}（LayerNorm + ELU + Dropout {dn['params']['dropout']}）→ Q0 / Q1 / 倾向得分三头，"
          f"损失 = BCE(结果) + {dn['params']['alpha']}·BCE(倾向) + {dn['params']['beta']}·靶向正则（可学习 ε 与 clever covariate H = t/ê − (1−t)/(1−ê)，ê 裁剪 {dn['params']['clip']}）。"
          f"特征分位截断与标准化只在 Train 上拟合；AdamW + 余弦退火，批大小 {dn['params']['batch_size']}，按 {'Model Valid 上的训练损失' if dn.get('early_stopping', '').endswith('loss') else 'Model Valid Qini'} 早停（最多 {dn['params']['max_epochs']} 轮、耐心 {dn['params']['patience']}）。"
          f"设备 `{dn['device']}`，共 {intc(dn['n_parameters'])} 个参数，跑了 {dn['epochs_run']} 轮、最佳在第 {dn['best_epoch']} 轮，训练 {dn['train_seconds']:.0f} 秒"
          + (f"，Test 批量推理 {intc(inf['rows_per_second'])} 条/秒" if inf else "") + "。"
          + (f"各轮 Model Valid Qini 在 {min(h['valid_qini'] for h in dn['history']):.4f}–{max(h['valid_qini'] for h in dn['history']):.4f} 之间波动；"
             + ("早停看的是损失而不是 Qini，冠军选择用的 Model Valid Qini 不再是这条噪声曲线上被挑出的最大值。"
                if dn.get("early_stopping", "").endswith("loss") else "早停取的是这条噪声曲线的最大值，所以它的 Model Valid Qini 本身偏乐观。")
             if len(dn.get("history", [])) > 1 else ""))
    w("")
    rows = []
    for m in models:
        mi = mt["models"][m]
        st = mi["test_score_stats"]
        rows.append([LBL[m], f"{mi['fit_seconds']:.1f}", num(mi["valid_qini"]), f"{st['std']:.4f}", pct(st["share_negative"], 1), intc(st["n_unique"])])
    w(table(["模型", "拟合秒数", "Valid Qini", "Test τ̂ 标准差", "τ̂<0 占比", "τ̂ 唯一值数"], rows))
    s_share = mt["models"]["s_learner"].get("treatment_split_share")
    if s_share is not None:
        tl = mt["models"]["t_learner"]
        upl = [m for m in models if m != "response"]
        r_std = 1 + sum(mt["models"][m]["test_score_stats"]["std"] > tl["test_score_stats"]["std"] for m in upl)
        r_neg = 1 + sum(mt["models"][m]["test_score_stats"]["share_negative"] > tl["test_score_stats"]["share_negative"] for m in upl)
        w(f"\nS-Learner 中 `treatment` 只占全部分裂的 {pct(s_share, 1)}（效应只能靠少数分裂表达，τ̂ 被压向 0）；"
          f"T-Learner 的 τ̂ 标准差 {tl['test_score_stats']['std']:.4f}、τ̂<0 占比 {pct(tl['test_score_stats']['share_negative'], 1)}，"
          f"在 {len(upl)} 个 uplift 模型中分别排第 {r_std} 和第 {r_neg} 高——"
          f"其 μ0 只用 15% 的对照组样本拟合（{intc(tl['stages']['mu0']['n_train'])} 行，早停于第 {tl['stages']['mu0']['best_iter']} 轮；μ1 为 {intc(tl['stages']['mu1']['n_train'])} 行），"
          "两个独立模型的误差直接相减，放大了方差。")
    if "causal_forest" in mt["models"]:
        cf = mt["models"]["causal_forest"]
        w(f"\n**因果森林子样本策略**：Train 共 {intc(cf['n_train_available'])} 行，按 (T, Y) 分层子抽样 {intc(cf['n_train_used'])} 行（{pct(cf['subsample_ratio'], 1)}）拟合 "
          f"`CausalForestDML`（{cf['n_estimators']} 棵树，honest，min_samples_leaf = {cf['min_samples_leaf']}，nuisance 为同一套 LightGBM，{cf['cv']} 折交叉拟合）。耗时-样本量曲线：\n")
        w(table(["训练行数", "拟合秒数", "每万行秒数"], [[intc(r["n_train"]), f"{r['fit_seconds']:.1f}", f"{r['fit_seconds'] / r['n_train'] * 1e4:.2f}"] for r in cf["scaling"]]))
        lgb_m = [m for m in models if m not in ("causal_forest", "dragonnet")]
        w(f"\n其余 LightGBM 元学习器在全部 {intc(mt['n_train'])} 行上的拟合耗时为 {min(mt['models'][m]['fit_seconds'] for m in lgb_m):.0f}–"
          f"{max(mt['models'][m]['fit_seconds'] for m in lgb_m):.0f} 秒。\n")

    # ------------------------------------------------------------ 3. 评估
    w("## 3. 离线评估（`03_evaluation_and_bootstrap.py` → `evaluation_summary.json`）\n")
    w("**指标口径（全文唯一）**：")
    for k, v in E["metric_definitions"].items():
        w(f"- `{k}`：{v}")
    ate_line = (f"e(X) 加权 ATE = {pp(ev['test_ate_weighted'], 3)}（朴素组间差 {pp(ev['test_ate'], 3)}）" if "test_ate_weighted" in ev
                else f"ATE = {pp(ev['test_ate'], 3)}")
    w(f"\n冠军由 02b 冻结（{ev['champion_rule']}），冻结并校验指纹后 Test 才参与计算。Test 共 {intc(ev['n_test'])} 行，{ate_line}。\n")
    w(f"### 3.1 主目标 `{tgt}`：全模型对照（Test）\n")
    rows = []
    for m in ranked:
        t_ = ev["test"][m]
        q, u = ci_v[m]["qini"], ci_v[m]["uplift@20"]
        p_ = vs.get(m)
        rows.append([("★ " if m == champ else "") + LBL[m], num(ev["valid_qini"][m]), f"**{num(t_['qini'])}** {ci(q['ci_low'], q['ci_high'])}",
                     f"{t_['auuc'] * 1000:.3f}", f"{pp(u['observed'])} {ci(u['ci_low'] * 100, u['ci_high'] * 100, lambda v: f'{v:.2f}')}",
                     f"{t_['decile_spearman']:+.3f}", f"{t_['n_negative_deciles']} / {t_['n_sig_negative_deciles']}",
                     "—" if p_ is None else f"{p_['diff_observed']:+.4f}（{pholm(p_)}）"])
    w(table(["模型（按 Test Qini 排序）", "Model Valid Qini", "Test Qini [95% CI]", "AUUC ×1000", "Uplift@20%，e(X) 加权 [95% CI]",
             "分位 Spearman（加权）", "负 / 显著负分位", "冠军−该模型 ΔQini（Holm p）"], rows))
    w(f"\nAUUC 的随机基线 = ATE/2 = {ev['test'][models[0]]['auuc_random'] * 1000:.3f}（×1000）。★ 为 Model Valid 上冻结的冠军。\n")
    MCb = ev["bootstrap"].get("monte_carlo")
    if MCb:
        uns = MCb["unstable_holm_decisions"]
        w(f"**重抽样次数的蒙特卡洛误差**：配对 Bootstrap {intc(MCb['n_boot'])} 次（每次约 {MCb['seconds_per_rep']:.2f} 秒）。"
          f"p 值的蒙特卡洛标准误最大 {MCb['max_p_mc_se']:.4f}；百分位 CI 端点的蒙特卡洛半宽最多占 CI 宽度的 {pct(MCb['max_ci_mc_halfwidth_over_ci_width'], 1)}。"
          + (f"Holm 结论中离 α 太近、可能随重抽样次数改变的比较：{'、'.join(uns)}。" if uns else
             "在当前重抽样次数及蒙特卡洛误差诊断下，Holm 校正后的结论较稳定：与 α 的距离都超过其蒙特卡洛标准误的 2 倍。")
          + (lambda fl: (f"{len(fl)} 个比较（{'、'.join(LBL.get(m, m) for m in fl)}）的原始 p 值已经到了重抽样次数能分辨的下限 2/(B+1)：没有一次重抽样的差值越过 0，"
                         "因此它们校正后的 p 值是上限而不是精确值，会随重抽样次数增加而变小，报告时只应写“小于”该值。") if fl else "")(
              [m for m, v in vs.items() if v["p_value"] <= 2 / (v["n_boot"] + 1) + 1e-12]) + "\n")
    neg_models = [m for m in models if ev["test"][m]["n_sig_negative_deciles"] > 0]
    w("**尾部分位（Sleeping Dogs）检查**：" + (
        "显著为负的分位出现在 " + "、".join(f"{LBL[m]}（{ev['test'][m]['n_sig_negative_deciles']} 个，最末分位 {pp(ev['test'][m]['tail_decile_uplift'], 3)}）" for m in neg_models)
        + "；冠军" + ("也有。" if champ in neg_models else "没有，其最末分位实测 uplift 为 " + pp(ev['test'][champ]['tail_decile_uplift'], 3) + "。")
        if neg_models else f"所有模型的 10 个分位都没有显著为负的实测 uplift；冠军最末分位为 {pp(ev['test'][champ]['tail_decile_uplift'], 3)}。"))
    ties = {m: ev["test"][m]["largest_tie_share"] for m in models if ev["test"][m].get("largest_tie_share", 0) > 0.05}
    if ties:
        w(f"\n**并列得分的处理**：" + "、".join(f"{LBL[m]} 最大的并列得分组占 Test 的 {pct(v, 1)}" for m, v in ties.items())
          + "（伪结果回归早停很早，大片样本落在同一组叶子）。Qini、Uplift@K 与分位表都把跨越切点的并列组按比例分摊（等价于随机打散的期望）。"
          "若按数据原始顺序打破并列，Criteo 文件是多个子实验拼接而成、行序本身携带效应差异，会在尾部分位“制造”出虚假的显著负效应——"
          "这个陷阱在开发中真实出现过，`tests/test_uplift_metrics.py::test_deciles_and_uplift_at_k_ignore_row_order_within_ties` 专门覆盖。")
    w("")
    pre = '' if mode == 'full' else mode + '/'
    w(f"![curves]({IMGP}qini_auuc_curves_test.png)\n")
    w(f"![deciles]({IMGP}uplift_deciles_test.png)\n")
    w(f"![forest]({IMGP}bootstrap_ci_forest.png)\n")
    w("### 3.2 预设的方法论对比（配对 Bootstrap，未做多重校正）\n")
    rows = []
    for k, v in ev["bootstrap"]["planned_comparisons"].items():
        a, b = k.split("_vs_")
        q = v["qini"]
        u = v["uplift@20"]
        rows.append([f"{LBL.get(a, a)} − {LBL.get(b, b)}", f"{q['diff_observed']:+.4f} {ci(q['ci_low'], q['ci_high'])}", pval(q["p_value"]),
                     f"{u['diff_observed'] * 100:+.3f} pp", pval(u["p_value"])])
    w(table(["对比", "ΔQini [95% CI]", "p", "ΔUplift@20%", "p"], rows))
    pc = ev["bootstrap"]["planned_comparisons"]
    w("")
    if "x_learner_vs_t_learner" in pc:
        d = pc["x_learner_vs_t_learner"]["qini"]
        w(f"- **X vs T（不平衡下的稳健性）**：ΔQini = {d['diff_observed']:+.4f}，p = {pval(d['p_value'])}，{sig(d['p_value'])}。"
          f"{'X-Learner 借助样本充足的 μ1 构造对照组伪效应，在 85/15 下优于 T-Learner。' if d['diff_observed'] > 0 and d['p_value'] < ALPHA else '在本数据规模下，X-Learner 相对 T-Learner 的优势没有达到统计显著。'}")
    if "dr_learner_vs_ipw_to" in pc:
        d = pc["dr_learner_vs_ipw_to"]["qini"]
        w(f"- **DR vs IPW-TO（方差）**：ΔQini = {d['diff_observed']:+.4f}，p = {pval(d['p_value'])}，{sig(d['p_value'])}。IPW 伪结果对对照组响应者的权重为 1/(1−e) ≈ {1 / (1 - nu['e_oof_mean']):.1f}，"
          f"方差远大于 DR（Train 上 Y* 标准差 {mt['models']['ipw_to']['pseudo_outcome']['std']:.2f}，DR 伪结果 {mt['models']['dr_learner']['pseudo_outcome']['std']:.2f}）。")
    if "t_learner_vs_s_learner" in pc:
        d = pc["t_learner_vs_s_learner"]["qini"]
        w(f"- **T vs S**：ΔQini = {d['diff_observed']:+.4f}，p = {pval(d['p_value'])}，{sig(d['p_value'])}。")
    if "dragonnet_vs_x_learner" in pc and "dragonnet" in mt["models"]:
        d, du = pc["dragonnet_vs_x_learner"]["qini"], pc["dragonnet_vs_x_learner"]["uplift@20"]
        dn, xl = mt["models"]["dragonnet"], mt["models"]["x_learner"]
        verdict = (("显著高于 X-Learner" if d["diff_observed"] > 0 else "显著低于 X-Learner") if d["p_value"] < ALPHA
                   else "与 X-Learner 打平（差异不显著）")
        w(f"- **DragonNet vs X-Learner（深度因果网络 vs 树模型元学习器）**：ΔQini = {d['diff_observed']:+.4f} {ci(d['ci_low'], d['ci_high'])}，"
          f"p = {pval(d['p_value'])}；ΔUplift@20% = {du['diff_observed'] * 100:+.3f} pp（p = {pval(du['p_value'])}）——DragonNet {verdict}，"
          f"Test Qini 排第 {ranked.index('dragonnet') + 1} / {len(ranked)}。代价上，DragonNet 训练 {dn['train_seconds']:.0f} 秒（`{dn['device']}`），"
          f"X-Learner 在 CPU 上 {xl['fit_seconds']:.0f} 秒（另加共享的交叉拟合 nuisance {nu['seconds']:.0f} 秒）。")
    w("")
    rb = ev["robustness_ipw_weighted_qini"]
    w("### 3.3 稳健性：倾向得分加权 Qini\n")
    w(table(["模型", "原始 Qini", "e(X) 加权 Qini"], [[LBL[m], num(ev["test"][m]["qini"]), num(rb["qini"][m])] for m in models]))
    w(f"\n加权前后模型排名的 Spearman 相关 = {rb['spearman_vs_unweighted']:.3f}，冠军（在 uplift 模型中按 Test Qini）{'不变' if rb['champion_unchanged_among_uplift'] else '发生变化'}。"
      + ("1.2 节的轻微不平衡没有改变冠军结论。\n" if rb["champion_unchanged_among_uplift"] else "排序结论对倾向得分校正敏感，应以加权版为准。\n"))
    w(f"### 3.4 消融：稀疏 `{sec}` 目标的方差挑战\n")
    vc = E["variance_challenge"]
    rows = []
    for m in evs["models"]:
        q = evs["bootstrap"]["ci"][m]["qini"]
        rows.append([("★ " if m == evs["champion"] else "") + LBL[m], num(evs["valid_qini"][m]), f"{num(q['observed'])} {ci(q['ci_low'], q['ci_high'])}",
                     num(vc[m]["visit_qini_ci_width"]), num(vc[m]["conversion_qini_ci_width"]),
                     f"{vc[m]['conversion_qini_ci_width'] / vc[m]['visit_qini_ci_width']:.1f}×"])
    w(table(["模型", "Model Valid Qini", f"Test Qini（{sec}）[95% CI]", "CI 宽度（visit）", f"CI 宽度（{sec}）", "倍数"], rows))
    vsc = evs["bootstrap"]["champion_vs_others"]["qini"]
    sig_c = [LBL[m] for m, v in vsc.items() if v["significant_holm"]]
    w(f"\n`{sec}` 基率只有 {pct(pop['conversion_rate'], 2)}，Qini 置信区间平均宽 {sum(v['conversion_qini_ci_width'] for v in vc.values()) / len(vc):.3f}，"
      f"是 `visit` 的 {sum(v['conversion_qini_ci_width'] for v in vc.values()) / sum(v['visit_qini_ci_width'] for v in vc.values()):.1f} 倍；"
      f"冠军（{LBL[evs['champion']]}）与其余 {len(vsc)} 个模型的差异中，Holm 校正后显著更好的：{'、'.join(LBL[m] for m, v in vsc.items() if v['significant_holm'] and v['diff_observed'] > 0) or '无'}；"
      f"显著更差的：{'、'.join(LBL[m] for m, v in vsc.items() if v['significant_holm'] and v['diff_observed'] < 0) or '无'}。"
      f"这是选择 `{tgt}` 作为主目标的原因。（`{sec}` 消融未训练因果森林以节省时间，配置项 `modes.*.secondary_cf`。）\n")

    # ------------------------------------------------------------ 4. 画像
    w(f"## 4. 四象限人群画像（`04_segment_profiling.py` → `segment_profile.json`，冠军 {LBL[S['champion']]}）\n")
    sg = S["segments"]
    cut = S["segment_rule"]["positive_tertile_cuts"]
    w(f"分群规则：τ̂ < 0 为负增益；τ̂ ≥ 0 按三分位切点 {cut[0]:.4f} / {cut[1]:.4f} 分为低 / 中 / 高。\n")
    rows = []
    for k, name in (("high", "高增益"), ("mid", "中增益"), ("low", "低增益"), ("negative", "负增益")):
        v = sg[k]
        if v["n"] == 0:
            continue
        rows.append([name, pct(v["share"], 1), pp(v["tau_pred_mean"], 3), f"{pp(v['uplift'], 3)} {ci(v['ci_low'] * 100, v['ci_high'] * 100, lambda x: f'{x:.3f}')}",
                     pct(v["rate_c"], 2), pct(v["rate_t"], 2), "、".join(v["top_features"])])
    w(table(["人群", "占比", "预测 τ̂ 均值", "实测 uplift，e(X) 加权 [95% CI]", "对照组访问率（加权）", "处理组访问率（加权）", "偏离最大的特征"], rows))
    w(f"\n![seg]({IMGP}segment_uplift.png)\n")
    w(f"![heat]({IMGP}segment_feature_heatmap.png)\n")
    neg = sg["negative"]
    if neg["n"] > 0:
        neg_sig = neg["ci_high"] < 0
        w(f"- **负增益人群（Sleeping Dogs）**：模型预测 τ̂<0 的 {pct(neg['share'], 1)} 用户，实测 uplift = {pp(neg['uplift'], 3)}（95% CI {ci(neg['ci_low'] * 100, neg['ci_high'] * 100, lambda x: f'{x:.3f}')} pp）。"
          + ("实测显著为负，确认存在“越投越差”的人群，应排除。" if neg_sig else "实测并不显著为负——在 visit 上**没有发现真正的反感人群**，模型给出的负值主要是估计噪声；对这群人的正确动作是“不值得花钱”而非“必须规避”。"))
    hi = sg["high"]
    w(f"- **高增益人群**：{pct(hi['share'], 1)} 的用户实测 uplift = {pp(hi['uplift'], 3)}，是全体 ATE（{pp(ev['test_ate'], 3)}）的 {hi['uplift'] / ev['test_ate']:.1f} 倍。")
    mt_ = S["marketing_types"]
    TL = {"high_predicted_uplift": "高预测增益", "high_natural_low_uplift": "高自然响应、低预测增益",
          "low_natural_low_uplift": "低自然响应、低预测增益", "negative_predicted_uplift": "预测负增益"}
    w(f"\n描述性四类型（{S.get('type_rule', '')}）。自然响应倾向用交叉拟合的 μ0(X)，不用响应模型得分——后者在处理组上拟合，预测的是触达后的响应；"
      "两种潜在结果无法同时观测，因此不把用户直接认定为 Sure Things / Sleeping Dogs，经典名称只作类比：\n")
    w(table(["类型", "经典类比", "占比", "实测 uplift，e(X) 加权 [95% CI]", "对照组访问率（加权）"],
            [[TL.get(k, k), v.get("classic_analogy", ""), pct(v["share"], 1), f"{pp(v['uplift'], 3)} {ci(v['ci_low'] * 100, v['ci_high'] * 100, lambda x: f'{x:.3f}')}",
              pct(v["rate_c"], 2)] for k, v in mt_.items() if v["n"] and "uplift" in v]))
    hp_, hn_ = mt_.get("high_predicted_uplift", {}), mt_.get("high_natural_low_uplift", {})
    if hp_.get("rate_c") is not None and hn_.get("rate_c") is not None:
        pr, st2 = hp_["rate_c"], hn_["rate_c"]
        w(f"\n高预测增益人群的对照组访问率 {pct(pr)} {'高于' if pr > st2 else '低于'}“高自然响应、低预测增益”人群的 {pct(st2)}"
          + (f"：在 Criteo 上，自然访问倾向高的人也更容易被广告打动，“高响应”与“高增益”大面积重合——"
             f"这解释了 Response 模型的 Test Qini（{num(ev['test']['response']['qini'])}）为何与多数 uplift 模型处在同一水平。"
             if pr > st2 else "。"))
    wa = S["response_model_waste"]
    w(f"\n**补贴浪费**：响应模型前 {wa['k']:.0%} 中有 {pct(wa['response_top_low_or_negative_share'], 1)} 落在低 / 负增益人群，{pct(wa.get('response_top_high_natural_low_uplift_share', 0), 1)} 属于“高自然响应、低预测增益”；"
      f"它与冠军前 {wa['k']:.0%} 的重合度为 {pct(wa['overlap_response_vs_uplift_top'], 1)}。两者实测 uplift 分别为 {pp(wa['response_top']['uplift'], 3)} 与 {pp(wa['uplift_top']['uplift'], 3)}。\n")
    st_ = S["surrogate_tree"]
    w(f"**可解释归因**：在 Policy Valid 上用深度 {st_['max_depth']} 的决策树拟合冠军 τ̂，Test 上保真度 R² = {st_['fidelity_r2_test']:.3f}，"
      f"叶子的代理值与叶子实测 uplift 的 Spearman = {st_['leaf_rank_spearman']:.3f}。特征重要性前 3：{'、'.join(list(st_['feature_importance'])[:3])}。规则：\n")
    w("```text\n" + st_["rules"].rstrip() + "\n```\n")

    # ------------------------------------------------------------ 5. 预算
    w("## 5. 预算优化（`05_budget_optimization.py` → `budget_optimization.json`）\n")
    asm = B["criteo"]["assumptions"]
    w(f"### 5.1 Criteo 单臂效率前沿（V = {asm['value_per_visit']} / 增量访问，C = {asm['cost_per_user']} / 触达，e(X) 加权）\n")
    if "estimator" in B["criteo"]:
        w(f"口径：{B['criteo']['estimator']}。\n")
    rows = []
    for b in cfg["budget"]["fractions"]:
        row = [f"{b:.0%}"]
        for p in ("random", "response", champ):
            r = {x["budget_frac"]: x for x in fr[p]}[b]
            row.append(f"{intc(r['incremental'])} [{intc(r['incremental_ci_low'])}, {intc(r['incremental_ci_high'])}] / {r['roi'] * 100:+.0f}% / {r['icac']:.3f}")
        rows.append(row)
    w(table(["触达比例", "Random：增量 [CI] / ROI / iCAC", "Response：增量 [CI] / ROI / iCAC", f"{LBL[champ]}：增量 [CI] / ROI / iCAC"], rows))
    w(f"\n![frontier]({IMGP}budget_frontier_criteo.png)\n")
    bb = B["criteo"]["best_budget_by_net_value"]
    w("净收益最大的触达比例：" + "；".join(f"{LBL[p]} {bb[p]['budget_frac']:.0%}（净收益 {intc(bb[p]['net_value'])}，ROI {bb[p]['roi'] * 100:+.0f}%）" for p in bb) + "。\n")
    ecp = P.get("estimator_check", {}).get("policies", {})
    if champ in ecp and "increment_frontier_05" in ecp[champ]:
        c = ecp[champ]
        ratio = c["increment_unweighted_diff_in_means"] / c["increment_frontier_05"] - 1
        w(f"在本样本 {P['estimator_check']['budget_frac']:.0%} 人数预算下，冠军的未加权增量估计比加权估计{'高' if ratio >= 0 else '低'}约 {abs(ratio) * 100:.0f}%"
          f"（增量 / N：加权 {pp(c['increment_frontier_05'], 3)}，未加权 {pp(c['increment_unweighted_diff_in_means'], 3)}），增量数与 ROI 随口径同向变化。"
          "两种估计相差多少可以计算，真实偏差方向尚未识别；本节采用加权口径，并在第 6 节与策略价值估计做交叉断言。\n")
    sens = B["criteo"]["sensitivity"]
    pos = sum(1 for r in sens if r["gain_vs_best_blanket_per_1k"] > 0)
    best = max(sens, key=lambda r: r["gain_vs_best_blanket_per_1k"])
    worst = min(sens, key=lambda r: r["gain_vs_best_blanket_per_1k"])
    w(f"**V × C 敏感性**：冠军 τ̂ 先在 Policy Valid 上分箱 + PAVA 校准为真实 uplift（02b 冻结）（e(X) 加权组间差），决策规则“V·τ̂ > C 才触达”。{len(sens)} 个 (V, C) 组合中有 {pos} 个优于最优一刀切策略；"
      f"最大提升出现在 V={best['value']}, C={best['cost']}（每千人 +{best['gain_vs_best_blanket_per_1k']:.2f}，触达 {pct(best['share_targeted'], 0)}），"
      f"最差为 V={worst['value']}, C={worst['cost']}（每千人 {worst['gain_vs_best_blanket_per_1k']:+.2f}）。")
    full = next(r for r in fr[champ] if abs(r["budget_frac"] - 1.0) < 1e-12)
    be = full["incremental"] / full["n_targeted"]                      # 盈亏平衡 C/V = 全量加权 ATE
    near = [r["gain_vs_best_blanket_per_1k"] for r in sens if 0.5 <= r["cost"] / r["value"] / be <= 2]
    far = [r["gain_vs_best_blanket_per_1k"] for r in sens if not 0.5 <= r["cost"] / r["value"] / be <= 2]
    if near and far:
        w(f"一刀切策略的盈亏平衡点是 C/V = 全量加权 ATE = {pct(be, 3)}（低于它全投更好，高于它全不投更好）。"
          f"C/V 在平衡点 0.5–2 倍以内的 {len(near)} 个组合，精准触达平均每千人多赚 {sum(near) / len(near):.2f}；"
          f"其余 {len(far)} 个组合平均 {sum(far) / len(far):.2f}——成本远低于平衡点时全投已接近最优，远高于时几乎没人值得投，模型的价值集中在平衡点附近。")
    w("")
    w(f"![vc]({IMGP}sensitivity_criteo_value_cost.png)\n")
    H = B["hillstrom_lp"]
    w(f"### 5.2 Hillstrom 多臂线性规划（毛利率 {H['margin']}，邮件成本 {H['arm_costs']}）\n")
    w(f"决策变量 x_(i,a) ∈ [0,1]，目标 max Σ (margin·τ̂_(i,a) − c_a)·x_(i,a)，约束 Σ c_a·x ≤ B、Σ_a x_(i,a) ≤ 1。"
      f"τ̂ 来自每臂各自的 X-Learner（结果 = spend，Model Valid 早停）；离线价值用 Test 上的 IPW 估计（相对不发邮件，设计概率 {[round(p, 3) for p in H['arm_probs']]}）。\n")
    tabH = H["table"]
    rows = []
    for b in cfg["budget"]["hillstrom"]["budget_fracs"]:
        r = {x["policy"]: x for x in tabH if abs(x["budget_frac"] - b) < 1e-12}
        rows.append([f"{b:.0%}", f"{r['lp']['predicted_objective']:.1f}", f"{r['greedy']['predicted_objective']:.1f}", f"{r['lagrangian']['predicted_objective']:.1f}",
                     f"{r['lp']['ipw_incremental_profit_per_customer'] * 1000:+.1f} ± {1.96 * r['lp']['se'] * 1000:.1f}",
                     f"{r['greedy']['ipw_incremental_profit_per_customer'] * 1000:+.1f} ± {1.96 * r['greedy']['se'] * 1000:.1f}",
                     f"{r['random_same_budget']['ipw_incremental_profit_per_customer'] * 1000:+.1f} ± {1.96 * r['random_same_budget']['se'] * 1000:.1f}",
                     (f"{r['uniform_random_same_budget']['ipw_incremental_profit_per_customer'] * 1000:+.1f} ± {1.96 * r['uniform_random_same_budget']['se'] * 1000:.1f}"
                      if "uniform_random_same_budget" in r else "—"),
                     pct(r["lp"]["emailed_share"], 0), int(r["lp"]["n_fractional"] or 0)])
    w(table(["预算", "LP 预测目标", "贪心预测目标", "对偶预测目标", "LP 实测（每千人, ±1.96SE）", "贪心实测",
             f"同预算随机（{H['random_policy_arm']}）实测", "同预算均匀随机实测", "LP 发信比例", "LP 分数解个数"], rows))
    w(f"\n同预算随机投放的参照臂（{H['random_policy_arm']}）{('由 02b 在 Policy Valid 上按实测净收益冻结' if 'random_policy_arm_rule' in H else '')}；"
      "均匀随机投放让每位客户以相同概率收到任一封邮件。两种随机策略的支出都只在期望意义上等于预算。")
    lp_rows = [x for x in tabH if x["policy"] == "lp"]
    lg_rows = {x["budget_frac"]: x for x in tabH if x["policy"] == "lagrangian"}
    rel_gap = max((r["predicted_objective"] - lg_rows[r["budget_frac"]]["predicted_objective"]) / r["predicted_objective"] for r in lp_rows)
    max_frac = max(int(r["n_fractional"] or 0) for r in lp_rows)
    w(f"\n- **约束与最优性**：所有预算下 LP 预测目标 {'≥' if H['lp_ge_greedy_all_budgets'] else '并非总是 ≥'} 贪心（最大领先 {max(H['lp_minus_greedy_objective'].values()):.1f}），"
      f"拉格朗日对偶解与 LP 的最大相对差距 {pct(rel_gap, 2)}（对偶给出整数解，差距来自最后一个装不下的用户），"
      f"LP 解中分数变量最多 {max_frac} 个（只有一个预算约束，顶点解至多让一个用户取分数值）。")
    w(f"- **一刀切对照**（每千人）：" + "；".join(f"{k.replace('all_', '全发 ')} {v['ipw_incremental_profit_per_customer'] * 1000:+.1f} ± {1.96 * v['se'] * 1000:.1f}" for k, v in H["blanket_policies"].items()) + "。")
    w(f"- **预测与实测的落差**：LP 的预测目标（模型认为能赚的钱）远高于 IPW 实测值，且 Test 仅 {intc(H['n_test_customers'])} 人、spend 重尾，实测置信区间普遍跨 0。"
      "也就是说，这里能确认的是**优化器正确**（约束满足、LP ≥ 贪心、对偶一致），**不能**确认 LP 分配在 Hillstrom 上的离线收益显著优于贪心或随机——见第 8 节。\n")
    w(f"![lp]({IMGP}lp_allocation_hillstrom.png)\n")
    w(f"![lpsens]({IMGP}sensitivity_hillstrom_lp.png)\n")

    DP = B.get("dual_and_pacing")
    if DP:
        sd, pc5, A5 = DP["static_dual"], DP["online_pacing"], DP["assumptions"]
        w("### 5.3 百万级离散预算分配的最优性证书与 24 时段在线 Pacing（Criteo Test）\n")
        w(f"**价值与成本**：v_i = V·τ̂_i（V = {A5['value_per_visit']}，τ̂ 为冠军得分经 Policy Valid 上加权分箱 + PAVA 校准后再做分段线性插值）；"
          f"触达成本按响应模型得分三分位分为 {sd['cost_tiers']}（切点在 Policy Valid 上冻结），以整数最小货币单位 {sd['cost_unit']} 计。"
          f"日预算 = {pct(A5['budget_frac'], 0)} × 全员触达总成本。目标是离散问题 max Σx_i(v_i − c_i)，Σc_i x_i ≤ B，x_i ∈ {{0, 1}}。\n")
        w("**为什么要证书**：按 v/c 装满预算只说明钱花完了；成本不同时它一般不是净收益最优。最小反例（`tests/test_optimality.py`）：预算 0.030，"
          "A（v 0.050，c 0.020）与 B（v 0.069，c 0.030），阈值法选 A 得净 0.030，枚举最优只选 B 得 0.039。"
          "因此对每次分配报告可行解给出的下界 L = Σx(v − c)、拉格朗日弱对偶上界 U(λ) = λB + Σmax(0, v − (1+λ)c) 与差距；"
          "补齐阶段放不下的用户跳过、后面更便宜的用户仍会被考虑，最后在阈值附近做只会变好的单点替换。\n")
        ce, ls_, mc, lc = sd["certificate"], sd["local_swap"], sd["milp_check"], sd["lp_check"]
        dd, dsw, ec5 = sd["dual"], sd["dual_swap"], sd["equal_cost_ranking"]
        w(table(["方法", "触达人数", "支出", "预测价值 Σv", "预测净收益 Σ(v−c)", "离线增量访问（加权）[95% CI]"], [
            [f"对偶阈值 + 跳过补齐（λ = {sd['lambda']:.3f}，{sd['iterations']} 次二分，{sd['seconds'] * 1000:.1f} ms）", intc(dd["n_treated"]), f"{dd['spend']:,.1f}",
             f"{dd['predicted_value']:,.1f}", f"{dd['predicted_net']:,.2f}", f"{intc(dd['incremental'])} [{intc(dd['incremental_ci_low'])}, {intc(dd['incremental_ci_high'])}]"],
            [f"+ 局部替换（{ls_['rounds']} 步，{ls_['seconds'] * 1000:.0f} ms）", intc(dsw["n_treated"]), f"{dsw['spend']:,.1f}",
             f"{dsw['predicted_value']:,.1f}", f"{dsw['predicted_net']:,.2f}", f"{intc(dsw['incremental'])} [{intc(dsw['incremental_ci_low'])}, {intc(dsw['incremental_ci_high'])}]"],
            ["等成本排序（忽略成本差异）", intc(ec5["n_treated"]), f"{ec5['spend']:,.1f}", f"{ec5['predicted_value']:,.1f}", f"{ec5['predicted_net']:,.2f}",
             f"{intc(ec5['incremental'])} [{intc(ec5['incremental_ci_low'])}, {intc(ec5['incremental_ci_high'])}]"]]))
        w(f"\n**证书**（全量 {intc(sd['n_users'])} 人）：可行净收益 L = {ce['lower_net']:,.3f}，对偶上界 U = {ce['upper_net']:,.3f}（λ = {ce['lambda_used']:.4f}），"
          f"绝对差 {ce['abs_gap']:.4f}、相对差 {pct_small(ce['rel_gap'])}，剩余预算 {ce['remaining_budget']:.3f}；证书计算 {ce['seconds'] * 1000:.1f} ms。"
          f"局部替换{'把净收益提高了 ' + format(ls_['gain_net'], '.4f') if ls_['rounds'] else '没有找到可行的改进'}。"
          f"{sd['timing_note']}。\n")
        w(f"**精确基准**：{intc(mc['n_users'])} 人子样本上 HiGHS 混合整数规划（相对 gap 收紧到 1e-9）的可行解 {mc['milp_objective']:.4f}"
          + (f"、MIP 对偶界 {mc['milp_dual_bound']:.4f}" if mc.get("milp_dual_bound") is not None else "")
          + f"（{mc['milp_seconds']:.2f} 秒，{mc['milp_status'].split('(')[-1].rstrip(')')}）；对偶阈值可行解 {mc['dual_lower']:.4f}、加局部替换 {mc['dual_swap_lower']:.4f}、"
          f"拉格朗日上界 {mc['dual_upper']:.4f}"
          + (f"，阈值解距 MIP 对偶界不超过 {mc['dual_gap_to_milp_bound']:.4f}" if mc.get("dual_gap_to_milp_bound") is not None else "")
          + f"（运行时断言：MILP 可行解 ≤ 拉格朗日上界，阈值可行解 ≤ MIP 对偶界）。{intc(lc['n_users'])} 人子样本上的 LP 松弛上界为 {lc['lp_relaxation']:.4f}"
          f"（{lc['note']}）。这些差距只说明本数据、本成本结构下的情形，不能外推到成本差异更大的场景。\n")
        rel5 = abs(dd["predicted_net"] / ec5["predicted_net"] - 1) if ec5["predicted_net"] else 0
        if rel5 < 0.005:
            w(f"在 {len(sd['cost_tiers'])} 档成本（最高 / 最低 = {max(sd['cost_tiers']) / min(sd['cost_tiers']):.1f} 倍）下，对偶与等成本排序的预测净收益几乎相同"
              f"（{(dd['predicted_net'] / ec5['predicted_net'] - 1) * 100:+.2f}%）——如实记录的中性结果：对偶的价值在于给出带证书的可行解与影子价格 λ，"
              "而不在于本场景的收益提升。\n")
        st5 = pc5["strategies"]
        w(f"**24 时段在线 Pacing（仿真）**：Policy Valid 作“前一日”，求静态阈值 λ0 = {pc5['lambda0_reference_day']:.3f} 与逐时段目标消耗曲线；"
          f"Test 作当日，用户按配置中的早晚双峰流量与晚高峰更高的人群质量分到 24 个时段（P(h|i) ∝ w_h·exp({A5['quality_tilt']}·u_i·s_h)）。"
          f"流量超预期的构造：{pc5['surge_mechanism']}（预测流量少 {pct(A5['traffic_surge'] - 1, 0)}，日预算 {pc5['budget_day']:,.1f}）。"
          f"事后离线基准 = 看到当日全部候选后运行同一阈值法的可行解（λ = {pc5['lambda_hindsight']:.3f}），**不是理论最优**；当日预测净收益的对偶上界为 {pc5['net_upper_bound']:,.2f}。\n")
        lab5 = {"static": "静态 λ0", "odg": f"在线对偶梯度（η = {A5['odg_eta']}）", "pid": f"PID（Kp/Ki/Kd = {A5['pid']['kp']}/{A5['pid']['ki']}/{A5['pid']['kd']}）",
                "hindsight": "事后离线基准"}
        hv = st5["hindsight"]["predicted_value"]
        w(table(["策略", "预算达成率", "耗尽时段", "预测价值 Σv（/ 基准）", "预测净收益（/ 净收益上界）", "离线增量访问（加权）[95% CI]"],
                [[lab5[k], pct(s5["attainment"], 1), "未耗尽" if s5["exhausted_hour"] is None else f"第 {s5['exhausted_hour']} 时",
                  f"{s5['predicted_value']:,.1f}（{pct(s5['predicted_value'] / hv, 1)}）", f"{s5['predicted_net']:,.1f}（{pct(s5['predicted_net'] / pc5['net_upper_bound'], 1)}）",
                  f"{intc(s5['incremental'])} [{intc(s5['incremental_ci_low'])}, {intc(s5['incremental_ci_high'])}]"] for k, s5 in st5.items()]))
        best_online = max(("odg", "pid"), key=lambda k: st5[k]["predicted_value"])
        w(f"\n预测价值之比描述的是这一个仿真日的相对表现；净收益上界针对预测净收益，两者分列。离线增量是 Test 上的估计，有抽样误差，"
          f"在线策略的离线增量偶尔高于事后基准也可能发生。本场景下{lab5[best_online]}的预测价值为基准的 {pct(st5[best_online]['predicted_value'] / hv, 1)}"
          + (f"，静态 λ0 在第 {st5['static']['exhausted_hour']} 时花光预算。" if st5["static"]["exhausted_hour"] is not None else "。") + "\n")
        w(f"![pacing]({IMGP}online_pacing_simulation.png)\n")
        SS = DP.get("stress")
        if SS:
            sm = pd_frame(SS["summary"])
            w(f"**压力测试矩阵**（`pacing_trials.csv`，{len(SS['scenarios'])} 个场景 × {SS['reps']} 次，共 {intc(SS['total_runs'])} 次运行，超预算 {SS['budget_violations']} 次）："
              f"从 Test 抽取 {intc(SS['pool_rows'])} 人的用户池，{SS['surge_mechanism']}；各算法共享同一轮到达流、成本与价值，控制器参数只用参考日确定。{SS['evaluation']}。\n")
            rows = []
            for scn in dict.fromkeys(r["scenario"] for r in SS["summary"]):
                cells = [scn]
                for stg in ("static", "odg", "pid"):
                    r = next(x for x in SS["summary"] if x["scenario"] == scn and x["strategy"] == stg)
                    cells.append("—" if r["value_ratio_mean"] is None else
                                 f"{pct(r['value_ratio_mean'], 1)} [{pct(r['value_ratio_p5'], 1)}, {pct(r['value_ratio_p95'], 1)}]，耗尽 {pct(r['early_exhaustion_prob'], 0)}")
                rows.append(cells)
            w(table(["场景", "静态 λ0：价值 / 基准 均值 [P5, P95]，提前耗尽概率", "在线对偶梯度", "PID"], rows))
            worst = min((r for r in SS["summary"] if r["strategy"] == "odg" and r["value_ratio_mean"] is not None), key=lambda r: r["value_ratio_mean"])
            np_rows = [r for r in SS["summary"] if r["scenario"] == "no_positive_value"]
            none_spent = bool(np_rows) and all(r["attainment_mean"] == 0 for r in np_rows)
            w(f"\n{'所有轮次都没有超预算' if SS['budget_violations'] == 0 else '出现超预算'}"
              + ("；无正收益场景下所有策略都不投放" if none_spent else "") + f"。在线对偶梯度表现最差的场景是 `{worst['scenario']}`（均值 {pct(worst['value_ratio_mean'], 1)}）"
              + ("——它跟踪的是参考日的消耗曲线，高质量流量换到别的时段时，控制器会按旧曲线把预算留给已经变差的时段，说明配速方案依赖历史曲线的代表性。" if "quality" in worst["scenario"] else "。")
              + "\n")
            w(f"![stress]({IMGP}pacing_stress.png)\n")

    # ------------------------------------------------------------ 6. A/B
    w("## 6. 线上灰度 A/B 与 CUPED（`06_online_ab_plan.py` → `ab_plan.json`）\n")
    pv = P["policy_values_ipw"]
    w(f"**估计量**：{P['policy_value_estimator']}。\n")
    w(table(["策略（Test 上 e(X) 加权 Hájek 估计）", "人群访问率", "SE"], [[k, pct(v["rate"], 3), pct(v["se"], 3)] for k, v in pv.items()]))
    w(f"\n冠军前 {P['gate']['budget_frac']:.0%} vs 响应模型前 {P['gate']['budget_frac']:.0%}：绝对差 {pp(abd['abs'], 3)}（95% CI {ci(abd['ci_low'] * 100, abd['ci_high'] * 100, lambda v: f'{v:+.3f}')} pp），"
      f"相对 {abd['relative'] * 100:+.2f}%。Test 每组 {intc(P['mde_for_test_size']['n_per_group'])} 人时的 MDE 为相对 {pct(P['mde_for_test_size']['mde_relative'], 1)}。\n")
    ec = P.get("estimator_check")
    if ec:
        w(f"**估计量核对（{ec['budget_frac']:.0%} 预算，`ab_plan.json → estimator_check`）**：\n")
        w(table(["策略", "e(X) 加权 Hájek（采用）", "常数 p 分层 Hájek", "常数 p 未归一化 HT（旧）", "相对不触达的增量", "P(π)·τ_w(π)（分解）",
                 "5.1 节加权增量 / N", "未加权组间差增量 / N", "距全部触达", "分位数规则 / 按比例分摊的触达比例"],
                [[LBL.get(k, k), pct(c["hajek_e"], 3), pct(c["hajek_constant_p"], 3), pct(c["ht_constant_p_old"], 3),
                  pp(c["increment_hajek_e"], 3), pp(c["increment_decomposed_e"], 3), pp(c["increment_frontier_05"], 3),
                  pp(c["increment_unweighted_diff_in_means"], 3),
                  f"{pp(c['gap_to_treat_all'], 3)}（SE {pp(c['gap_to_treat_all_se'], 3)}）",
                  f"{pct(c['share_selected_quantile_rule'], 3)} / {pct(c['share_selected_proportional'], 3)}"] for k, c in ec["policies"].items()]))
        at = ec["ate"]
        gap_max = max(abs(c["consistency_gap"]) for c in ec["policies"].values())
        old_over = [k for k, c in ec["policies"].items() if c["ht_constant_p_old"] > ec["treat_all"]["hajek_e"]]
        old_all = ec["treat_all"]["unweighted_treated_mean"]          # 旧口径下“全部触达”= 处理组均值
        bad_old = [r for r in scan if r["p_uplift_policy_ht_old"] > old_all or r["p_response_policy_ht_old"] > old_all]
        n_hi = sum(c["ht_constant_p_old"] > c["hajek_e"] for c in ec["policies"].values())
        w(f"\n- **旧估计量的问题**：未归一化 HT 用常数 P(T=1) 做权重，而交叉拟合倾向模型显示处理概率随 X 有微弱变化（可能来自子实验拼接，见 1.3 节）；"
          f"核对的 {len(ec['policies'])} 个策略中有 {n_hi} 个的旧估计高于 e(X) 加权估计。"
          + ("同一口径下自相矛盾的结果：" + "；".join(
              f"{r['budget_frac']:.0%} 预算时旧估计的冠军策略 {pct(r['p_uplift_policy_ht_old'], 3)}、响应模型策略 {pct(r['p_response_policy_ht_old'], 3)}"
              for r in bad_old) + f"，高于旧口径的“全部触达”{pct(old_all, 3)}——在没有显著负增益人群时这不可能成立。" if bad_old else "")
          + "新估计量按 e(X) 加权并在各臂内自归一化。")
        w(f"- **内部一致性**：V(π) − V(不触达) 与“触达比例 × 圈中人群 e(X) 加权组间差”的最大差距 {abs(gap_max) * 100:.4f} pp"
          f"（运行时断言阈值 {ec['assertions']['consistency_tol'] * 100:.3f} pp，规则 {ec['assertions'].get('consistency_tol_rule', '固定值')}：两边只差一个零均值的有限样本平衡项）；"
          "冠军无显著负分位时，所有预算下策略价值都不显著高于全部触达（同为运行时断言）。"
          f"按比例分摊后触达比例精确等于预算，而 `s >= quantile` 规则会把整组并列纳入。")
        pol = ec["policies"]
        rows_l = [[LBL.get(k, k), pct(c["level_from_frontier_05"], 3), f"{pct(c['hajek_e'], 3)}（{c['gap_to_frontier_05_hajek_e'] * 100:+.4f} pp）",
                   f"{pct(c['ht_constant_p_old'], 3)}（{c['gap_to_frontier_05_ht_old'] * 100:+.3f} pp）",
                   f"{(c['increment_unweighted_diff_in_means'] / c['increment_frontier_05'] - 1) * 100:+.0f}%"] for k, c in pol.items()]
        w(f"- **与 5.1 节的交叉核对**：5.1 节口径的人群访问率 = V(不触达) + 前沿增量 / N（增量直接读取 `budget_optimization.json`，V(不触达) = {pct(ec['treat_none']['hajek_e'], 3)}）。")
        w("\n" + table(["策略", "5.1 节口径访问率", "新估计（差）", "旧估计（差）", "未加权组间差相对加权增量"], rows_l))
        w(f"\n  新估计与 5.1 节口径的最大差距 {max(abs(c['gap_to_frontier_05_hajek_e']) for c in pol.values()) * 100:.4f} pp，"
          f"已作为运行时断言（阈值 {ec['assertions']['consistency_tol'] * 100:.2f} pp）；旧估计与该口径最多相差 {max((c['gap_to_frontier_05_ht_old'] for c in pol.values()), key=abs) * 100:+.3f} pp。"
          "最后一列是未加权组间差的增量估计相对加权估计的差异幅度；它衡量口径差异，不代表已知的偏差方向。")
        strat = at["stratified_by_e_quantiles"]
        w(f"- **对全量 ATE 的影响**：朴素组间差（即第 1 节的 ITT 口径）为 {pp(at['naive_diff_in_means'], 3)}，e(X) 加权 Hájek 为 {pp(at['hajek_e'], 3)}；"
          f"按 e(X) 分位数分层（" + "、".join(f"{k} 层 {pp(v, 3)}" for k, v in strat.items()) + "）越细越接近加权值。"
          "因此全报告的效应量（第 1 节并列的加权 ITT / LATE、第 3 节 Uplift@K 与分位表、第 4 节人群画像、5.1 / 5.3 节预算、本节策略价值）都用 e(X) 加权口径；"
          "只有排序指标 Qini / AUUC 沿用标准的未加权定义；"
          f"模型比较受影响较小：3.3 节 e(X) 加权 Qini 与原始 Qini 的排名相关 {ev['robustness_ipw_weighted_qini']['spearman_vs_unweighted']:.3f}，"
          f"冠军{'不变' if ev['robustness_ipw_weighted_qini']['champion_unchanged_among_uplift'] else '发生变化'}。\n")
    BTp = (PE or {}).get("bootstrap")
    if BTp:
        bp = BTp["budgets"].get(str(Bp)) or BTp["budgets"].get(Bp)
        qh = bp["hajek_recompute"]
        boot_note = (f"重算切点的 {intc(BTp['n_boot'])} 次配对 Bootstrap 给出的 Hájek 区间为 {ci(qh['ci_low'] * 100, qh['ci_high'] * 100, lambda v: f'{v:+.3f}')} pp，"
                     f"与线性化区间的结论{'一致' if BTp['agreement'][f'{Bp}:hajek']['same_conclusion'] else '不一致'}（第 7 节）。")
    else:
        boot_note = ""
    w(f"**主结果（`ab_plan.json → primary_result`）**：{primary_text(P)}。{boot_note}{TEST_SEEN_SHORT}冻结决策见 `frozen_policy.json`，选择日志见 `policy/{F['run_id']}/selection_log.csv`。\n")
    if scan:
        w("**探索性扫描**（不同触达预算下两种策略的离线差异，Test 上 e(X) 加权 Hájek，线性化配对 SE；逐项 95% CI，未做多重比较校正，不能替换主结果）：\n")
        w(table(["预算", "响应模型策略访问率", "冠军策略访问率", "绝对差 [95% CI]", "相对差", "检出该差异所需每组样本（t 检验 / CUPED）", "天数（t 检验 / CUPED）"],
                [[f"{r['budget_frac']:.0%}", pct(r["p_response_policy"], 3), pct(r["p_uplift_policy"], 3),
                  f"{pp(r['abs_diff'], 3)} {ci(r['ci_low'] * 100, r['ci_high'] * 100, lambda v: f'{v:+.3f}')}",
                  f"{r['relative'] * 100:+.2f}%",
                  f"{intc(r['n_per_group_for_expected'])} / {intc(r['n_per_group_for_expected_cuped'])}" if r["n_per_group_for_expected"] else "—",
                  f"{r['days_for_expected']:.0f} / {r['days_for_expected_cuped']:.0f}" if r["n_per_group_for_expected"] else "—"]
                 for r in scan]))
        sig_b = [f"{r['budget_frac']:.0%}" for r in scan if r["significant"]]
        rels = [r["relative"] for r in sorted(scan, key=lambda r: r["budget_frac"])]
        decreasing = all(a >= b for a, b in zip(rels, rels[1:]))
        w("\n" + (f"在 {'、'.join(sig_b)} 预算下差异的 CI 不含 0。" if sig_b else "所有预算下差异的 CI 都含 0。")
          + ("相对差随预算放宽单调收敛：预算越紧，两种策略选中的人群差别越大；预算放宽后两者都覆盖了大部分高增益人群。" if decreasing else "")
          + "这些数字是在 Test 上看到之后的探索：若要把上线预算改成扫描中最好的那一档，需要先在新的数据或预先设计的线上实验中独立复验，"
          "不能直接沿用这里的点估计规划样本量。\n")
    PL = P["planning"]
    VS = {"none": "无降方差", "conservative": "保守 CUPAC", "validation": "CUPAC（Policy Valid 估计）"}
    w(f"**实验规划（从业务最小有意义效果倒推）**：主指标 = {P['gate']['primary_metric']}，观察窗 {P['gate']['observation_window_days']} 天。"
      f"规划基准访问率取 Policy Valid 上 A 策略的 {pct(PL['p_baseline_policy_valid'], 3)}（Test 上实际为 {pct(PL['p_baseline_test'], 3)}）；"
      f"最低值得上线的相对提升设为 {pct(PL['min_worthwhile_rel'], 1)}（{PL['min_worthwhile_note']}）。"
      f"三种方差情景：无降方差、保守（兑现验证集估计的 {pct(PL['variance_scenarios']['conservative'] / max(PL['variance_scenarios']['validation'], 1e-12), 0)}）、"
      f"Policy Valid 估计的 {pct(PL['variance_scenarios']['validation'], 1)}。天数为固定分流下的完整天数（向上取整）。\n")
    by = {}
    for r in P["sample_size"]:
        by.setdefault(r["scenario"], {})[r["variance_scenario"]] = r
    rows = []
    for sc, d in by.items():
        r0 = next(iter(d.values()))
        if r0["status"] != "ok":
            rows.append([sc, f"{r0['mde_relative'] * 100:+.2f}%", "—", "—", "—", r0.get("reason", "")])
            continue
        rows.append([sc + ("（离线点估计，只作敏感性）" if "sensitivity" in sc else ""), f"{r0['mde_relative'] * 100:+.2f}%"]
                    + [f"{intc(d[v]['n_per_group'])} / {d[v]['days']} 天" for v in ("none", "conservative", "validation")]
                    + [f"{d['validation']['recommended_days']} 天"])
    w(table(["场景", "相对 MDE", f"每组样本 / 天数：{VS['none']}", VS["conservative"], VS["validation"], f"建议（≥ {P['gate']['min_days']} 天）"], rows))
    asm2 = P["assumptions"]
    sq, rp = PL["sequential"], PL["ramp_schedule"]
    w(f"\n假设：α = {asm2['alpha']}，功效 {asm2['power']}，每日可进实验 {intc(asm2['daily_eligible_users'])} 人，固定分流每组 {pct(asm2['traffic_share_per_arm'], 0)}。{PL['duration_note']}。\n")
    w(f"**序贯与放量**：预定 {sq['n_looks']} 次等信息间隔分析，O'Brien-Fleming 双侧边界 z = {', '.join(f'{z:.3f}' for z in sq['z_boundaries'])}"
      f"（蒙特卡洛 {intc(sq['sims'])} 次定常数 C = {sq['constant_C']:.3f}），最大样本量需放大 {sq['max_sample_inflation']:.3f} 倍，"
      f"即主情景每组 {intc(PL['n_per_group_with_sequential'])} 人。灰度 {' → '.join(f'{s['experiment_share']:.0%}' for s in rp['stages'])}（{rp['definition']}，"
      f"全局留出 {pct(rp['holdout_share'], 0)} 先扣除）：" + "；".join(f"第 {s['stage']} 档 {s['days']} 天、累计每组 {intc(s['cumulative_per_group'])} 人" for s in rp['stages'])
      + f"，合计 {rp['total_days']} 天{'' if rp['reaches_target'] else '（仍未达到目标样本）'}。\n")
    cu = P["cuped"]
    w(table(["CUPED 协变量（Policy Valid 上选定）", "θ*（Test）", "ρ（Test）", "调整前方差", "调整后方差", "Test 实际缩减", "Policy Valid 规划缩减"],
            [[k, f"{v['theta']:.4f}", f"{v['rho']:.4f}", f"{v['var_raw']:.6f}", f"{v['var_cuped']:.6f}", pct(v["variance_reduction"], 1),
              pct(cu["planned_variance_reduction"], 1)] for k, v in cu["covariates"].items()]))
    sims = cu["simulations"]
    sc_ = sims["scale"]
    for key, lab in (("target_mde", "目标 MDE"), ("half_mde", "半个 MDE")):
        sim = sims[key]
        w(f"\n蒙特卡洛 · {lab}（{sim['n_sims']} 次，每组 {intc(sim['n_per_group'])} 人，注入绝对效应 {pp(sim['effect_abs'], 4)}）：估计量方差缩减 {pct(sim['empirical_variance_reduction'], 1)}，"
          f"功效 {pct(sim['power_raw'], 1)} → {pct(sim['power_cuped'], 1)}；A/A 假阳性率 {pct(sim['aa_false_positive_raw'], 2)}（95% CI {ci(sim['aa_false_positive_raw_ci'][0] * 100, sim['aa_false_positive_raw_ci'][1] * 100, lambda v: f'{v:.2f}')}%）"
          f" vs CUPED {pct(sim['aa_false_positive_cuped'], 2)}（{ci(sim['aa_false_positive_cuped_ci'][0] * 100, sim['aa_false_positive_cuped_ci'][1] * 100, lambda v: f'{v:.2f}')}%）。")
    w(f"\n仿真规模：规划每组 {intc(sc_['planned_n_per_group'])} 人，实际仿真每组 {intc(sc_['simulated_n_per_group'])} 人"
      + ("（受 Test 规模限制，功效数字对应缩小后的样本，不等于规划样本下的功效）" if sc_["capped_by_test_size"] else "") + f"；结果池为 {sc_['outcome_pool']}。\n")
    w(f"![ab]({IMGP}ab_sample_size_cuped.png)\n")
    g = P["gate"]
    w("**灰度方案与门禁（预先声明）**：\n")
    w(f"- 随机化单位：{g['randomization_unit']}；分流：{g['bucketing']}。")
    w(f"- 实验组：A = {g['arms']['A_control_policy']}；B = {g['arms']['B_treatment_policy']}；{g['arms']['holdout']}。"
      f"三个比例分开记录：固定方案每组分流 {pct(g['allocation_fields']['per_group_share_fixed_plan'], 0)}、组内触达比例 {pct(g['allocation_fields']['within_group_targeting_share'], 0)}、全局留出 {pct(g['allocation_fields']['global_holdout_share'], 0)}。")
    w(f"- SRM 监控：{g['srm_check']['test']}；{g['srm_check']['action']}。")
    w(f"- 放量节奏：{' → '.join(f'{x:.0%}' for x in g['ramp_plan'])}（{g['ramp_definition']}）；{g['ramp_rule']}；最短 {g['min_days']} 天。")
    w(f"- 护栏指标：{'；'.join(g['guardrails'])}；{g['guardrail_rule']}。")
    w(f"- 防交叉污染：{'；'.join(g['contamination_control'])}。")
    w(f"- 决策规则：{g['decision_rule']}；{g['peeking']}。")
    w(f"- 停止条件：{'；'.join(g['stop_rules'])}；回滚：{g['rollback']}。\n")


    # ------------------------------------------------------------ 7. 估计器对照与识别诊断
    if PE:
        w("## 7. 估计器对照与识别诊断（`07_policy_evaluation.py` → `policy_evaluation.json`）\n")
        w(f"同一对策略（A = {LBL[PE['baseline']]} 前 B%，B = 冻结冠军 {LBL[PE['champion']]} 前 B%）、同一批 Test 用户上，并列三种估计："
          "**DM** 只用结果模型 m0 + π(m1 − m0)；**Hájek** 按策略质量与 1/e 自归一化（02b 冻结的主估计器）；"
          "**DR** 用 AIPW 增强结果 A1 = m1 + T(Y − m1)/e、A0 = m0 + (1 − T)(Y − m0)/(1 − e)，Δ = mean[(π_B − π_A)(A1 − A0)]。"
          "m0 / m1 / e 都是 02 交叉拟合、只在 Train 上拟合的样本外预测。SE 为独立行近似，未计入 nuisance 与策略选择的不确定性。\n")
        pr = PE["primary"]
        w(table(["估计器", "A 访问率", "B 访问率", "差值 B − A [95% CI]", "相对", "增量访问（× N）"],
                [[{"dm": "DM", "hajek": "Hájek（主）", "dr": "DR（AIPW）"}[k], pct(r["value_a"], 3), pct(r["value_b"], 3),
                  f"{pp(r['delta'], 3)} {ci(r['ci_low'] * 100, r['ci_high'] * 100, lambda v: f'{v:+.3f}')}",
                  f"{r['relative_delta'] * 100:+.2f}%" if r.get("relative_delta") is not None else "—", f"{r['incremental_count']:+,.0f}"]
                 for k, r in pr.items() if r.get("status") == "ok"]))
        dv = PE["dr_vs_hajek_primary"]
        w(f"\n冻结的 {PE['budget_frac']:.0%} 预算下，DR 与 Hájek 的点估计相差 {pp(dv['diff'], 4)}，方向{'一致' if dv['same_sign'] else '相反'}"
          + ("，两者的区间都覆盖 0" if dv["both_ci_cover_zero"] else "") + "。DM 的区间明显更窄，因为它不含结果噪声、只反映结果模型自身的判断，"
          "外推偏差无法从它的 SE 中看出。运行时恒等式：同一策略自比差值 = "
          f"{PE['identities']['self_comparison_delta']}、SE = {PE['identities']['self_comparison_se']}；DR 的全投 − 全不投 = {pp(PE['identities']['dr_all_minus_none'], 4)}，"
          f"与 AIPW 平均效应 {pp(PE['identities']['aipw_ate'], 4)} 一致。\n")
        w(f"![estimators]({IMGP}policy_value_estimators.png)\n")
        BTr = PE.get("bootstrap")
        if BTr:
            ME = {"linearized": "线性化（主口径）", "recompute": "Bootstrap·重算切点", "fixed": "Bootstrap·固定阈值"}
            w(f"**区间口径对照**（`policy_value_bootstrap.csv`）：主结果的区间按 02b 冻结的口径用影响函数线性化，策略视为固定。"
              f"这里另做 {intc(BTr['n_boot'])} 次配对 Bootstrap（同一组重抽样用于两种策略与所有预算，每次约 {BTr['seconds_per_rep']:.2f} 秒），分两种部署口径："
              "“重算切点”在每次重抽样后对两个模型分别重算前 B% 的切点与并列份额，对应每批用户内选前 B%；"
              "“固定阈值”保持全样本上的选中概率，对应按固定分数阈值投放，并记录触达率漂移。两者都只作敏感性检查，不替换主结果。\n")
            rows_b = []
            for b in PE["budgets"]:
                bb = BTr["budgets"][str(b)] if str(b) in BTr["budgets"] else BTr["budgets"][b]
                for est in ("hajek", "dr"):
                    lin = next(r for r in PE["reconciliation"] if r["budget_frac"] == b)
                    lse = lin[f"population_{est}_diff_se"] / lin["n_users"]
                    ld = lin[f"population_{est}_diff"] / lin["n_users"]
                    cells = [f"{b:.0%}" + (" ★" if abs(b - PE["budget_frac"]) < 1e-12 else ""), {"hajek": "Hájek", "dr": "DR"}[est],
                             f"{pp(ld, 3)} {ci((ld - 1.96 * lse) * 100, (ld + 1.96 * lse) * 100, lambda v: f'{v:+.3f}')}"]
                    for bm in ("recompute", "fixed"):          # 不能叫 mode：会覆盖运行模式，后文附录与负结果会静默消失
                        q = bb[f"{est}_{bm}"]
                        cells.append(f"{ci(q['ci_low'] * 100, q['ci_high'] * 100, lambda v: f'{v:+.3f}')}（SD/线性化 SE = {q['sd'] / lse:.2f}）")
                    sh = bb["share_fixed_b"]
                    cells.append(f"{pct(sh['p05'], 2)} – {pct(sh['p95'], 2)}" if est == "hajek" else "")
                    rows_b.append(cells)
            w(table(["预算", "估计器", f"{ME['linearized']} 差值 [95% CI, pp]", f"{ME['recompute']} [95% CI]", f"{ME['fixed']} [95% CI]",
                     "固定阈值下冠军策略的触达率 P5–P95"], rows_b))
            agr = BTr["agreement"]
            diff_k = [k for k, v in agr.items() if not v["same_conclusion"]]
            ratios = [v["sd_ratio_recompute_vs_linearized"] for v in agr.values() if v.get("sd_ratio_recompute_vs_linearized")]
            w(f"\n三种区间{'对所有预算与估计器给出相同的结论（是否覆盖 0）' if not diff_k else '在以下组合上结论不同：' + '、'.join(diff_k)}；"
              f"Bootstrap 百分位端点的蒙特卡洛半宽最大 {pp(BTr['max_ci_mc_halfwidth'], 4)}。"
              + (f"重算切点的 SD 与线性化 SE 之比在 {min(ratios):.2f}–{max(ratios):.2f} 之间，"
                 + ("接近 1，说明切点的重估计对不确定性的贡献很小；" if 0.8 <= min(ratios) and max(ratios) <= 1.25
                    else "与 1 有明显差距，说明把策略当作固定会低估或高估不确定性；") if ratios else "")
              + "固定阈值下触达率的漂移范围就是按分数阈值上线时预算的抽样波动。\n")
        w("**两种绝对增量口径对账**（`estimator_reconciliation.csv`）：前沿口径 = 各策略触达人群内的自归一化组间差 × 触达人数，"
          "总体口径 = 全体用户访问率差 × N。两者的子群与分母不同，有限样本中不保证相等；不要用一种口径的点值配另一种口径的区间。\n")
        w(table(["预算", "角色", "前沿口径 B − A [±1.96 SE]", "总体 Hájek B − A [±1.96 SE]", "总体 DR B − A [±1.96 SE]", "前沿 − 总体 Hájek"],
                [[f"{r['budget_frac']:.0%}", "主" if r["role"] == "primary" else "探索",
                  f"{r['frontier_diff']:+,.0f} ± {1.96 * r['frontier_diff_se']:,.0f}", f"{r['population_hajek_diff']:+,.0f} ± {1.96 * r['population_hajek_diff_se']:,.0f}",
                  f"{r['population_dr_diff']:+,.0f} ± {1.96 * r['population_dr_diff_se']:,.0f}", f"{r['frontier_minus_population_hajek']:+,.0f}"]
                 for r in PE["reconciliation"]]))
        dg = PE["diagnostics"]
        ov, bl, dis = dg["overlap"], dg["balance"], dg["disagreement_primary"]
        w(f"\n**识别诊断**：")
        w(f"- 重叠性：原始 e(X) 在处理组的 0.1% / 99.9% 分位为 {num(ov['treated']['e_quantiles']['0.001'])} / {num(ov['treated']['e_quantiles']['0.999'])}，"
          f"对照组为 {num(ov['control']['e_quantiles']['0.001'])} / {num(ov['control']['e_quantiles']['0.999'])}；裁剪到 {ov['clip']} 的比例 {pct_small(ov['clipped_share'])}。"
          f"对照组最大权重 {ov['control']['max_weight']:.1f}，前 1% 权重占 {pct(ov['control']['top1pct_weight_share'], 1)}，有效样本量为名义的 {pct(ov['control']['ess_ratio'], 1)}。")
        w(f"- 平衡：加权前最大 |SMD| = {num(bl['max_abs_smd_raw'])}，按 e(X) 加权后 {num(bl['max_abs_smd_weighted'])}；"
          f"{bl['n_features_worse_after_weighting']} 个特征加权后 |SMD| 反而变大。")
        w(f"- 决策不一致人群：两种策略在 {pct(dis['share_users'], 1)} 的用户上做出不同决策（处理组 {intc(dis['n_treated'])} 人、对照组 {intc(dis['n_control'])} 人，"
          f"对照部分的有效样本量 {intc(dis.get('ess_control', 0))}）；策略差只来自这部分用户。")
        ps = PE["propensity_sensitivity"]
        rg = ps["primary_budget_range"]
        w(f"- 倾向模型敏感性（常数 / 逻辑回归 / LightGBM × 裁剪 [0.01, 0.99]、[0.05, 0.95]、[0.10, 0.90]，`propensity_sensitivity.csv`）：主预算下 Hájek 差值在 "
          f"{pp(rg['hajek'][0], 4)} 到 {pp(rg['hajek'][1], 4)} 之间，DR 在 {pp(rg['dr'][0], 4)} 到 {pp(rg['dr'][1], 4)} 之间"
          f"（{'方向全部一致' if max(ps['sign_classes_at_primary'].values()) == 1 else '不同设定下方向不一致'}）；全量 ATE 的 Hájek 估计在 "
          f"{pp(ps['ate_range']['hajek'][0], 3)}–{pp(ps['ate_range']['hajek'][1], 3)}，AIPW 在 {pp(ps['ate_range']['aipw'][0], 3)}–{pp(ps['ate_range']['aipw'][1], 3)}。"
          "常数倾向对应“当作单一 RCT”，与加权口径的差距说明结论对调整方法敏感；但仅凭这些数字不能把差异全部归因于子实验分配率，"
          "公开数据经过非均匀子抽样、原始增量水平无法从中推出 [2]，加权值也不是已知真值。")
        lt = PE["late_check"]["weighted_e_hat"]
        w(f"- LATE 专项（同一 e(X) 权重、同一 Test 人群）：资格对访问的 ITT = {pp(lt['itt'], 3)}，对实际曝光的一阶段 = {pct(lt['first_stage'], 2)}（z = {lt['first_stage_z']:.0f}）"
          + (f"，Wald 比值 = {pp(lt['late'])}（95% CI {ci(lt['late_ci'][0] * 100, lt['late_ci'][1] * 100, lambda v: f'{v:.2f}')} pp）。" if lt.get("late") is not None else "，一阶段不显著，不报告比值。")
          + "相关性与单调性（单边不依从）有数据支持；排除限制与无干扰无法用数据检验；依从者效应不能外推到全部用户。\n")

    # ------------------------------------------------------------ 8. 负结果
    w("## 8. 负结果与方法局限（如实记录）\n")
    items = []
    if not (vs.get("response", {}).get("significant_holm") and vs["response"]["diff_observed"] > 0):
        items.append(f"**Uplift 模型没有显著打败响应模型（visit）**：冠军 − Response 的 ΔQini = {num(resp_vs['diff_observed'])}，Holm p = {pholm(resp_vs)}。"
                     f"在 Criteo 上访问倾向与广告增量高度正相关（响应模型前 20% 实测 uplift {pp(wa['response_top']['uplift'], 3)}，冠军前 20% 为 {pp(wa['uplift_top']['uplift'], 3)}），"
                     "因此“按响应率投放”在 visit 上并不像教科书里那样浪费。Uplift 建模的价值需要靠上线 A/B 而非离线点估计证明。")
    if abd["ci_low"] <= 0:
        sig_scan = [r for r in P.get("exploratory_results", []) if r["significant"]]
        n_main = next((r["n_per_group"] for r in P["sample_size"] if r["scenario"] == "offline_primary_sensitivity" and r["variance_scenario"] == "none"), None)
        items.append(f"**冻结预算下冠军策略的离线提升不显著**：{Bp:.0%} 预算时相对响应模型策略为 {abd['relative'] * 100:+.2f}%（CI 跨 0）"
                     + (f"，若真实提升就是这个点估计，检出它需要每组 {intc(n_main)} 人" if n_main else "")
                     + (f"；探索性扫描里只有 {'、'.join(f'{r['budget_frac']:.0%}' for r in sig_scan)} 预算的差异 CI 不含 0（最大 {max(r['relative'] for r in sig_scan) * 100:+.2f}%），"
                        "但那是看过 Test 后挑出来的，需独立复验。" if sig_scan else "；所有扫描预算下差异都不显著。")
                     + "第 6 节的 +5% / +10% / +15% 只是“可检测的门槛”，不是预期效果。")
    items.append(f"**这份 Test 不是全新的确认集**：{TEST_SEEN}")
    if PE and PE.get("bootstrap") and not PE["bootstrap"]["all_same_conclusion"]:
        dk = [k for k, v in PE["bootstrap"]["agreement"].items() if not v["same_conclusion"]]
        items.append(f"**区间口径影响结论**：线性化区间与 Bootstrap（重算切点 / 固定阈值）区间在 {'、'.join(dk)} 上对“是否覆盖 0”的判断不同；"
                     "主结果按冻结的线性化口径报告，这些组合的结论应视为不稳健。")
    if PE:
        ph, pd_ = PE["primary"]["hajek"], PE["primary"]["dr"]
        sig_h, sig_d = ph["ci_low"] > 0 or ph["ci_high"] < 0, pd_["ci_low"] > 0 or pd_["ci_high"] < 0
        if (ph["delta"] > 0) != (pd_["delta"] > 0) or sig_h != sig_d:
            items.append(f"**DR 与 Hájek 的结论不一致**：冻结预算下 Hájek 差值 {pp(ph['delta'], 3)}（{'显著' if sig_h else '不显著'}），"
                         f"DR {pp(pd_['delta'], 3)}（{'显著' if sig_d else '不显著'}）。主估计器在看到 Test 之前已冻结为 Hájek，结论按它报告；"
                         "两者的分歧说明结果模型或倾向模型至少有一个设定不够好，需要在新数据上复验。")
    if champ != best_test:
        items.append(f"**冠军选择的赢家诅咒**：Model Valid 上冻结的 {LBL[champ]} 在 Test 上排第 {ranked.index(champ) + 1}，Test 最高的是 {LBL[best_test]}；"
                     "两者差异 " + (f"Holm p = {pholm(vs[best_test])}，{sig(vs[best_test]['p_holm'])}。" if best_test in vs else "见 3.1 表。")
                     + " 单次验证集点估计选模存在噪声，生产上应结合 Bootstrap CI 选择更简单 / 更稳定的模型。")
    s_tab = ev["test"]["s_learner"]
    if s_tab["qini"] >= max(ev["test"][m]["qini"] for m in models) - 1e-12 or ranked.index("s_learner") < 3:
        items.append(f"**S-Learner 收缩并未拖累排序**：尽管 `treatment` 只占 {pct(s_share or 0, 1)} 的分裂、τ̂ 被压缩，S-Learner 的 Test Qini 仍排第 {ranked.index('s_learner') + 1}（{num(s_tab['qini'])}），"
                     f"分位 Spearman {s_tab['decile_spearman']:+.3f}。收缩影响的是 τ̂ 的**绝对量级**（不能直接用于 V·τ̂ > C 决策，需校准），而不一定是排序。")
    ns_c = [LBL[m] for m, v in vsc.items() if not v["significant_holm"]]
    worse_c = [LBL[m] for m, v in vsc.items() if v["significant_holm"] and v["diff_observed"] < 0]
    better_c = [LBL[m] for m, v in vsc.items() if v["significant_holm"] and v["diff_observed"] > 0]
    ratio_c = sum(v['conversion_qini_ci_width'] for v in vc.values()) / sum(v['visit_qini_ci_width'] for v in vc.values())
    rq, cq = evs["test"].get("response", {}).get("qini"), evs["test"][evs["champion"]]["qini"]
    parts_c = ([f"显著劣于 {'、'.join(worse_c)}"] if worse_c else []) + ([f"显著优于 {'、'.join(better_c)}"] if better_c else []) \
        + ([f"与 {'、'.join(ns_c)} 无显著差异"] if ns_c else [])
    items.append(f"**稀疏 conversion 的方差与选模噪声**：见 3.4，Qini CI 宽度约为 visit 的 {ratio_c:.1f} 倍；Model Valid 上冻结的 conversion 冠军（{LBL[evs['champion']]}）"
                 f"在 Test 上{'，'.join(parts_c)}（Holm 校正）。"
                 + (f"Response 模型的 Test Qini（{num(rq)}）{'高于' if rq > cq else '低于'}冠军（{num(cq)}）。" if rq is not None and evs["champion"] != "response" else "")
                 + f"Model / Policy Valid 各自只有几百个对照组转化事件，单次验证集选模在这里明显失效；conversion 上要分辨模型需要比 visit 大约 {ratio_c ** 2:.0f} 倍的样本。")
    if "causal_forest" in mt["models"]:
        cf = mt["models"]["causal_forest"]
        trees = [m for m in models if m not in ("causal_forest", "dragonnet")]
        items.append(f"**因果森林的计算瓶颈**：GRF 只用了 {pct(cf['subsample_ratio'], 1)} 的训练数据就耗时 {cf['fit_seconds']:.0f} 秒，"
                     f"而 LightGBM 元学习器用全量数据只需 {min(mt['models'][m]['fit_seconds'] for m in trees):.0f}–{max(mt['models'][m]['fit_seconds'] for m in trees):.0f} 秒。"
                     "另外，LightGBM 的 OpenMP 线程默认会自旋等待，可能抢占 econml 的 joblib 并行；所有入口统一设置 `OMP_WAIT_POLICY=PASSIVE`"
                     + bench_text(ROOT / "artifacts" / "engineering_benchmark.json"))
    if neg["n"] > 0 and not neg["ci_high"] < 0:
        items.append(f"**没有找到真实的 Sleeping Dogs**：模型标出的负增益人群实测 uplift 不显著为负（{pp(neg['uplift'], 3)}）。")
    items.append("**Hillstrom LP 的离线收益不可分辨**：见 5.2，测试集小、spend 重尾，IPW 置信区间跨 0；LP 相对贪心 / 随机的优势只体现在“预测目标”上。")
    if "dragonnet" in mt["models"] and "dragonnet_vs_x_learner" in ev["bootstrap"]["planned_comparisons"]:
        d = ev["bootstrap"]["planned_comparisons"]["dragonnet_vs_x_learner"]["qini"]
        dn, xl = mt["models"]["dragonnet"], mt["models"]["x_learner"]
        ate_ref = ev.get("test_ate_weighted", ev["test_ate"])
        cal = {m: mt["models"][m]["test_score_stats"]["mean"] - ate_ref for m in ("dragonnet", "x_learner")}
        verdict = ("显著优于" if d["diff_observed"] > 0 else "显著劣于") if d["p_value"] < ALPHA else "没有显著优于"
        items.append(f"**深度因果网络在 12 维稠密表格上{verdict}树模型元学习器**：DragonNet − X-Learner 的 ΔQini = {d['diff_observed']:+.4f}（p = {pval(d['p_value'])}），"
                     f"训练 {dn['train_seconds']:.0f} 秒（`{dn['device']}`）。整体校准上，τ̂ 均值减去 e(X) 加权 ATE：DragonNet {pp(cal['dragonnet'], 3)}，X-Learner {pp(cal['x_learner'], 3)}。"
                     + ("本次数据、模型和训练配置下，未观察到 DragonNet 相对 X-Learner 的显著 Qini 优势，这不等于深度表征在其他配置下没有价值；"
                        if not (d["p_value"] < ALPHA and d["diff_observed"] > 0) else "该优势只在本次数据、模型和训练配置下观察到；") +
                     "DragonNet 的优势在于高维稀疏 ID / 序列特征的 Embedding、多处理臂共享表征与端到端联合训练，这些场景本数据无法检验。"
                     "另外 MPS 上的浮点运算不保证逐位可复现，重跑的 Valid Qini 可能有小幅波动。")
    RBp = ROOT / "artifacts" / ("dev" if mode == "full" else mode) / "robustness.json"
    if RBp.exists():
        RB_ = load_json(RBp)
        for kind, sm in RB_["summary"].items():
            best_q = max(sm["test_qini_mean"], key=sm["test_qini_mean"].get)
            if sm["dr_positive_share"] < 0.5 or best_q == "response":
                items.append(f"**多种子稳定性（{RB_['_meta']['mode']}，{'训练种子' if kind == 'training_seed' else '切分种子'}）不支持冻结预算下的提升**："
                             f"每轮重新选出的冠军在 {len(RB_['seeds'])} 次运行中 DR 差值为正的比例 {pct(sm['dr_positive_share'], 0)}（范围 {pp(sm['dr_diff_range'][0], 3)} – {pp(sm['dr_diff_range'][1], 3)}），"
                             f"Test Qini 均值最高的是 {LBL.get(best_q, best_q)}；冠军频次 " + "、".join(f"{LBL.get(k, k)} ×{v}" for k, v in sm["champion_counts"].items()) + "。")
    SS = (B.get("dual_and_pacing") or {}).get("stress")
    if SS:
        wq = [r for r in SS["summary"] if r["strategy"] == "odg" and r["value_ratio_mean"] is not None]
        wq = min(wq, key=lambda r: r["value_ratio_mean"]) if wq else None
        if wq and wq["value_ratio_mean"] < 0.9:
            items.append(f"**在线对偶梯度在不利场景下明显退化**：压力测试 `{wq['scenario']}` 中它的预测价值只有事后基准的 {pct(wq['value_ratio_mean'], 1)}"
                         f"（P5 {pct(wq['value_ratio_p5'], 1)}）。配速依赖参考日消耗曲线的代表性，上线前需要按日内质量变化更新目标曲线或加入实时质量估计。")
    if "dual_and_pacing" in B:
        items.append("**Pacing 结论来自仿真**：24 时段的流量曲线、人群质量倾斜与 25% 的流量超预期都是 `config.yaml` 中声明的构造，不是 Criteo 的真实到达时间；"
                     "它验证的是控制方法在“流量超预期 + 日内质量波动”下的相对表现，绝对收益数字不能外推到真实投放。")
    if ate_w:
        av = P["estimator_check"].get("ate_valid")
        items.append(f"**朴素与加权 ITT 差距大，且无法判断哪一个更接近真值**：交叉拟合倾向模型显示处理概率随 X 有微弱变化（可能来自子实验拼接），"
                     f"Test 上朴素组间差 {pp(ate_w['naive_diff_in_means'], 3)} "
                     f"与 e(X) 加权的 {pp(ate_w['hajek_e'], 3)} 相差 {pp(ate_w['naive_diff_in_means'] - ate_w['hajek_e'], 3)}"
                     + (f"；Policy Valid 上同样如此（{pp(av['naive_diff_in_means'], 3)} vs {pp(av['hajek_e'], 3)}）。" if av else "。"))
        pol_ec = P["estimator_check"]["policies"]
        ht_gap = max(c["ht_constant_p_old"] - c["hajek_e"] for c in pol_ec.values())
        items[-1] += ("因此全报告的效应量统一采用 e(X) 加权口径（第 1 节同时列出朴素组间差以便对照），排序指标 Qini / AUUC 沿用未加权定义并在 3.3 节给出加权版。"
                      "代价是结论依赖 e(X) 模型设定正确，且 SE 未计入 e(X) 的估计误差；公开数据经过非均匀子抽样 [2]，加权值同样不是原始业务的真实增量。"
                      f"第 6 节旧版用常数 p 的未归一化 HT 估计策略价值，核对预算下比加权估计最多高 {pp(ht_gap, 3)}，"
                      "已改为 e(X) 加权 Hájek，并加了一致性与“不高于全部触达”的运行时断言。")
    items.append("**LATE 的外推性**：LATE 只描述依从者；投放决策依据的是 ITT 口径的 CATE。若要优化“曝光后的效果”，需要竞价 / 曝光层面的额外实验。")
    for i, it in enumerate(items, 1):
        w(f"{i}. {it}")
    w("")

    # ------------------------------------------------------------ 8. 复现
    RB_path = ROOT / "artifacts" / ("dev" if mode == "full" else mode) / "robustness.json"
    if RB_path.exists():
        RB = load_json(RB_path)
        w(f"## 附录 A. 稳定性（`08_robustness.py --{RB['_meta']['mode']}` → `artifacts/{RB['_meta']['mode']}/robustness.json`）\n")
        w(f"在 {intc(RB['n_rows'])} 行{'开发' if RB['_meta']['mode'] == 'dev' else ''}样本上拆开两类随机性（种子 {RB['seeds']}，模型 {', '.join(LBL.get(m, m) for m in RB['models'])}，{RB['device']}）："
          "训练稳定性只换模型种子（同一切分），切分稳定性换切分种子重新划分四段；两者都按同一规则在 Model Valid 上选冠军，"
          f"在各自的 Test 上报告冻结预算 {RB['budget_frac']:.0%} 下冠军 − 响应模型的差值。{RB['note']}\n")
        rows = []
        for kind, sm in RB["summary"].items():
            rows.append([{"training_seed": "训练种子", "split_seed": "切分种子"}[kind],
                         "、".join(f"{LBL.get(k, k)} ×{v}" for k, v in sm["champion_counts"].items()),
                         f"{pp(sm['hajek_diff_range'][0], 3)} – {pp(sm['hajek_diff_range'][1], 3)}（为正 {pct(sm['hajek_positive_share'], 0)}）",
                         f"{pp(sm['dr_diff_range'][0], 3)} – {pp(sm['dr_diff_range'][1], 3)}（为正 {pct(sm['dr_positive_share'], 0)}）",
                         "、".join(f"{LBL.get(k, k)} {sm['test_qini_mean'][k]:.4f}±{sm['test_qini_sd'][k]:.4f}" for k in sm["test_qini_mean"]),
                         "、".join(f"{a:.0f}% ×{b}" for a, b in ((float(k) * 100, v) for k, v in sm["budget_select_on_validation_counts"].items()))])
        w(table(["随机性来源", "冠军频次", "Hájek 差值范围", "DR 差值范围", "Test Qini 均值±标准差", "select_on_validation 会选的预算"], rows))
        ts = RB["summary"].get("training_seed", {})
        if "top_overlap_min" in ts:
            w(f"\n只换训练种子时，各模型前 {RB['budget_frac']:.0%} 人群与种子 {RB['seeds'][0]} 的最小期望重合度："
              + "、".join(f"{LBL.get(k, k)} {pct(v, 1)}" for k, v in ts["top_overlap_min"].items()) + "。")
        w(f"\n![seeds]({'../artifacts/' + RB['_meta']['mode'] + '/' if mode == 'full' else ''}robustness_seeds.png)\n")
        FC = RB.get("fixed_model_comparison")
        if FC:
            w("**固定模型与轮次冠军对照**（`seed_model_comparison.csv`）：上表比较的是“每轮重新选出的冠军”，它在不同轮次是不同的模型，不能当作 X-Learner 的稳定性。"
              "因此在同一轮、同一批预测上，把固定的 X / T / DR-Learner 也分别与 Response 比较（冻结的人数预算，DR）：\n")
            rows = []
            for kind, g in FC.items():
                for k, v in g.items():
                    nm = LBL.get(k.split(":")[1], k) + "（固定）" if k.startswith("fixed:") else "轮次冠军（" + "、".join(f"{LBL.get(a, a)} ×{b}" for a, b in v["champion_counts"].items()) + "）"
                    rows.append([{"training_seed": "训练种子", "split_seed": "切分种子"}[kind], nm, f"{v['dr_diff_mean'] * 100:+.3f} {ci(v['dr_diff_min'] * 100, v['dr_diff_max'] * 100, lambda x: f'{x:+.3f}')}",
                                 f"{v['dr_positive']} / {v['runs']}", f"{v['ci_crosses_zero']} / {v['runs']}", f"{v['qini_diff_mean']:+.4f}", pct(v["overlap_mean"], 1)])
            w(table(["随机性来源", "模型", "DR 差均值 [最小, 最大]（pp）", "点估计为正的轮数", "95% 区间跨 0 的轮数", "平均 ΔQini", "与 Response 名单重合"], rows))
            X, C = [g["fixed:x_learner"] for g in FC.values() if "fixed:x_learner" in g], [g["round_champion"] for g in FC.values() if "round_champion" in g]
            tot = lambda rs, k: sum(r[k] for r in rs)       # noqa: E731
            xq, xd, nx, nc = [r["qini_diff_mean"] for r in X], [r["dr_diff_mean"] for r in X], tot(X, "runs"), tot(C, "runs")
            w(f"\n逐轮重新选出的冠军在 {nc} 次运行中有 {nc - tot(C, 'dr_positive')} 次点估计为负，{tot(C, 'ci_crosses_zero')} 次区间跨 0。"
              f"固定 X-Learner 在 {nx} 次运行中有 {tot(X, 'dr_positive')} 次点估计为正，{tot(X, 'ci_crosses_zero')} 次区间跨 0，两类种子下的平均差为 "
              + "、".join(f"{v * 100:+.3f} pp" for v in xd) + "。两者是不同的问题，不能互相替代。"
              + (f"在 {intc(RB['n_rows'])} 行样本上，固定 X-Learner 相对 Response 的 Qini 优势也没有出现（平均 ΔQini {min(xq):+.4f} 到 {max(xq):+.4f}）。" if max(xq) < 0 else "")
              + "Dev 与全量在训练规模、样本和切分上都不同，本项目没有做训练规模的学习曲线，不能把差异单独归因于训练规模。"
              "各轮重复使用同一批原始样本，因此这既不是多次独立失败，也不能推断全量 X-Learner 有害。\n")
    acc_ids = {n: d.name for n, d in accepted_analyses(art).items()}
    app = v21_appendix(art, IMGP)
    if app:
        w(app)
    w("## 9. 复现与产物索引\n")
    w("分三条路径，按手头有什么选择；命令里的编号一律取自产物或命令输出，不手抄。\n")
    w("**1. 核验已有产物**（克隆仓库即可，不需要数据，不训练）\n")
    w("```bash\nconda env create -f environment.yml && conda activate uplift\npytest -q\npython scripts/check_artifacts.py --full\npython scripts/archive_run.py --full --verify-only\n"
      "SNAP=$(python -c 'import json; print(json.load(open(\"artifacts/archive/full/LATEST_release.json\"))[\"snapshot_id\"])')\n"
      "python scripts/archive_run.py --full --verify-snapshot \"$SNAP\"   # 清单与工作区一致；副本只在生成归档的机器上，用 --verify-copy 核对\n```\n")
    if acc_ids:
        w("**2. 复用冻结预测重算 09 与 10**（需要 `data/` 下原父运行的切分与逐行预测，不重新训练）\n")
        w("```bash\n" + "".join(f"python scripts/check_replay_inputs.py --full --against {i}   # {n} 的输入与当前文件相同\n" for n, i in acc_ids.items())
          + "bash scripts/run_analyses.sh --full   # 09 → 10 → 接受 → 重建报告 → 发布并核对副本；编号取自脚本输出\n```\n")
    w("**3. 完整训练**（需要 Criteo 与 Hillstrom 原始数据；耗时见下表，结果会得到新的父运行编号）\n")
    w("```bash\nbash scripts/run_all.sh --dev && python experiments/08_robustness.py --dev   # 附录 A\n"
      "bash scripts/run_all.sh --full\nbash scripts/run_analyses.sh --full             # 附录 B、C\n```\n")
    w(table(["阶段", "耗时（秒）", "峰值内存（GB）"], [[k, f"{v['seconds']:.0f}", f"{v['peak_rss_gb']:.2f}"] for k, v in R["stages"].items()]))
    w("\n| 产物 | 内容 |\n|---|---|\n"
      "| `rct_audit.json` | SRM、SMD/KS、ITT、LATE、依从者分解、切分核查、Hillstrom 审计 |\n"
      "| `model_training.json` | 调参网格、nuisance 诊断、各模型耗时与得分分布、因果森林缩放曲线 |\n"
      "| `evaluation_summary.json`、`model_comparison.csv`、`decile_tables.csv`、`uplift_at_k.csv` | 全部评估指标、Bootstrap CI、配对检验 |\n"
      "| `segment_profile.json`、`segment_table.csv` | 四象限画像、营销类型、补贴浪费、代理树 |\n"
      "| `budget_optimization.json`、`budget_frontier_criteo.csv`、`lp_allocation_hillstrom.csv`、`sensitivity_*.csv`、`online_pacing_simulation.png` | 前沿（加权与未加权）、LP、敏感性、百万级对偶与 24 时段 Pacing |\n"
      "| `ab_plan.json`、`ab_sample_size.csv` | 主结果、探索性扫描、样本量、CUPED、门禁参数 |\n"
      "| `frozen_policy.json`、`policy/<run_id>/selection_log.csv`、`splits.json` | 冻结决策、决策哈希与输入指纹、验证集上的全部候选、切分清单 |\n"
      "| `policy_evaluation.json`、`policy_value.csv`、`estimator_reconciliation.csv`、`propensity_sensitivity.csv` | DM / Hájek / DR 并列、两种增量口径对账、重叠性 / 平衡 / ESS / 倾向模型敏感性、LATE 一阶段 |\n"
      "| `run_meta.json`、`manifest.json` | 各阶段耗时、峰值内存、硬件与包版本；运行清单（数据来源、代码、环境、冻结策略与全部产物指纹） |\n"
      "| `budget_optimization.json → dual_and_pacing`、`pacing_trials.csv`、`pacing_stress.png` | 最优性证书、MILP 基准、压力测试逐次结果 |\n"
      "| `artifacts/dev/robustness.json`、`seed_summary.csv` | 稳定性附录（训练种子 / 切分种子） |\n"
      "| `analysis/accepted/<run_id>/<decision_sha256>.json` | 当前父运行已接受的 09 / 10 编号；不同父运行各有一份，互不混用（`analysis/accepted.json` 是 V2.1 的旧登记，只作兼容入口） |\n"
      "| `analysis/<analysis_id>/` | 09 决策分歧分解：`policy_gap.csv`、`switch_groups.csv`；10 同货币预算：`monetary_policy.csv`（128 行）、`monetary_pairs.csv`、`cost_diagnostics.csv`、`value_sensitivity.csv`、`monetary_summary.json` |\n"
      "| `archive/<mode>/<run_id>/<snapshot_id>/snapshot.json` | 归档快照清单（相对路径、字节数、SHA256） |\n"
      "| `reports/archive/causal_uplift_report_v1.md` | V1 报告（策略冻结前），仅作对照 |")
    w("\n## 参考资料\n")
    w(f"1. Criteo AI Lab，*Criteo Uplift Prediction Dataset*（数据说明与勘误）：<{CRITEO_PAGE}>。数据由多个增量实验拼接而成；"
      "初版因各广告主的增量水平不一致存在泄漏，现版本为修正后的无偏版本。")
    w(f"2. Criteo，Hugging Face 数据卡：<{CRITEO_CARD}>。公开数据经过非均匀子抽样，原始增量水平无法从数据中推出；特征经过匿名化与随机投影。")
    w("3. E. Diemert, A. Betlei, C. Renaudin, M.-R. Amini. *A Large Scale Benchmark for Uplift Modeling*. AdKDD Workshop @ KDD 2018。"
      "数据许可 CC BY-NC-SA 4.0（仅限非商业用途）。")
    return "\n".join(L) + "\n"


README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def readme_block(mode: str) -> str:
    """README 首屏的核心结论与图表：全部数字取自 artifacts，与报告同源。"""
    art = ROOT / "artifacts" / ("." if mode == "full" else mode)
    A, E, B, P = (load_json(art / f) for f in ("rct_audit.json", "evaluation_summary.json", "budget_optimization.json", "ab_plan.json"))
    tgt = E["primary_target"]
    ev = E[tgt]
    champ = ev["champion"]
    eff = A["criteo"]["effects"][tgt]
    wv = eff.get("weighted")
    vs = ev["bootstrap"]["champion_vs_others"]["qini"]
    fr = {p: {r["budget_frac"]: r for r in B["criteo"]["frontier"][p]} for p in ("response", champ)}
    Bp = P["primary_result"]["budget_frac"]
    PE = load_json(art / "policy_evaluation.json") if (art / "policy_evaluation.json").exists() else None
    L = ["## 核心结论（自动生成自 `artifacts/*.json`）", "", f"> {headline(E, P, PE)}", ""]
    if wv:
        it_n, it_w = eff["itt"]["estimate"], wv["itt"]["estimate"]
        L.append(f"- **效应量对调整方法敏感**：公开样本上 visit 的朴素组间差为 {pp(it_n, 3)}，用交叉拟合 e(X) 加权后为 {pp(it_w, 3)}"
                 f"（由朴素改为加权下降 {(1 - it_w / it_n) * 100:.1f}%；反过来朴素值比加权值高 {(it_n / it_w - 1) * 100:.1f}%），"
                 f"LATE 分别为 {pp(eff['late']['late'])} 与 {pp(wv['late']['estimate'])}。结论对协变量调整敏感，偏差来源与原始业务效果仍不确定："
                 f"Criteo 说明公开数据经过非均匀子抽样，原始增量水平无法从中推出（[数据卡]({CRITEO_CARD})）。")
    sig_better = [LBL[m] for m, v in vs.items() if v["significant_holm"] and v["diff_observed"] > 0]
    L.append(f"- **模型**：Model Valid 上冻结的冠军 **{LBL[champ]}** 的 Test Qini = {num(ev['test'][champ]['qini'])}（未加权口径），"
             f"{ev['bootstrap']['n_boot']} 次配对 Bootstrap + Holm 校正下显著优于 {len(sig_better)} / {len(vs)} 个对照模型"
             + (f"（含 Response 基线，ΔQini = {vs['response']['diff_observed']:+.4f}）" if "response" in vs else "") + "。")
    if "dragonnet_vs_x_learner" in ev["bootstrap"]["planned_comparisons"]:
        d = ev["bootstrap"]["planned_comparisons"]["dragonnet_vs_x_learner"]["qini"]
        verdict = ("显著更好。" if d["p_value"] < ALPHA and d["diff_observed"] > 0 else
                   ("显著更差；" if d["p_value"] < ALPHA else "没有显著差异；") + "本次数据、模型和训练配置下未观察到显著的 Qini 优势。")
        L.append(f"- **深度因果网络**：PyTorch DragonNet 与 X-Learner 的 ΔQini = {d['diff_observed']:+.4f}（p = {pval(d['p_value'])}）——" + verdict)
    if Bp in fr[champ]:
        L.append(f"- **预算**：在冻结的 {Bp:.0%} 触达预算下，冠军带来 {intc(fr[champ][Bp]['incremental'])} 次增量访问，Response 基线 {intc(fr['response'][Bp]['incremental'])} 次"
                 f"（e(X) 加权，相对不投放的增量；与下一条的全体访问率差是两种自归一化估计，有限样本中不严格相等）。")
    DP = B.get("dual_and_pacing")
    if DP:
        st = DP["online_pacing"]["strategies"]
        ce = DP["static_dual"]["certificate"]
        L.append(f"- **百万级离散分配**：{intc(DP['static_dual']['n_users'])} 用户的对偶阈值分配函数耗时 {DP['static_dual']['seconds'] * 1000:.1f} ms（不含训练与预测），"
                 f"可行解与对偶上界的相对差距 {pct_small(ce['rel_gap'])}；24 时段仿真中在线对偶梯度的预测价值为事后离线基准的 "
                 f"{pct(st['odg']['predicted_value'] / st['hindsight']['predicted_value'], 1)}（静态 {pct(st['static']['predicted_value'] / st['hindsight']['predicted_value'], 1)}），"
                 "这是特定仿真场景下的相对表现，理论最优性与真实投放收益需分别验证。")
    ex = exploratory_text(P)
    L.append("- **探索性扫描与证据边界**：" + (f"{ex}。" if ex else "") + f"以上均为离线估计；{TEST_SEEN_SHORT}")
    acc = accepted_analyses(art)
    if "policy_gap" in acc:
        L.append(gap_bullet(load_json(acc["policy_gap"] / "policy_gap_summary.json")))
    if "monetary" in acc:
        L.append(money_bullet(load_json(acc["monetary"] / "monetary_summary.json")))
    pre = "artifacts/" if mode == "full" else f"artifacts/{mode}/"
    L += ["", f"![Qini 与 Uplift 曲线]({pre}qini_auuc_curves_test.png)", "",
          f"![预算效率前沿]({pre}budget_frontier_criteo.png)", ""]
    if DP:
        L += [f"![24 时段在线 Pacing]({pre}online_pacing_simulation.png)", ""]
    return "\n".join(L)


def with_readme_block(text: str, block: str) -> str:
    if README_START not in text or README_END not in text:
        raise SystemExit("README.md 缺少 RESULTS 标记，无法自动更新")
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    return f"{head}{README_START}\n{block}\n{README_END}{tail}"


def render(mode: str) -> dict[Path, str]:
    """先完成全部读取、登记校验与文本生成，再由 main 写文件；任何一步失败都不会留下新旧混用的报告。"""
    text, block = (f(mode).replace("p = ≤ ", "p ≤ ") for f in (build, readme_block))
    if mode == "full":
        readme = ROOT / "README.md"
        return {ROOT / "reports" / "causal_uplift_report.md": text, readme: with_readme_block(readme.read_text(encoding="utf-8"), block)}
    return {ROOT / "artifacts" / mode / "report_preview.md": text, ROOT / "artifacts" / mode / "readme_block_preview.md": block + "\n"}


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    for m in ("smoke", "dev", "full"):
        g.add_argument(f"--{m}", dest="mode", action="store_const", const=m)
    mode = p.parse_args().mode or "full"
    for path, text in render(mode).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        print(f"report → {path}")


if __name__ == "__main__":
    main()
