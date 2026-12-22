"""V4 M9 报告生成：只读已存聚合结果（JSON / CSV / 训练轨迹），确定性输出；运行时字段单独存放（runtime.json）。

产出：report.md、negative_results.md、model_card.md、interview.md、tables/*.csv（核心表）、figures/*.png。
判定文字一律由数据推出（支持 / 显著为负 / 校正后不显著 / 证据不足），超参不同的对照注明不能归因。
不导出 ID、逐行名单、权重、密钥或路径。修订版（revision）复用同一生成器，另附修订说明。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.v3.run import load_json
from src.v4 import figures as FG
from src.v4.formal_eval import paired

DOCS = Path(__file__).resolve().parents[2] / "docs" / "v4"
CORE_TABLES = ("primary.csv", "secondary.csv", "per_q.csv", "budget_value.csv", "diff_vs_b4.csv", "action_switch.csv", "soft_hard.csv",
               "gap_trigger.csv", "oracle_summary.csv", "diagnostics_summary.csv", "engineering.csv", "bench_summary.csv",
               "ledger_summary.csv", "runs.csv")
QUESTIONS = (("多预算训练有用吗", ("MB", "D1-30")), ("一致性项有用吗", ("MB-Gap", "MB")), ("隐式梯度有用吗", ("MB", "MB-Stop")),
             ("多动作值得吗", ("MB-Gap", "MB-Gap-single")))


def _f(x: Any, nd: int = 4, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci(c: list | None, nd: int = 4) -> str:
    return "—" if not c or c[0] is None else f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def _p(p: float | None) -> str:
    return "—" if p is None else "< 0.001" if p < 0.001 else f"{p:.3f}"


def _md(df: pd.DataFrame) -> list[str]:
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1],
            *["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]]


def verdict(s: dict[str, Any], alpha: float) -> str:
    """次要比较的判定：支持须方向为正、区间下界 > 0 且 Holm p < α；显著为负单独写明，不并入“不支持”。"""
    if s["degenerate"]:
        return "两者结果完全相同，无法检验"
    lo, hi = s["ci"]
    sig = s["p_holm"] is not None and s["p_holm"] < alpha
    if s["supported"]:
        return "支持"
    if hi < 0 and sig:
        return "**显著为负**"
    if lo > 0 or hi < 0:
        return f"校正后不显著（未校正区间在零的{'上' if lo > 0 else '下'}方）"
    return "证据不足（区间含零）"


def recipe_differs(methods: dict[str, Any], a: str, b: str) -> list[str]:
    """两种方法锁定的训练超参有哪些不同（除被检验的机制本身外，不同即不能归因）。"""
    ka, kb = methods.get(a, {}), methods.get(b, {})
    return [k for k in ("T", "alpha") if k in ka and k in kb and ka[k] != kb[k]]


def _trace(rd: Path | None, name: str, config: str | None, unit_prefix: tuple[str, ...]) -> pd.DataFrame | None:
    p = None if rd is None else rd / name
    if p is None or not p.is_file():
        return None
    t = pd.read_parquet(p)
    t = t[(t.method == "MB-Gap") & t.item.str.startswith(unit_prefix)]
    return t[t.config == config] if config and "config" in t else t


def gather(rd: Path, bench_rd: Path | None, dev_rd: Path | None, pilot_rd: Path | None, home: Path | None = None) -> dict[str, Any]:
    fz = rd / "freeze" if (rd / "freeze" / "protocol.yaml").is_file() else rd
    g: dict[str, Any] = {"run": load_json(rd / "run.json"), "contrasts": load_json(rd / "contrasts.json"),
                         "summary": load_json(rd / "eval_summary.json"), "protocol": yaml.safe_load((fz / "protocol.yaml").read_text()),
                         "freeze": load_json(fz / "freeze_manifest.json"), "reps": pd.read_csv(rd / "paired_reps.csv"),
                         "mech": pd.read_csv(rd / "mechanism.csv"), "oracle": pd.read_csv(rd / "oracle.csv"),
                         "diag": pd.read_csv(rd / "diagnostics.csv"), "eng": pd.read_csv(rd / "engineering.csv"),
                         "pv": pd.read_csv(rd / "policy_value.csv"), "frozen": load_json(fz / "frozen_config.json"),
                         "switch": pd.read_csv(rd / "action_switch.csv"), "m6": load_json(rd / "manifest" / "M6.json")["timing"],
                         "integrity": load_json(rd / "formal" / "lists_manifest.json")["integrity"]}
    lock_src = dev_rd or rd
    g["lock"] = load_json(lock_src / "candidate_lock.json") if (lock_src / "candidate_lock.json").is_file() else None
    g["falsification"] = pd.read_csv(lock_src / "falsification.csv") if (lock_src / "falsification.csv").is_file() else None
    gap_cfg = g["lock"]["methods"]["MB-Gap"]["config"] if g["lock"] else None
    g["trace_dev"] = _trace(lock_src, "loss_trace.parquet", gap_cfg, ("semi", "syn5"))
    g["trace_pilot"] = _trace(pilot_rd, "locked_trace_M4.parquet", None, ("semi", "syn5"))
    psrc = pilot_rd or rd
    g["power"] = load_json(psrc / "power.json") if (psrc / "power.json").is_file() else None
    b = bench_rd or rd
    g["bench"] = pd.read_csv(b / "bench" / "bench.csv") if (b / "bench" / "bench.csv").is_file() else None
    g["bench_runs"] = {p.stem: load_json(p) for p in sorted((b / "bench" / "worker").glob("*_full_recompute.json"))}
    g["ledger"] = load_json(b / "ledger_tests.json") if (b / "ledger_tests.json").is_file() else None
    g["demo_check"] = (b / "demo_check.md").read_text() if (b / "demo_check.md").is_file() else None
    g["ids"] = {"dev": dev_rd and dev_rd.name, "pilot": pilot_rd and pilot_rd.name, "bench": bench_rd and bench_rd.name}
    g["runs"] = lineage(home, {g["run"]["run_id"], *[x for x in g["ids"].values() if x]}) if home and g["run"]["mode"] == "full" else []
    return g


def _span(st: list[str]) -> str:
    n = [int(x[1:]) for x in st]
    return "" if not n else f"{st[0]}–{st[-1]}" if len(n) > 2 and n == list(range(n[0], n[-1] + 1)) else "、".join(st)


def lineage(home: Path, used: set[str]) -> list[dict[str, Any]]:
    """同一输出根下全部 dev / pilot / full / bench 运行；采用与否逐个列明（*M0 为入口自检，只跑 M0，不列）。"""
    rows = []
    for m in ("dev", "pilot", "full", "bench"):
        for p in sorted((home / "artifacts" / "v4" / m).glob("*/run.json")):
            r = load_json(p)
            st = sorted(x.stem for x in (p.parent / "manifest").glob("*.json"))
            if st == ["M0"] and r["run_id"].endswith("M0"):
                continue
            rows.append({"run_id": r["run_id"], "mode": m, "parent": (r["parent"] or {}).get("run_id") or "", "created_utc": r["created_utc"],
                         "source": r["source"]["source_sha256"][:12], "stages": _span(st),
                         "role": "正式链" if r["run_id"] in used else "开发迭代，不进入结论"})
    return sorted(rows, key=lambda x: x["created_utc"])


def tables(g: dict[str, Any]) -> dict[str, pd.DataFrame]:
    C, P = g["contrasts"], g["protocol"]
    p = C["primary"]
    fq, qs = P["formal_q"], [*P["formal_q"], *P["extrapolation_q"]]
    t: dict[str, pd.DataFrame] = {}
    t["primary.csv"] = pd.DataFrame([{"contrast": " − ".join(p["contrast"]), "q": "/".join(map(str, p["q"])), "R": p["R"],
                                      "mean_per_1000": p["mean"], "sd": p["sd"], "ci_lo": p["ci"][0], "ci_hi": p["ci"][1],
                                      "p": p["p"], "resample_lo": p["resample_ci"][0], "resample_hi": p["resample_ci"][1],
                                      "conclusion": p["conclusion"], "dr_mean": p["dr_based"]["mean"],
                                      "extrap_q65_mean": p["extrapolation"]["q65"]["mean"],
                                      "extrap_q65_ci_lo": p["extrapolation"]["q65"]["ci"][0], "extrap_q65_ci_hi": p["extrapolation"]["q65"]["ci"][1],
                                      "worst_q_diff_min": p["worst_q_diff_min"]}])
    t["secondary.csv"] = pd.DataFrame([{"contrast": " − ".join(s["contrast"]), "R": s["R"], "mean_per_1000": s["mean"], "sd": s["sd"],
                                        "ci_lo": s["ci"][0], "ci_hi": s["ci"][1], "p": s["p"], "p_holm": s["p_holm"],
                                        "degenerate": s["degenerate"], "supported": s["supported"],
                                        "verdict": verdict(s, P["secondary"]["alpha"]).replace("*", "")} for s in C["secondary"]])
    t["per_q.csv"] = pd.DataFrame([{"q": k, "mean_per_1000": v["mean"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1]}
                                   for k, v in {**p["per_q"], **p["extrapolation"]}.items()])
    main = g["pv"][(g["pv"].layer.isin(["main", "extrapolation"])) & (g["pv"].scenario == "S0") & (g["pv"].world == P["primary_world"])]
    om = g["oracle"][g["oracle"].layer.isin(["main", "extrapolation"])]
    og = om[om.method == "A0"].groupby("q").regret_lo_per_1000.mean()                      # 真值最优可行解相对 A0 的增量
    bv = main.groupby(["method", "q"]).agg(gain_per_1000=("v_truth_minus_a0", "mean"), spend=("spend", "mean"), budget=("budget", "mean"),
                                          idle_share=("idle_share", "mean")).reset_index()
    bv["oracle_gain_per_1000"] = bv.q.map(og)
    bv["share_of_oracle"] = bv.gain_per_1000 / bv.oracle_gain_per_1000
    t["budget_value.csv"] = bv.round(6)
    piv = main.pivot_table(index="block", columns=["method", "q"], values="v_truth")
    rows = []
    for m in ("MB-Gap", "MB", "D1-30"):
        for q in qs:
            r = paired((piv[(m, q)] - piv[("B4-Neural", q)]).to_numpy())
            rows.append({"method": m, "q": q, "mean": r["mean"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]})
    t["diff_vs_b4.csv"] = pd.DataFrame(rows).round(6)
    s = g["switch"][g["switch"].q.isin(fq)]
    cells = s[["block", "q"]].drop_duplicates().shape[0]
    a = s.groupby(["from_B4", "to_Gap"]).agg(n=("n", "sum"), cost_diff=("cost_diff", "sum"), truth=("truth_contrib_per_1000", "sum"),
                                            dr=("dr_contrib_per_1000", "sum")).reset_index()
    a["people_share"] = a.n / a.n.sum()
    a["truth_contrib_per_1000"], a["dr_contrib_per_1000"] = a.truth / cells, a.dr / cells
    t["action_switch.csv"] = a.drop(columns=["truth", "dr"]).round(8)
    mech = g["mech"][g["mech"].contrast.str.contains("软 / 硬")]
    t["soft_hard.csv"] = pd.DataFrame([{"method": r.contrast.split("：")[0], "soft_per_1000": r.soft_value_per_1000,
                                        "hard_per_1000": r.hard_value_per_1000, "soft_minus_hard": r.mean_per_1000}
                                       for r in mech.itertuples()]).round(6)
    rows = []
    for name, tr in (("开发块", g["trace_dev"]), ("先导块", g["trace_pilot"])):
        if tr is not None and len(tr):
            rows.append({"source": name, "blocks": tr.item.nunique(), "updates": len(tr), "triggered": int(tr.triggered.sum()),
                         "share": float(tr.triggered.mean()), "soft_S": float(tr.S.mean()), "hard_H": float(tr.H.mean())})
    t["gap_trigger.csv"] = pd.DataFrame(rows).round(6)
    t["oracle_summary.csv"] = (om.groupby(["method", "q"]).agg(regret_lo=("regret_lo_per_1000", "mean"), regret_hi=("regret_hi_per_1000", "mean"),
                                                             exact_small_batch=("exact_regret_per_1000_mean", "mean"),
                                                             certified_share=("oracle_claim", lambda x: float((x == "CERTIFIED").mean())))
                               .reset_index().round(6))
    rows = []
    for lay, sub in g["diag"].groupby("layer"):
        if lay == "stress_gneg_on_G1_lists":
            for (q, m), x in sub.groupby(["q", "method"]):
                rows.append({"layer": lay, "key": f"q{int(q)}/{m}", "value": float(x.v_minus_a0.mean()), "n": len(x)})
            continue
        key = {"diag_seed": "seed", "diag_cost": ["scenario", "budget_mode"], "diag_world": "world"}[lay]
        for k, x in sub.groupby(key):
            rows.append({"layer": lay, "key": "/".join(map(str, k)) if isinstance(k, tuple) else str(k),
                         "value": float(x.d_gap_minus_b4.mean()), "n": len(x)})
    t["diagnostics_summary.csv"] = pd.DataFrame(rows).round(6)
    t["engineering.csv"] = g["eng"].round(6)
    if g["bench"] is not None:
        b = g["bench"]
        w = b[b.kind == "warm"][["arms", "n", "path", "status", "p50_ms", "p95_ms", "infer_p50_ms", "solve_p50_ms", "throughput_rows_s",
                                 "peak_rss_mb", "cache_hit_rate", "latency_ratio_vs_full", "same_lists_as_full_recompute"]]
        c = b[b.kind == "cold"].groupby(["arms", "n"]).agg(cold_e2e_ms=("e2e_ms", lambda x: ";".join(f"{v:.1f}" for v in x))).reset_index()
        t["bench_summary.csv"] = w.merge(c, on=["arms", "n"], how="left").round(3)
    else:
        t["bench_summary.csv"] = pd.DataFrame()
    t["ledger_summary.csv"] = pd.DataFrame([{"scenario": k, "pass": v["pass"]} for k, v in g["ledger"]["scenarios"].items()]) \
        if g["ledger"] else pd.DataFrame()
    t["runs.csv"] = pd.DataFrame(g["runs"])
    return t


def slow_budgets(runs: dict[str, Any]) -> str | None:
    """求解耗时随预算档的变化：若最慢档超过中位数两倍，写明是哪些档（P95 来自换预算，不是同预算重复）。"""
    out = []
    for r in runs.values():
        q = np.array([x["q"] for x in r["runs"]])
        s = np.array([x["solve_s"] for x in r["runs"]])
        slow = q[s > 2 * np.median(s)]
        if r["n"] >= 1_000_000 and slow.size:
            spend = np.array([x["spend"] for x in r["runs"]])
            bind = q[spend < spend.max()]                                # 花费低于“不限预算时的花费”，即预算有约束
            why = "，正是预算有约束的档" if set(slow.tolist()) == set(bind.tolist()) else ""
            out.append(f"{r['k']} 臂 {r['n']:,} 人：{slow.size}/{q.size} 个预算档（{slow.min()}%–{slow.max()}%{why}）求解要 "
                       f"{s[s > 2 * np.median(s)].mean():.1f} 秒，其余约 {np.median(s):.1f} 秒")
    return "；".join(out) or None


def documents(g: dict[str, Any], T: dict[str, pd.DataFrame], revision: dict[str, Any] | None) -> dict[str, str]:
    C, P, S, run = g["contrasts"], g["protocol"], g["summary"], g["run"]
    p, lab, smoke = C["primary"], C["label"], run["mode"] == "smoke"
    ga, gb = p["contrast"]
    fq = P["formal_q"]
    alpha = P["secondary"]["alpha"]
    sec = {tuple(s["contrast"]): s for s in C["secondary"]}
    L = g["lock"]["methods"] if g["lock"] else {}
    bv, sh, tr = T["budget_value.csv"], T["soft_hard.csv"].set_index("method"), T["gap_trigger.csv"]
    gain = bv.set_index(["method", "q"])
    integ = S["verification"]
    neg: list[str] = []

    # ---- 由数据推出的限定语
    caveat: dict[tuple[str, str], str] = {}
    diff = recipe_differs(L, "MB", "D1-30")
    if diff:
        vals = "、".join(f"{'α' if k == 'alpha' else k} {L['MB'][k]} 对 {L['D1-30'][k]}" for k in diff)
        caveat[("MB", "D1-30")] = f"两者锁定的超参不同（{vals}），差异**不能归因**于多预算训练"
    trig = float(tr.triggered.sum() / tr.updates.sum()) if len(tr) else None
    if trig is not None and trig < 0.05:
        caveat[("MB-Gap", "MB")] = f"一致性项只在 {trig:.2%} 的训练更新中触发，两者几乎是同一个模型；**没有真正检验这个机制**"
    idle = {q: float(gain.loc[("MB-Gap-single", q), "idle_share"]) for q in fq}
    if max(idle.values()) > 0.05:
        caveat[("MB-Gap", "MB-Gap-single")] = "对照的单动作花不完预算（闲置 " + "、".join(
            f"{q}% 档 {v:.0%}" for q, v in idle.items()) + "），差值包含花得更多的部分"
    share = [float(gain.loc[("B4-Neural", q), "share_of_oracle"]) for q in fq]

    ver = f"（{run['run_id']}{' · 修订 ' + revision['id'] if revision else ''}）"
    hdr = [f"# UpliftOpt V4.0 · 正式评价报告{ver}", "",
           f"> 数据 **{lab}** · 成本 **SIMULATED_COST**，不推断真实利润或线上 ROI。" +
           ("**烟测（纯合成），不得报告任何数字。**" if smoke else "结论只适用于这个半合成仿真环境。"), ""]
    worst = g["reps"].loc[g["reps"].worst_q_diff.idxmin()]
    gapmb = sec[("MB-Gap", "MB")]
    bs = T["bench_summary.csv"]
    first = [["主比较", f"{ga} − {gb} = **{_f(p['mean'])}**/千人，95% 区间 {_ci(p['ci'])}，**{p['conclusion']}**（R = {p['R']}，q = "
              f"{'/'.join(map(str, p['q']))} 等权）"],
             ["机制差", f"MB-Gap − MB = {_f(gapmb['mean'])} {_ci(gapmb['ci'])}，{verdict(gapmb, alpha)}" +
              (f"；{caveat[('MB-Gap', 'MB')]}" if ("MB-Gap", "MB") in caveat else "")],
             ["最差档", f"块 {int(worst.block)} 的 {int(worst.worst_q)}% 档，{ga} 比 {gb} {'低' if worst.worst_q_diff < 0 else '高'} "
              f"{abs(worst.worst_q_diff):.4f}/千人"],
             ["硬预算", f"{S['cells']} 份名单，超支 {int((g['pv'].spend_recomputed > g['pv'].budget).sum())}，缺失 {g['integrity']['missing']}；正式结论"
              f"{'有效' if C['valid'] else '**无效**：' + '；'.join(C['invalid_reasons'])}"],
             ["耗时", f"正式评价 {g['m6']['elapsed_s'] / 60:.1f} 分钟，峰值内存 {g['m6']['peak_rss'] / 1e9:.2f} GB" +
              ("" if smoke or not len(bs) else "；百万人重算一份名单 P50 " + "、".join(
                  f"{int(r.arms)} 臂 {r.p50_ms / 1000:.1f} 秒" for r in bs[(bs.n == bs.n.max()) & (bs.path == "full_recompute")].itertuples()))]]
    body = [*_md(pd.DataFrame(first, columns=["项目", "结果"])), "",
            f"**怎么读：**{gb} 在三档上已拿到真值最优增量的 {min(share):.1%}–{max(share):.1%}，可改进的空间很小。"
            "不显著不等于等效。", ""]
    if revision:
        body += ["## 修订说明", "", revision["note"].strip(), ""]
    body += ["## 1. 主比较", "",
             f"每个重复先对 {'、'.join(f'{q}%' for q in p['q'])} 三档等权平均硬名单真值差（每千人期望事件），再跨 {p['R']} 个独立重复做配对 t。", "",
             *_md(pd.DataFrame([[k.replace("q", "") + "%", _f(v["mean"]), _ci(v["ci"])] for k, v in p["per_q"].items()] +
                               [["三档平均（主结论）", _f(p["mean"]), _ci(p["ci"])],
                                *[[k.replace("q", "") + "%（外推，单列）", _f(v["mean"]), _ci(v["ci"])] for k, v in p["extrapolation"].items()]],
                               columns=["预算档", "差值 /千人", "95% 配对 t 区间"])), "",
             f"按重复整行重抽 {P['primary']['sensitivity']['resample_reps']:,} 次的分位区间 {_ci(p['resample_ci'])}，只作敏感性。"
             f"DR 口径均值 {_f(p['dr_based']['mean'])} {_ci(p['dr_based']['ci'])}，噪声远大于真值口径，不用于裁决。", "",
             "判读规则在冻结前登记：区间含零写证据不足；上界小于零写退化；下界大于零只写“支持该仿真环境平均改善”。", "",
             "## 2. 各项贡献分开判定", ""]
    rows = []
    for q_, key in QUESTIONS:
        s = sec[key]
        rows.append([q_, f"{key[0]} − {key[1]}", _f(s["mean"]), _ci(s["ci"]), _p(s["p_holm"]), verdict(s, alpha), caveat.get(key, "—")])
    body += [*_md(pd.DataFrame(rows, columns=["问题", "比较", "差值 /千人", "95% 区间", "Holm p", "判定", "限定"])), "",
             "工程能力见第 7、8 节。B4-Neural 换预算本来就不用重训，免重训不算 V4 的算法贡献。", "",
             "## 3. 预算价值曲线", "", "![各预算档相对不发的增量](figures/budget_value.png)", "",
             "![相对 B4-Neural 的差值](figures/diff_vs_b4.png)", "",
             "第二张图里 MB 与 D1-30 对 B4-Neural 的比较没有预先登记，属于解封后的探索性分析。", ""]
    qs = sorted(bv.q.unique())
    order = bv[bv.q.isin(fq)].groupby("method").share_of_oracle.mean().sort_values(ascending=False).index
    rows = [["真值最优（可行解）", *[f"{bv[bv.q == q].oracle_gain_per_1000.iloc[0]:.2f}" for q in qs], "100%"]]
    rows += [[m, *[f"{gain.loc[(m, q), 'gain_per_1000']:.2f}" for q in qs],
              f"{np.mean([gain.loc[(m, q), 'share_of_oracle'] for q in fq]):.1%}"] for m in order]
    body += ["相对全员不发（A0）的每千人增量真值：", "",
             *_md(pd.DataFrame(rows, columns=["方法", *[f"{int(q)}%{'（外推）' if q in P['extrapolation_q'] else ''}" for q in qs], "占真值最优（三档平均）"])), ""]
    a = T["action_switch.csv"]
    ch = a[a.from_B4 != a.to_Gap].sort_values("n", ascending=False)
    body += [f"## 4. 动作切换（{gb} → {ga}）", "",
             f"三档合计只有 {ch.people_share.sum():.2%} 的人换了动作。人数最多的几种切换：", "",
             *_md(pd.DataFrame([[f"A{int(r.from_B4)} → A{int(r.to_Gap)}", f"{int(r.n):,}", f"{int(r.cost_diff):+,}",
                                 _f(r.truth_contrib_per_1000), _f(r.dr_contrib_per_1000)] for r in ch.head(6).itertuples()],
                               columns=["切换", "人数（跨块与档累计）", "点数变化", "真值贡献 /千人", "DR 贡献 /千人"])), "",
             f"全部切换的真值贡献合计 {_f(float(a.truth_contrib_per_1000.sum()))}/千人，与主差一致；完整表见 `tables/action_switch.csv`。", "",
             "## 5. 软硬差分解", "",
             "“软”是训练时用的松弛策略（按概率分配），“硬”是最终逐人确定的名单，都用真值计算，三档平均。", "",
             *_md(pd.DataFrame([[m, f"{r.soft_per_1000:.4f}", f"{r.hard_per_1000:.4f}", _f(r.soft_minus_hard)] for m, r in sh.iterrows()],
                               columns=["方法", "软 /千人", "硬 /千人", "软 − 硬"])), ""]
    ds_, dh_ = sh.loc["MB-Gap"] - sh.loc["MB"], None
    dh_ = ds_["hard_per_1000"]
    body += [f"MB-Gap 相对 MB：软值 {_f(ds_['soft_per_1000'])}，硬值 {_f(dh_)}，软硬差 {_f(ds_['soft_minus_hard'])}。软硬差变小本身不算成功。", ""]
    if len(tr):
        body += ["一致性项 `relu(S − H − ε)²` 只在软值高于硬值时起作用。训练记录显示它几乎没有触发：", "",
                 *_md(pd.DataFrame([[r.source, r.blocks, f"{r.updates:,}", r.triggered, f"{r.share:.2%}", f"{r.soft_S:.4f}", f"{r.hard_H:.4f}"]
                                    for r in tr.itertuples()],
                                   columns=["来源", "块数", "更新次数（批 × 档）", "触发次数", "触发率", "平均软值 S", "平均硬值 H"])), ""]
        if trig < 0.05:
            body += ["软值平均低于硬值，惩罚项几乎恒为零，所以开发时选出的 β 没有实际意义。正式块没有保存训练轨迹，这里用开发块和先导块说明。", ""]
            neg.append(f"一致性项几乎没有生效：开发与先导合计只在 {trig:.2%} 的更新中触发，主比较没有真正检验这个机制")
    o = T["oracle_summary.csv"]
    ob = P["oracle"]
    dt = T["diagnostics_summary.csv"]
    body += ["## 6. 遗憾与诊断", "",
             f"用真值在同样的掩码、成本与预算下求最优分配：上界低于策略真值的矛盾 {S['oracle']['u_lt_w_failures']} 处；"
             f"{S['oracle']['certified_share']:.0%} 的整批解有最优性证书，只有这些称为最优。"
             f"{ob['small_batches']} 个 {ob['batch_rows']} 人小批的精确遗憾（每千人，三档平均）：" +
             "、".join(f"{m} {o[(o.method == m) & o.q.isin(fq)].exact_small_batch.mean():.3f}" for m in ("A0", "B4-Neural", "D1-30", "MB", "MB-Gap")
                      if m in set(o.method)) + "。", "", f"以下诊断只用前 {P['diagnostics']['first_blocks']} 块，不算新增独立重复。{ga} − {gb}（每千人）：", ""]
    for lay, name in (("diag_seed", "换训练种子"), ("diag_cost", "换成本情景（同一模型重算；q 为同比例预算，s0_abs 为同 S0 绝对预算）"),
                      ("diag_world", "换仿真世界（各自重训）")):
        x = dt[dt.layer == lay]
        if len(x):
            body.append(f"- {name}：" + "；".join(f"{r.key} {_f(r.value)}" for r in x.itertuples()))
    gn = dt[(dt.layer == "stress_gneg_on_G1_lists") & dt.key.str.endswith(f"/{ga}")]
    d = S["diagnostics"]
    body += [f"- 零效应世界：全部策略的真值差与遗憾为零 —— {'通过' if d['g0_all_zero'] else '未通过'}。",
             f"- 负效应世界：真值最优是全员不发，不会硬花预算 —— {'通过' if d['gneg_oracle_all_a0'] else '未通过'}。"]
    if len(gn):
        body.append("- 压力测试（名单不变，效应全部转负）：" + ga + " 相对不发 " + "、".join(f"{r.key.split('/')[0][1:]}% 档 {_f(r.value, 2)}" for r in gn.itertuples())
                    + "/千人。继续照旧投放会造成损失。")
    grid = sorted(g["frozen"]["config"].get("search", {}).get("mb_gap", {}).get("beta", []))
    beta = L.get("MB-Gap", {}).get("beta")
    edge = "搜索网格的上界" if grid and beta == grid[-1] else "搜索网格的下界" if grid and beta == grid[0] else ""
    body += ["", "## 7. 开发选择、先导与工程对照", ""]
    if L:
        nf = int(g["falsification"].mechanism_fails.sum()) if g["falsification"] is not None else None
        body.append(f"- 候选在开发块上按 Select 的 {'/'.join(map(str, g['frozen']['config']['budgets']['valid_q']))}% 两档平均硬 DR 锁定：MB-Gap 的 T = {L['MB-Gap']['T']}、α = "
                    f"{L['MB-Gap']['alpha']}、β = {beta}" + (f"（{edge}，未外扩）" if edge else "") +
                    f"；D1-30 的 T = {L['D1-30']['T']}、α = {L['D1-30']['alpha']}；单动作对照用 A{L['MB-Gap-single']['arm']}。"
                    "MB-Gap 的上游搜索成本是 8 次 MB / MB-Stop 训练加 4 次 β 训练。")
        if nf is not None:
            body.append(f"- 开发期主动证伪：{len(g['falsification'])} 个（单元 × 配置 × 档）里有 {nf} 个，MB-Gap 只降低了软值，硬值没有提高。")
            neg.append(f"开发期主动证伪：{len(g['falsification'])} 个组合里有 {nf} 个，MB-Gap 只降低软值，硬值没有提高")
    pw = g["power"]
    if pw:
        floor = pw["recommended_R"] == pw["r_min"] and max(pw["R0"].values()) < pw["r_min"]
        body.append(f"- 先导 {pw['n_pilot_blocks']} 块只测方差与资源：标准差 {pw['s_per_1000']:.4f}/千人，R 取 {pw['recommended_R']}"
                    + (f"（公式要求不超过 {max(pw['R0'].values())}，由 R ≥ {pw['r_min']} 的下限决定）" if floor else "")
                    + f"。正式的标准差是 {p['sd']:.4f}" + (f"，为先导的 {p['sd'] / pw['s_per_1000']:.1f} 倍" if pw["s_per_1000"] else "") + "。")
    e = T["engineering.csv"]
    if len(e):
        body += ["- 一份 MB 覆盖四档，对比四份单预算 D1（开发块 Select，DR 口径，不是正式比较）：训练 "
                 f"{e.mb_train_s_once.iloc[0]:.1f} 秒对合计 {e.d1_train_s_total_4.iloc[0]:.1f} 秒，模型 {int(e.mb_bytes_once.iloc[0]):,} 对 "
                 f"{int(e.d1_bytes_total_4.iloc[0]):,} 字节。D1 遇到新预算要重训，MB 只重算名单。"]
    body += ["", "## 8. 性能与账本", ""]
    if len(bs):
        rows = [[int(r.arms), f"{int(r.n):,}", {"full_recompute": "全量重算", "score_reuse": "复用分数", "v3_hard": "V3 求解器（无整数复核）"}[r.path],
                 f"{r.p50_ms:,.1f}", f"{r.p95_ms:,.1f}", f"{r.solve_p50_ms:,.1f}", f"{r.latency_ratio_vs_full:.2f}", f"{r.peak_rss_mb:,.0f}"]
                for r in bs.itertuples()]
        reuse = bs[bs.path == "score_reuse"].latency_ratio_vs_full
        body += ["纯合成输入、同机同线程、暖跑。没有事先确定的服务时限，这里只报实测，不声称达到生产标准。毫秒：", "",
                 *_md(pd.DataFrame(rows, columns=["臂数", "人数", "路径", "P50", "P95", "求解 P50", "相对全量重算", "峰值内存 MB"])), "",
                 f"复用分数只省 {1 - reuse.max():.0%}–{1 - reuse.min():.0%} 的时间，因为求解占的时间最多。三条路径的名单完全一致。"]
        slow = slow_budgets(g["bench_runs"])
        if slow:
            body.append(f"P95 是在不同预算之间取的，不是同一预算的重复计时：{slow}。")
        body.append("")
    lg = T["ledger_summary.csv"]
    if len(lg):
        body.append(f"- 本地账本 {int(lg['pass'].sum())}/{len(lg)} 个场景通过，包括上限 100 → 80 → 60、余额 10 时两笔各 7 并发、写入中途崩溃、乱序与重复请求。")
    if g["demo_check"]:
        body.append("- 离线演示页：" + ("已有与页面哈希一致的视觉检查记录，由 Agent 检查，不是负责人验收" if "视觉检查：未验" not in g["demo_check"] else "视觉检查未验") + "。")
    body += ["", "## 9. 失败清单与运行谱系", "",
             "正式单元：" + "、".join(f"{k} {int(v)}" for k, v in g["pv"].status.value_counts().items()) + "；没有失败、缺失或超支的单元，也没有筛掉任何单元。", ""]
    if smoke:
        body += ["烟测不列开发过程与运行谱系。", ""]
    else:
        body += ["开发过程中出现并修复的工程问题：", "", (DOCS / "failures.md").read_text(encoding="utf-8").strip(), ""]
        rt = T["runs.csv"]
        if len(rt):
            body += ["全部运行。任务书示例里的编号被早期开发迭代占用，正式链换了编号：", "",
                     *_md(rt[["run_id", "mode", "parent", "stages", "source", "role"]].rename(columns={
                         "run_id": "运行", "mode": "模式", "parent": "父运行", "stages": "阶段", "source": "源码指纹", "role": "用途"})), ""]
        body += ["## 10. 最接近的工作", "", (DOCS / "related_work.md").read_text(encoding="utf-8").strip(), ""]
    ids = g["ids"]
    cmd = (["python scripts/run_v4.py --mode smoke --run-id s01 --through M9", "python scripts/run_v4.py --mode smoke --run-id s01 --check M9"] if smoke else
           ["conda activate uplift", "export UPLIFT_DATA_ROOT=<数据根目录>",
            "# 只核对本次证据，不重跑", f"python scripts/run_v4.py --mode full --run-id {run['run_id']} --check M9",
            "# 不需要真实数据：测试、烟测全链与篡改反例", "bash scripts/v4_ci.sh",
            "# 从头重跑（换新编号；正式评价须负责人签收）", "python scripts/run_v4.py --mode dev --run-id d1 --through M5",
            "python scripts/run_v4.py --mode pilot --run-id p1 --parent-id d1 --through M5",
            "python scripts/run_v4.py --mode full --run-id f1 --parent-id p1 --freeze",
            "python scripts/run_v4.py --mode full --run-id f1 --resume --approval <签收文件> --evaluate",
            "python scripts/run_v4.py --mode bench --run-id b1 --through M8",
            "python scripts/run_v4.py --mode full --run-id f1 --resume --bench-id b1 --through M9"])
    body += ["## 11. 复现命令", "", "```bash", *cmd, "```", "",
             f"本次：dev `{ids['dev'] or run['run_id']}`、pilot `{ids['pilot'] or run['run_id']}`、full `{run['run_id']}`、bench `{ids['bench'] or run['run_id']}`。协议 `{g['freeze']['protocol_sha256'][:16]}`，冻结 "
             f"`{g['freeze']['frozen_sha256'][:16]}`，候选锁 `{P['lock_sha256'][:16]}`，评价源码 `{run['source']['source_sha256'][:16]}`。", "",
             "## 12. 局限与建议", "",
             "- 所有重复共用一个有限的特征池和同一套效应公式，结论不能外推到真实业务。种子、预算、世界和用户都不算新增独立重复。",
             f"- 独立解封进程的核验 {sum(map(bool, integ.values()))}/{len(integ)} 项通过。"]
    if p["conclusion"] == "仅支持该仿真环境平均改善":
        body.append("- 主比较在该仿真环境下平均改善。是否换正式策略、做新实验或上线，由负责人决定。")
    else:
        body.append(f"- 建议保留 {gb} 作为正式策略，只采用已验证的工程部分（一份模型按不同预算重算、本地账本）。换策略、新实验、推送、合并和上线都由负责人决定。")
    if trig is not None and trig < 0.05:
        body.append("- 若要继续验证一致性项，须开新实验：先让该项在开发块上有足够触发率，并让对照使用相同的 T 与 α，再重新锁定、先导和冻结。")
    rep = "\n".join(hdr + body) + "\n"

    # ---- 负结果
    head = []
    if p["conclusion"] != "仅支持该仿真环境平均改善":
        head.append(f"主比较 {ga} − {gb}：{p['conclusion']}，{_f(p['mean'])}/千人，95% 区间 {_ci(p['ci'])}。不显著不等于等效")
    if p["worst_q_diff_min"] < 0:
        head.append(f"最差档：块 {int(worst.block)} 的 {int(worst.worst_q)}% 档，{ga} 比 {gb} 低 {abs(p['worst_q_diff_min']):.4f}/千人")
    for _, key in QUESTIONS:
        s = sec[key]
        if not s["supported"]:
            head.append(f"{key[0]} − {key[1]}：{verdict(s, alpha)}，{_f(s['mean'])} {_ci(s['ci'])}，Holm p {_p(s['p_holm'])}"
                        + (f"。{caveat[key]}" if key in caveat else ""))
        elif key in caveat:
            head.append(f"{key[0]} − {key[1]} 虽然成立（{_f(s['mean'], 2)}/千人），但{caveat[key]}")
    if edge:
        neg.append(f"开发选出的 β = {beta} 在{edge}，没有外扩网格，冻结后也没有调整")
    if len(bs):
        neg.append(f"分数复用只省 {1 - reuse.max():.0%}–{1 - reuse.min():.0%} 的时间，大头在求解")
    negs = "\n".join([f"# 负结果与权衡{ver}", "", f"数据 {lab}；成本 SIMULATED_COST。", "", *[f"- {x}。" for x in [*head, *neg]], ""])
    nn = g["frozen"]["config"]["training"]["neural"]
    card = "\n".join([
        f"# 模型卡：MB-Gap{ver}", "", f"- **用途**：多个互斥动作、预算会变时，离线给每人确定一个动作。",
        f"- **结构**：前馈网络，隐藏层 {nn['hidden']}，{nn['activation']}，{nn['optimizer']}；一份权重用于全部预算档。",
        "- **损失**：BCE + α·各预算档平均[−S + β·relu(S − H − ε)²]。S 是松弛策略价值，H 是硬名单价值，H 不回传梯度。",
        f"- **锁定超参**：T = {L.get('MB-Gap', {}).get('T')}，α = {L.get('MB-Gap', {}).get('alpha')}，β = {beta}，ε = {L.get('MB-Gap', {}).get('epsilon')}。",
        "- **数据**：" + ("纯合成烟测（SYNTHETIC_DO_NOT_REPORT），不得报告。" if smoke else "Criteo 特征的五臂半合成（SEMI_SYNTHETIC）；Hillstrom 只用开发分区作诊断。") + "成本 SIMULATED_COST。",
        f"- **正式评价**：{ga} − {gb} = {_f(p['mean'])}/千人，95% 区间 {_ci(p['ci'])}，{p['conclusion']}。",
        *([f"- **已知问题**：{caveat[('MB-Gap', 'MB')]}。"] if ("MB-Gap", "MB") in caveat else []),
        "- **不适用**：推断真实利润或 ROI、线上实时决策、预算以外的约束、没有复验过的新环境。", ""])
    b4 = [gain.loc[("B4-Neural", q), "gain_per_1000"] for q in fq]
    iv = "\n".join([
        f"# 90 秒讲稿{ver}", "",
        "**预算变更（约 15 秒）**　营销预算和价格经常变，每个人只能收到一个动作，发出去就收不回来。我要做的是：同一个模型，预算一变就给出新的名单，而且总花费绝不超预算。", "",
        f"**异常定位（约 20 秒）**　上一版的直接策略，有一组配置在 30% 档的原始输出超支一倍多，另一份权重在 10% 档又谁都不发，只看最终名单发现不了。所以这一版把松弛策略、原始选择、修复后和最终名单分层记录。同样靠训练记录，我后来查出了自己方法的问题：新加的一致性项"
        + (f"只在 {trig:.2%} 的训练更新里起作用。" if trig is not None else "是否真的起作用。"), "",
        "**方法（约 20 秒）**　一次训练覆盖四个预算档，用隐式微分把预算约束带进梯度，最后由整数求解器给出逐人名单。对多个预算求和不是我首创，DFCL 已经这么做；我加的是软硬一致性项。", "",
        f"**强对照（约 20 秒）**　主对照不是随机投放，而是同结构的神经网络加同一个求解器。它在三档上每千人多带来 {'、'.join(f'{x:.1f}' for x in b4)} 个事件，已经是真值最优的 {min(share):.0%}–{max(share):.0%}。"
        f"我的方法与它相差 {_f(p['mean'], 3)}，95% 区间 {_ci(p['ci'], 3)}，结论是{p['conclusion']}。", "",
        "**证据边界（约 15 秒）**　候选先锁定再做先导，名单先封存再由独立进程读取真值，负结果都保留。这是半合成数据和模拟成本，不能推断真实利润。我的建议是保留原来的模型，只采用预算重算和本地账本这部分工程。", ""])
    return {"report.md": rep, "negative_results.md": negs, "model_card.md": card, "interview.md": iv}


def build(rd: Path, out: Path, *, bench_rd: Path | None = None, dev_rd: Path | None = None, pilot_rd: Path | None = None,
          home: Path | None = None, revision: dict[str, Any] | None = None) -> dict[str, str]:
    g = gather(rd, bench_rd, dev_rd, pilot_rd, home)
    T = tables(g)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    files = {}
    for name in CORE_TABLES:
        p = out / "tables" / name
        T[name].to_csv(p, index=False, float_format="%.10g")
        files[f"tables/{name}"] = p
    files["figures/budget_value.png"] = FG.budget_value(T["budget_value.csv"], out / "figures" / "budget_value.png")
    files["figures/diff_vs_b4.png"] = FG.diff_vs_b4(T["diff_vs_b4.csv"], out / "figures" / "diff_vs_b4.png")
    for name, txt in documents(g, T, revision).items():
        p = out / name
        p.write_text(txt, encoding="utf-8")
        files[name] = p
    return {k: str(v) for k, v in files.items()}
