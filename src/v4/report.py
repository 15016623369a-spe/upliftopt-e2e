"""V4 M9 报告生成：只读已存聚合结果（JSON / CSV），确定性输出；运行时字段单独存放（runtime.json）。

产出：report.md、negative_results.md、model_card.md、interview.md、tables/*.csv（核心表）。不导出 ID、逐行名单、权重、密钥或路径。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.v3.run import load_json

CORE_TABLES = ("primary.csv", "secondary.csv", "per_q.csv", "oracle_summary.csv", "diagnostics_summary.csv", "engineering.csv",
               "bench_summary.csv", "ledger_summary.csv")


def _f(x: Any, nd: int = 4, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci(c: list | None, nd: int = 4) -> str:
    return "—" if not c or c[0] is None else f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def gather(rd: Path, bench_rd: Path | None, dev_rd: Path | None, pilot_rd: Path | None) -> dict[str, Any]:
    fz = rd / "freeze" if (rd / "freeze" / "protocol.yaml").is_file() else rd
    g: dict[str, Any] = {"run": load_json(rd / "run.json"), "contrasts": load_json(rd / "contrasts.json"),
                         "summary": load_json(rd / "eval_summary.json"), "protocol": yaml.safe_load((fz / "protocol.yaml").read_text()),
                         "freeze": load_json(fz / "freeze_manifest.json"), "reps": pd.read_csv(rd / "paired_reps.csv"),
                         "mech": pd.read_csv(rd / "mechanism.csv"), "oracle": pd.read_csv(rd / "oracle.csv"),
                         "diag": pd.read_csv(rd / "diagnostics.csv"), "eng": pd.read_csv(rd / "engineering.csv"),
                         "pv": pd.read_csv(rd / "policy_value.csv"), "frozen": load_json(fz / "frozen_config.json")}
    lock_src = dev_rd or rd
    g["lock"] = load_json(lock_src / "candidate_lock.json") if (lock_src / "candidate_lock.json").is_file() else None
    g["falsification"] = pd.read_csv(lock_src / "falsification.csv") if (lock_src / "falsification.csv").is_file() else None
    psrc = pilot_rd or rd
    g["power"] = load_json(psrc / "power.json") if (psrc / "power.json").is_file() else None
    g["resource"] = load_json(psrc / "resource_plan.json") if (psrc / "resource_plan.json").is_file() else None
    b = bench_rd or rd
    g["bench"] = pd.read_csv(b / "bench" / "bench.csv") if (b / "bench" / "bench.csv").is_file() else None
    g["ledger"] = load_json(b / "ledger_tests.json") if (b / "ledger_tests.json").is_file() else None
    g["demo_check"] = (b / "demo_check.md").read_text() if (b / "demo_check.md").is_file() else None
    g["bench_env"] = load_json(b / "bench" / "environment.json") if (b / "bench" / "environment.json").is_file() else None
    return g


def tables(g: dict[str, Any]) -> dict[str, pd.DataFrame]:
    C = g["contrasts"]
    p = C["primary"]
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
                                        "degenerate": s["degenerate"], "supported": s["supported"]} for s in C["secondary"]])
    t["per_q.csv"] = pd.DataFrame([{"q": k, "mean_per_1000": v["mean"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1]}
                                   for k, v in {**p["per_q"], **p["extrapolation"]}.items()])
    o = g["oracle"]
    om = o[o.layer.isin(["main", "extrapolation"])]
    t["oracle_summary.csv"] = (om.groupby(["method", "q"]).agg(regret_lo=("regret_lo_per_1000", "mean"), regret_hi=("regret_hi_per_1000", "mean"),
                                                             exact_small_batch=("exact_regret_per_1000_mean", "mean"),
                                                             certified_share=("oracle_claim", lambda s: float((s == "CERTIFIED").mean())))
                               .reset_index().round(6))
    d = g["diag"]
    rows = []
    for lay, sub in d.groupby("layer"):
        if lay == "stress_gneg_on_G1_lists":
            for (q, m), s in sub.groupby(["q", "method"]):
                rows.append({"layer": lay, "key": f"q{int(q)}/{m}", "value": float(s.v_minus_a0.mean()), "n": len(s)})
            continue
        key = {"diag_seed": "seed", "diag_cost": ["scenario", "budget_mode"], "diag_world": "world"}[lay]
        for k, s in sub.groupby(key):
            rows.append({"layer": lay, "key": "/".join(map(str, k)) if isinstance(k, tuple) else str(k),
                         "value": float(s.d_gap_minus_b4.mean()), "n": len(s)})
    t["diagnostics_summary.csv"] = pd.DataFrame(rows).round(6)
    t["engineering.csv"] = g["eng"].round(6)
    if g["bench"] is not None:
        b = g["bench"]
        w = b[b.kind == "warm"][["arms", "n", "path", "status", "p50_ms", "p95_ms", "throughput_rows_s", "peak_rss_mb", "cache_hit_rate",
                                 "latency_ratio_vs_full", "same_lists_as_full_recompute"]]
        c = b[b.kind == "cold"].groupby(["arms", "n"]).agg(cold_e2e_ms=("e2e_ms", lambda s: ";".join(f"{x:.1f}" for x in s))).reset_index()
        t["bench_summary.csv"] = w.merge(c, on=["arms", "n"], how="left").round(3)
    else:
        t["bench_summary.csv"] = pd.DataFrame()
    if g["ledger"] is not None:
        t["ledger_summary.csv"] = pd.DataFrame([{"scenario": k, "pass": v["pass"]} for k, v in g["ledger"]["scenarios"].items()])
    else:
        t["ledger_summary.csv"] = pd.DataFrame()
    return t


def report_md(g: dict[str, Any], T: dict[str, pd.DataFrame]) -> dict[str, str]:
    C, P, S, run = g["contrasts"], g["protocol"], g["summary"], g["run"]
    p = C["primary"]
    lab = C["label"]
    smoke = run["mode"] == "smoke"
    sec = {(" − ".join(s["contrast"])): s for s in C["secondary"]}
    mech = g["mech"].set_index("contrast")
    soft = mech[mech.index.str.contains("软 / 硬")]
    L = g["lock"]["methods"] if g["lock"] else {}
    bgrid = sorted(g["frozen"]["config"].get("search", {}).get("mb_gap", {}).get("beta", [])) if "search" in g["frozen"]["config"] else []
    beta = L.get("MB-Gap", {}).get("beta")
    edge = ("（网格上界，披露）" if bgrid and beta == bgrid[-1] else "（网格下界，披露）" if bgrid and beta == bgrid[0] else "") if beta else ""
    pw = g["power"] or {}
    floor = bool(pw) and pw.get("recommended_R") == pw.get("r_min") and max(pw.get("R0", {}).values() or [0]) < (pw.get("r_min") or 0)
    pvc = g["pv"][g["pv"].layer == "diag_cost"]
    same_budget = bool(len(pvc)) and bool((pvc.pivot_table(index=["block", "scenario", "q", "method"], columns="budget_mode", values="budget")
                                            .pipe(lambda x: (x["q"] == x["s0_abs"]).all())))
    hdr = [f"# UpliftOpt V4.0 · 正式评价报告（{run['run_id']}）", "",
           f"> 数据标签 **{lab}** · 成本 **SIMULATED_COST**（不推断真实利润或线上 ROI）" +
           ("\n> **烟测（纯合成），不得报告任何数字。**" if smoke else "\n> 结论只适用于该半合成仿真环境（Criteo 特征五臂、固定效应公式）。"), "",
           f"协议哈希 `{g['freeze']['protocol_sha256'][:16]}` · 冻结哈希 `{g['freeze']['frozen_sha256'][:16]}` · 候选锁 `{P['lock_sha256'][:16]}` · "
           f"源码 `{run['source']['source_sha256'][:16]}`", ""]
    body = ["## 1. 唯一主比较", "",
            f"{p['contrast'][0]} − {p['contrast'][1]}，G1/S0，每重复先等权平均 q = {'/'.join(map(str, p['q']))} 的硬名单真值差（每千人期望事件），"
            f"再跨 R = {p['R']} 个独立重复做配对 t。", "",
            "| 估计 | 95% 配对 t 区间 | 结论 | 重抽 10,000 次分位（敏感性） | DR 口径均值 |", "|---|---|---|---|---|",
            f"| {_f(p['mean'])} | {_ci(p['ci'])} | **{p['conclusion']}** | {_ci(p['resample_ci'])} | {_f(p['dr_based']['mean'])} |", "",
            "分档：" + "；".join(f"{k} {_f(v['mean'])} {_ci(v['ci'])}" for k, v in p["per_q"].items()) +
            f"。65% 外推（单列，不换基线）：{_f(p['extrapolation']['q65']['mean'])} {_ci(p['extrapolation']['q65']['ci'])}。"
            f"最差重复最差档：{_f(p['worst_q_diff_min'])}。", "",
            "判读规则（冻结前登记）：区间含零写证据不足；上界 < 0 写退化；下界 > 0 仅支持该仿真环境平均改善。不显著不等于等效。", "",
            "## 2. 贡献拆开判定", "",
            "| 问题 | 证据（每千人，R 重复配对） | 判定 |", "|---|---|---|"]
    def row(q: str, key: str) -> str:
        s = sec.get(key)
        if s is None:
            return f"| {q} | — | — |"
        return (f"| {q} | {key}：{_f(s['mean'])} {_ci(s['ci'])}，Holm p {_f(s['p_holm'], 3, False) if s['p_holm'] is not None else '—'} | "
                f"{'支持' if s['supported'] else '不支持（未达方向、区间与 Holm 三条）'} |")
    body += [row("多预算训练有用吗", "MB − D1-30"), row("一致性项有用吗", "MB-Gap − MB"), row("隐式梯度有用吗", "MB − MB-Stop"),
             row("多动作值得吗", "MB-Gap − MB-Gap-single"),
             "| 工程能力改善吗 | 一份 MB 共用四档 vs 四份单预算 D1（开发块）；分数复用、冷暖时延与本地事务正确性（见 §5） | 只对明确参照报告；B4 已支持免重训，免重训本身不是算法首创 |", ""]
    if len(soft):
        body += ["软、硬价值分开报（跨重复与三档平均，每千人真值）：" + "；".join(
            f"{i.split('：')[0]} 软 {r['soft_value_per_1000']:.4f} / 硬 {r['hard_value_per_1000']:.4f}" for i, r in soft.iterrows()) +
            "。仅凭软硬差缩小不能宣布成功。", ""]
    o = T["oracle_summary.csv"]
    body += ["## 3. 真值遗憾", "",
             f"同掩码、成本与 B 的真值分配：U < W 失败 {S['oracle']['u_lt_w_failures']} 处；整批证书占比 {S['oracle']['certified_share']:.3f}"
             f"（只在有证书时称最优）。{S['oracle']['small_batches']} 个 {S['oracle']['batch_rows']} 人小批 MILP 精确遗憾（每千人，均值）：" +
             "；".join(f"{m} {o[(o.method == m) & (o.q.isin(P['formal_q']))].exact_small_batch.mean():.3f}"
                      for m in ("A0", "B4-Neural", "MB", "MB-Gap") if m in set(o.method)) + "。", ""]
    ds = T["diagnostics_summary.csv"]
    body += ["## 4. 诊断（冻结前登记的范围，不作新增独立重复）", ""]
    nfb = P["diagnostics"]["first_blocks"]
    for lay, name in (("diag_seed", f"种子复验（前 {nfb} 块）"), ("diag_cost", "成本场景（复用 S0 模型）"), ("diag_world", "世界（各自重训）")):
        s = ds[ds.layer == lay]
        if len(s):
            body.append(f"- {name}：MB-Gap − B4-Neural " + "；".join(f"{r.key} {_f(r.value)}" for r in s.itertuples()))
    body.append(f"- 零效应 G0：全策略真值差与遗憾为零 = {S['diagnostics']['g0_all_zero']}；负效应 G−：真值分配全员 A0（不强迫用完预算）= "
                f"{S['diagnostics']['gneg_oracle_all_a0']}")
    st = ds[ds.layer == "stress_gneg_on_G1_lists"]
    if len(st):
        body.append("- 盲目投放压力测试（固定 G1 名单以 G− 真值重评分，相对 A0）：" + "；".join(f"{r.key} {_f(r.value)}" for r in st.itertuples()))
    if same_budget:
        body.append("- 成本场景的“同 q”与“同 S0 绝对预算”两种口径在本配置下逐档预算相同（各场景 Bmax 相等），两列结果因此一致。")
    body.append("")
    if g["lock"]:
        fz = g["falsification"]
        nf = int(fz["mechanism_fails"].sum()) if fz is not None and "mechanism_fails" in fz else None
        body += ["## 5. 开发选择、先导与工程", "",
                 f"- 候选锁（开发块 0、G1/S0、seed 42，Select 12/35% 平均硬 DR）：MB-Gap β = {beta}{edge}、"
                 f"MB T/α = {L.get('MB', {}).get('T')}/{L.get('MB', {}).get('alpha')}、单付费臂 = A{L.get('MB-Gap-single', {}).get('arm')}；"
                 f"MB-Gap 上游搜索成本 = MB 与 MB-Stop 的 T×α 网格 8 次 + β 网格 4 次。" +
                 (f"M4 主动证伪：{nf} 个（配置 × 档）MB-Gap 相对 MB 只是软值下滑而硬值未改善。" if nf is not None else "")]
    if g["power"]:
        pw = g["power"]
        body.append(f"- 先导（{pw['n_pilot_blocks']} 块，只测方差与资源）：s = {pw['s_per_1000']:.4f}/千人，R₀ = {pw['R0']}，"
                    f"s 加倍 {pw['R0_if_s_doubled']}；推荐 R = {pw['recommended_R']}" + (f"（R ≥ {pw['r_min']} 的下限起作用）" if floor else "")
                    + "。先导不能保证正式功效。")
    e = T["engineering.csv"]
    if len(e):
        body.append(f"- 工程对照（开发块 Select，DR）：四份单预算 D1 合计训练 {e.d1_train_s_total_4.iloc[0]:.1f}s、{int(e.d1_bytes_total_4.iloc[0])} 字节；"
                    f"一份 MB 训练 {e.mb_train_s_once.iloc[0]:.1f}s、{int(e.mb_bytes_once.iloc[0])} 字节；未见预算 D1 须重训，MB 只重算名单。"
                    "对应档硬 DR：" + "；".join(f"q{int(r.q)} D1 {r.d1_select_hard_dr_per_1000:.3f} vs MB {r.mb_select_hard_dr_per_1000:.3f}"
                                            for r in e.itertuples()) + "。")
    b = T["bench_summary.csv"]
    if len(b):
        body.append("- 性能（纯合成，同机同线程；无事先服务时限，只报实测，不做生产达标声明）：" + "；".join(
            f"{int(r.arms)} 臂 {int(r.n):,} 人 {r.path} P50 {r.p50_ms:.1f} ms / P95 {r.p95_ms:.1f} ms"
            for r in b.itertuples() if r.path in ("full_recompute", "score_reuse")) + "。")
    lg = T["ledger_summary.csv"]
    if len(lg):
        body.append(f"- 本地账本：{int(lg['pass'].sum())}/{len(lg)} 个场景通过（含 100/72/80/60、余额 10 两笔 7 并发、崩溃回滚、乱序与重复请求）。")
    if g["demo_check"]:
        body.append("- 演示：" + ("已有与页面哈希一致的视觉检查记录" if "视觉检查：未验" not in g["demo_check"] else "视觉检查未验") +
                    "；页面金额与 CLI 回执一致性见 demo_check.md。")
    body += ["", "## 6. 有效性与局限", "",
             f"- 正式结论有效：{C['valid']}" + (f"（{'；'.join(C['invalid_reasons'])}）" if C["invalid_reasons"] else "") +
             "；漏单元或超支即无效，未做完整案例筛选。",
             f"- {P['limitations']}。多模型种子、预算、复用块的世界和用户均不作为新增独立重复。", "",
             "## 7. 建议（H4，须负责人决定）", ""]
    if p["conclusion"] == "仅支持该仿真环境平均改善":
        body.append("- 主比较在该仿真环境下平均改善；是否换正式策略、做新实验或上线，由负责人决定（Agent 不推送、不合并、不上线）。")
    else:
        body.append("- 建议保留 B4-Neural 作为正式策略；仅采纳已验证的工程能力（共享模型多档重算、本地账本），或在负责人批准后复验。")
    rep = "\n".join(hdr + body) + "\n"
    negs = ["# 负结果与权衡（V4）", "", f"数据标签 {lab}；成本 SIMULATED_COST。", ""] + [f"- {x}" for x in S.get("negative_results", [])]
    if g["falsification"] is not None and "mechanism_fails" in g["falsification"]:
        negs.append(f"- 开发期 M4 主动证伪：{int(g['falsification']['mechanism_fails'].sum())} 个（配置 × 档）MB-Gap 软值下降而硬值未改善。")
    if edge:
        negs.append(f"- 开发选择的 β = {beta} 落在搜索网格边界{edge}；未外扩网格，冻结后不再调整。")
    if same_budget:
        negs.append("- 成本场景的两种预算口径在本配置下重合，不能区分“同 q”与“同绝对预算”的效应。")
    if floor:
        negs.append(f"- 先导配对差标准差很小，R 由 R ≥ {pw['r_min']} 的下限决定；先导不能保证正式功效。")
    card = ["# 模型卡：MB-Gap（V4 候选）", "", "- 任务：多动作互斥、预算与价格变化下的离线批量硬名单分配（逐人一个动作）。",
            f"- 结构：前馈网络（隐藏层 {g['frozen']['config']['training']['neural']['hidden']}，"
            f"{g['frozen']['config']['training']['neural']['activation']}，{g['frozen']['config']['training']['neural']['optimizer']}），一次训练共用多档预算；"
            "损失 = BCE + α·mean_q[−S + β·relu(S − H − ε)²]，H 来自 V3 分配器（无梯度）。",
            f"- 锁定超参：{json.dumps({k: L.get('MB-Gap', {}).get(k) for k in ('T', 'alpha', 'beta', 'epsilon')}, ensure_ascii=False)}",
            ("- 数据：纯合成烟测（SYNTHETIC_DO_NOT_REPORT），不得报告。" if smoke else
             "- 数据：Criteo 特征五臂半合成（SEMI_SYNTHETIC）；Hillstrom 只用开发分区作诊断。") + "成本 SIMULATED_COST。",
            f"- 正式评价：{p['contrast'][0]} − {p['contrast'][1]} = {_f(p['mean'])}/千人，95% 区间 {_ci(p['ci'])}，{p['conclusion']}。",
            "- 不适用：真实利润 / ROI 推断、线上实时决策、价格以外的约束、未经复验的新世界。", "- 风险：β 取在网格上界；"
            "软值改善不等于硬值改善；共享特征池限制外推。", ""]
    iv = ["# 面试讲稿要点（如实）", "", f"1. 问题：同一模型在预算与价格变化时能否持续给出更高价值的硬名单？唯一主比较 {p['contrast'][0]} − {p['contrast'][1]}。",
          f"2. 结果：{_f(p['mean'])}/千人，{_ci(p['ci'])}，{p['conclusion']}（R = {p['R']}，配对 t；重抽仅作敏感性）。不显著不等于等效。",
          "3. 方法学：开发 / 先导 / 正式三段隔离；先锁候选再算功效；名单先封存后由独立进程解封；访问日志哈希链；冻结文件只读；签收绑定协议与冻结哈希。",
          "4. 工程：一份权重多档重算；分数缓存键含模型、预处理、特征、行序与动作版本；SQLite 账本 plan/commit/cancel/replan，"
          "并发与崩溃下零重复扣费、零新增超支。", "5. 负结果：见 negative_results.md；最差档恶化与机制不支持如实披露。", ""]
    return {"report.md": rep, "negative_results.md": "\n".join(negs) + "\n", "model_card.md": "\n".join(card), "interview.md": "\n".join(iv)}


def build(rd: Path, out: Path, *, bench_rd: Path | None = None, dev_rd: Path | None = None, pilot_rd: Path | None = None) -> dict[str, str]:
    g = gather(rd, bench_rd, dev_rd, pilot_rd)
    T = tables(g)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    files = {}
    for name, df in T.items():
        p = out / "tables" / name
        df.to_csv(p, index=False, float_format="%.10g")
        files[f"tables/{name}"] = p
    for name, txt in report_md(g, T).items():
        p = out / name
        p.write_text(txt, encoding="utf-8")
        files[name] = p
    return {k: str(v) for k, v in files.items()}
