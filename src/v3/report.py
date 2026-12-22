"""M7 · 报告（--through M7 只从已有评价结果出报告）。

首屏：主差、95% 区间、机制差、最佳单动作对照与超支数；附预算曲线、动作切换热图、配对差图（Hillstrom）/遗憾界图（半合成）、
激活率、剩余点数、耗时、内存、负结果与复现命令。两线报告分开；数据、ID、权重与密钥不进入交付；两次只读重建必须逐字节一致。
H4 措辞：主差区间含零 → 证据不足；上界<0 → 退化；下界>0 → 仅支持回顾性正差；机制差未通过 Holm 校正不得归功于隐式梯度；
δ 未设不判断商业意义；仅胜统一组合、未胜最佳单动作时不声称多动作选择产生额外价值。
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v3.errors import AcceptanceError, DependencyError
from src.v3.freeze import verify_freeze
from src.v3.run import (STAGES, RunContext, StageResult, atomic_write_bytes, load_json, sha256_bytes, sha256_file)

EV = "eval"
ALLOWED_EXT = (".md", ".png", ".csv", ".json", ".jsonl")
COLORS = {"D1-Implicit": "#257de0", "D1-StopGrad": "#f47230", "P1": "#00b894", "B4-Tree": "#f2a600", "B4-Neural": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = ("B4-Tree", "B4-Neural", "B4", "P1", "D1-StopGrad", "D1-Implicit")


def interpret(lo: float, hi: float) -> str:
    if lo > 0:
        return "下界>0：仅支持回顾性正差"
    if hi < 0:
        return "上界<0：退化"
    return "区间含零：证据不足"


# ---------------------------------------------------------------- 图
def _fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    _fig().close(fig)
    return buf.getvalue()


def budget_curve(pv: pd.DataFrame, value_col: str, ylabel: str) -> bytes | None:
    sub = pv[(pv.layer.isin(["budget", "primary"])) & (pv.scenario == "S0") & (pv.outcome == "y") &
             pv.method.isin(COLORS)]
    sub = sub[sub.seed == sub.seed.min()]
    if sub["q_pct"].nunique() < 2:
        return None
    plt = _fig()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m, c in COLORS.items():
        g = sub[sub.method == m].sort_values("q_pct")
        if len(g):
            ax.plot(g["q_pct"], 1000 * g[value_col], color=c, lw=2, marker="o", ms=5, label=m)
    ax.set_xlabel("budget share q (% of Bmax)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.18))
    return _png(fig)


def switch_heatmap(sw: pd.DataFrame, k: int) -> bytes:
    plt = _fig()
    M = np.zeros((k, k), dtype=int)
    for _, r in sw.iterrows():
        M[int(r["from"][1:]), int(r["to"][1:])] = r["n"]
    fig, ax = plt.subplots(figsize=(1.2 + 0.7 * k, 1.0 + 0.6 * k))
    ax.imshow(M, cmap="Blues", vmin=0)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8,
                    color="#ffffff" if M[i, j] > M.max() * 0.6 else INK)
    ax.set_xticks(range(k), [f"A{j}" for j in range(k)])
    ax.set_yticks(range(k), [f"A{j}" for j in range(k)])
    ax.set_xlabel("D1-Implicit action")
    ax.set_ylabel("B4 action")
    for s in ax.spines.values():
        s.set_visible(False)
    return _png(fig)


def interval_plot(rows: list[tuple[str, float, float, float]], xlabel: str) -> bytes:
    plt = _fig()
    fig, ax = plt.subplots(figsize=(6.0, 0.6 + 0.5 * len(rows)))
    for i, (name, pt, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=COLORS["D1-Implicit"], lw=2)
        ax.plot([pt], [y], "o", color=COLORS["D1-Implicit"], ms=6)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8)
    return _png(fig)


# ---------------------------------------------------------------- 报告正文
def build_bundle(rd: Path, cfg, ctx_identity: dict[str, Any], command_base: str) -> dict[str, bytes]:
    ev = rd / EV
    k = cfg.n_actions
    lm = load_json(ev / "lists_manifest.json")
    em = load_json(ev / "eval_manifest.json")
    pv = pd.read_csv(ev / "policy_value.csv")
    sw = pd.read_csv(ev / "action_switch.csv")
    mech = pd.read_csv(ev / "mechanism.csv")
    bs = load_json(ev / "bootstrap.json")
    pu = lm["primary_unit"]
    label = ctx_identity["labels"]["data"]
    hill = cfg.dataset == "hillstrom"
    real = cfg.mode_cfg(ctx_identity["mode"])["source"] == "real"
    out: dict[str, bytes] = {}
    for name in ("policy_value.csv", "action_switch.csv", "mechanism.csv"):
        out[name] = (ev / name).read_bytes()
    out["bootstrap.json"] = (ev / "bootstrap.json").read_bytes()
    oracle = None
    if not hill:
        out["oracle.csv"] = (ev / "oracle.csv").read_bytes()
        oracle = pd.read_csv(ev / "oracle.csv")
    acc = []
    for f in sorted((rd / "access").glob("M*.jsonl")):
        acc += [json.loads(x) for x in f.read_text().splitlines()]
    out["access_log.jsonl"] = "".join(json.dumps({kk: r[kk] for kk in ("stage", "partition", "kind", "granted", "reason",
                                                                       "n_rows", "time")}, ensure_ascii=False) + "\n"
                                      for r in acc).encode()

    P = pv[(pv.unit == pu) & (pv.outcome == "y")].set_index("method")
    val = P["dr_value"]
    over = int(pv["overspend"].sum()) + int(lm["overspend_lists"])
    L: list[str] = [f"# UpliftOpt-E2E V3.1 · 离线报告 · {cfg.dataset}/{ctx_identity['mode']}/{ctx_identity['run_id']}", "",
                    f"数据标签 **{label}** · 成本标签 SIMULATED_COST" + (" · 旧 Test 已用于 V2，本结果属回顾性分析" if hill and real else "")
                    + (" · 合成数据，仅检查软件行为，不得报告" if label == "SYNTHETIC_DO_NOT_REPORT" else ""), "",
                    "## 首屏", ""]
    first: dict[str, Any] = {}
    if bs.get("applicable"):
        c = bs["contrasts"]
        pr = c[bs["primary"]]
        first["primary"] = (pr["point"], pr["ci_low"], pr["ci_high"])
        L.append(f"- **主比较 D1−B4**（{pu.split('__')[2]}，q={pu.split('__')[3][1:]}%，种子 42，Test {lm['n_test']} 人，"
                 f"每千人 DR 估计增量访问）：**{pr['point']:+.2f}**，95% 区间 [{pr['ci_low']:+.2f}, {pr['ci_high']:+.2f}]，"
                 f"p≈{pr['p_value']:.3f}。{interpret(pr['ci_low'], pr['ci_high'])}。")
        mk = c["D1-Implicit-D1-StopGrad"]
        verdict = ("通过 Holm 校正" if mk["p_holm"] < 0.05 and mk["ci_low"] > 0 else "未通过校正，不得归功于隐式梯度")
        L.append(f"- **机制差 D1−StopGrad**：{mk['point']:+.2f} [{mk['ci_low']:+.2f}, {mk['ci_high']:+.2f}]，Holm p={mk['p_holm']:.3f}；{verdict}。")
        for nm in ("P1-B4", "D1-Implicit-P1"):
            x = c[nm]
            L.append(f"- 次要 {nm}：{x['point']:+.2f} [{x['ci_low']:+.2f}, {x['ci_high']:+.2f}]，Holm p={x['p_holm']:.3f}"
                     "（D1 与 P1 目标与解码不同，差异不能全部归因于隐式微分）。")
        if bs.get("unstable"):
            L.append("- 切点不稳或并列过多：已补做子抽样，解释降级（见 bootstrap.json）。")
    else:
        o = oracle[oracle.unit == pu].set_index("method")
        d_true = o.loc["D1-Implicit", "true_value"] - o.loc["B4", "true_value"]
        d_dr = val["D1-Implicit"] - val["B4"]
        first["primary"] = (1000 * d_true,)
        L.append(f"- **主比较 D1−B4（已知真值）**：{1000 * d_true:+.2f}/千人；DR 估计 {1000 * d_dr:+.2f}。"
                 "Bootstrap 不适用（真值评价）；单次仿真不主张区间覆盖率。")
        dm = o.loc["D1-Implicit", "true_value"] - o.loc["D1-StopGrad", "true_value"]
        L.append(f"- **机制差 D1−StopGrad（真值）**：{1000 * dm:+.2f}/千人（单次仿真，描述性）。")
        L.append(f"- 遗憾界（每千人，主单元）：" + "，".join(
            f"{m} [{o.loc[m, 'regret_low_per_1000']:.2f}, {o.loc[m, 'regret_high_per_1000']:.2f}]" for m in COLORS if m in o.index) + "。")
    single = val.get("diag:B4_best_single")
    uni = val.get("diag:uniform")
    d_single, d_uni = 1000 * (val["D1-Implicit"] - single), 1000 * (val["D1-Implicit"] - uni)
    claim = ("仅胜统一组合、未胜最佳单动作：不声称多动作选择产生额外价值" if d_uni > 0 >= d_single else
             "胜过最佳单动作（点估计，描述性）" if d_single > 0 else "未胜统一组合")
    L.append(f"- **最佳单动作对照**：D1 − B4 最佳单动作 {d_single:+.2f}，D1 − 统一组合 {d_uni:+.2f}（每千人，描述性）；{claim}。")
    L.append(f"- **超支数**：{over}（所有 Test 名单）。实用阈值 δ 未设，不判断商业意义。")
    first["overspend"] = over

    L += ["", "## 主单元动作结构与资源（Test）", "", "| 方法 | DR 值 | 花费 / 预算 | " + " | ".join(f"A{j}" for j in range(k)) + " | 单臂 |",
          "|---|---:|---:|" + "---:|" * k + "---|"]
    for m in [*METHODS, "diag:A0_none", "diag:uniform", "diag:segment", "diag:B4_best_single"]:
        if m in P.index:
            r = P.loc[m]
            L.append(f"| {m} | {r['dr_value']:.4f} | {int(r['spend'])} / {int(r['budget'])} | " +
                     " | ".join(f"{r[f'share_A{j}']:.3f}" for j in range(k)) + f" | {'是' if r['single_paid_arm'] else ''} |")
    if hill and (pv.outcome == "y2").any():
        y2 = pv[(pv.unit == pu) & (pv.outcome == "y2")].set_index("method")["dr_value"]
        L += ["", f"次要结果 conversion（冻结 visit 名单）：D1−B4 {1000 * (y2['D1-Implicit'] - y2['B4']):+.2f}/千人（描述性）。"]
    L += ["", "## 机制与激活", "", "| 单元 | D1−StopGrad | D1−B4 | 名单差异 | 训练激活率 |", "|---|---:|---:|---:|---:|"]
    for _, r in mech.iterrows():
        L.append(f"| {r['unit']} | {r['D1_minus_StopGrad_per_1000']:+.2f} | {r['D1_minus_B4_per_1000']:+.2f} | "
                 f"{r['list_differs_share']:.3f} | {'' if pd.isna(r['train_activation_rate']) else f'{r['train_activation_rate']:.2f}'} |")
    L += ["", "其余单元默认只报描述性差异；种子不是独立用户。"]

    ylab = "true value per 1000" if not hill else "DR value per 1000"
    vcol = "true_value" if not hill else "dr_value"
    src = pv if hill else oracle.assign(outcome="y")
    bc = budget_curve(src, vcol, ylab)
    if bc is not None:
        out["budget_curve.png"] = bc
        L += ["", "## 预算曲线", "", "![预算曲线](budget_curve.png)"]
    out["action_switch.png"] = switch_heatmap(sw, k)
    L += ["", "## 动作切换（B4 → D1-Implicit，主单元）", "", "![动作切换](action_switch.png)", "",
          f"切换贡献合计 {sw['value_per_1000'].sum():+.2f}/千人（对角线为 0）；花费差 {int(sw['cost_diff'].sum()):+d} 点（同一上限下）。"]
    if bs.get("applicable"):
        rows = [(nm, x["point"], x["ci_low"], x["ci_high"]) for nm, x in bs["contrasts"].items()]
        out["paired_diff.png"] = interval_plot(rows, "paired difference per 1000 (95% bootstrap interval)")
        L += ["", "## 配对差", "", "![配对差](paired_diff.png)", "",
              f"{bs['reps']} 次配对 Bootstrap（每轮重算 Bmax、B 并重解名单），失败轮 {len(bs['failed_rounds'])}，"
              f"并列比例 {max(bs['tie_share'].values()):.4f}，λ 变异系数 {max(bs['lambda_cv'].values()):.3f}。"]
    else:
        o = oracle[oracle.unit == pu]
        rows = [(r["method"], r["regret_high_per_1000"], r["regret_low_per_1000"], r["regret_high_per_1000"])
                for _, r in o.iterrows() if r["method"] in COLORS]
        out["regret.png"] = interval_plot(rows, "regret bound per 1000 [max(0, L-V), U-V]")
        g0 = oracle[oracle.world == "G0"]
        L += ["", "## 遗憾界与真值", "", "![遗憾界](regret.png)", "",
              f"DR 减真值（主单元，每千人）：" + "，".join(f"{r['method']} {r['dr_minus_truth_per_1000']:+.2f}"
                                                for _, r in o.iterrows() if r["method"] in COLORS) + "。"
              + (f" G0 零效应：真值差最大 {g0['true_minus_reference_per_1000'].abs().max():.1e}，遗憾上界最大 "
                 f"{g0['regret_high_per_1000'].abs().max():.1e}。" if len(g0) else "")]
    times = {s: load_json(rd / "manifest" / f"{s}.json")["elapsed_s"] for s in STAGES[:7]}
    rss = max(load_json(rd / "manifest" / f"{s}.json")["peak_rss"] for s in STAGES[:7])
    neg = []
    if bs.get("applicable"):
        pr = bs["contrasts"][bs["primary"]]
        if pr["ci_low"] <= 0:
            neg.append("主比较 D1−B4 未显示可靠正差")
        if bs["contrasts"]["D1-Implicit-D1-StopGrad"]["p_holm"] >= 0.05:
            neg.append("隐式梯度相对 StopGrad 未通过校正")
    spa = pv[(pv.single_paid_arm == True) & ~pv.method.str.startswith("diag:")]  # noqa: E712
    if len(spa):
        neg.append(f"{spa['unit'].nunique()} 个单元出现只用一个付费臂的名单")
    L += ["", "## 资源、负结果与复现", "",
          f"- 各阶段耗时（秒）：{', '.join(f'{s} {v:.1f}' for s, v in times.items())}；峰值内存 {rss / 1e9:.2f} GB；"
          f"剩余点数（主单元 D1）{int(P.loc['D1-Implicit', 'slack'])}。",
          f"- 负结果：{'；'.join(neg) if neg else '无'}。",
          f"- 冻结哈希 `{em['frozen_sha256'][:16]}`，名单哈希 `{lm['lists_sha256'][:16]}`，Select 复现最大差 {em['select_reproduction_max_diff']:.1e}。",
          "- 复现命令：", "", "```bash",
          f"{command_base} --through M6", f"{command_base} --resume --freeze", f"{command_base} --resume --evaluate",
          f"{command_base} --resume --through M7", f"{command_base} --check M7", "```"]
    out["report.md"] = ("\n".join(L) + "\n").encode()
    files = {n: sha256_bytes(b) for n, b in sorted(out.items())}
    wl = all(n.endswith(ALLOWED_EXT) for n in files) and not any("key" in n or "secret" in n for n in files)
    for n, b in out.items():
        if n.endswith(".csv") and "row_id" in b.split(b"\n", 1)[0].decode().split(","):
            wl = False
    out["manifest.json"] = json.dumps({"label": label, "files": files, "whitelist": list(ALLOWED_EXT), "whitelist_ok": wl,
                                       "excluded": "数据、ID、权重与密钥不进入交付"}, ensure_ascii=False, indent=2).encode() + b"\n"
    out["_first"] = json.dumps(first).encode()
    return out


def run_m7(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    ev = rd / EV
    if not (ev / "eval_manifest.json").exists():
        raise DependencyError("尚无评价结果：先运行 --resume --evaluate（--through M7 只从已有评价结果出报告）")
    checks, outputs = [], []
    em = load_json(ev / "eval_manifest.json")
    bad = [f for f, s in em["files"].items() if not (ev / f).is_file() or sha256_file(ev / f) != s]
    if bad:
        raise AcceptanceError(f"评价结果被改动：{bad}")
    checks.append(ctx.check("M7.eval_integrity", "评价结果与名单文件哈希等于评价清单", f"{len(em['files'])} 个文件", True))
    outputs += [ev / f for f in em["files"]] + [ev / "eval_manifest.json"]
    cred = verify_freeze(rd, cfg)
    checks.append(ctx.check("M7.freeze", "冻结签名重算一致；Hillstrom 真实 Test 回放须有 H3 签收",
                            {"frozen": cred.frozen_policy_sha256[:16], "signoff": cred.signoff}, cred.verified))
    base = f"python scripts/run_v3.py --dataset {cfg.dataset} --mode {ctx.mode} --run-id {ctx.run_id}"
    b1 = build_bundle(rd, cfg, ctx.identity, base)
    b2 = build_bundle(rd, cfg, ctx.identity, base)
    same = b1.keys() == b2.keys() and all(b1[n] == b2[n] for n in b1)
    checks.append(ctx.check("M7.rebuild", "两次只读重建全部交付文件逐字节一致", {"files": len(b1) - 1, "identical": same}, same))
    first = json.loads(b1.pop("_first"))
    ctx.report_dir.mkdir(parents=True, exist_ok=True)
    for n, b in b1.items():
        atomic_write_bytes(rd / "report" / n, b)
        atomic_write_bytes(ctx.report_dir / n, b)
        outputs.append(rd / "report" / n)
    man = json.loads(b1["manifest.json"])
    checks.append(ctx.check("M7.whitelist", "交付只含 md/png/csv/json/jsonl，CSV 无 row_id；数据、ID、权重与密钥排除",
                            sorted(man["files"]), man["whitelist_ok"], evidence=rd / "report" / "manifest.json"))
    pv = pd.read_csv(ev / "policy_value.csv")
    lm = load_json(ev / "lists_manifest.json")
    over = int(pv["overspend"].sum()) + int(lm["overspend_lists"])
    checks.append(ctx.check("M7.hard_cap", "所有 Test 名单硬上限零违规", {"lists": int(len(pv)), "overspend": over}, over == 0))
    sw = pd.read_csv(ev / "action_switch.csv")
    mech = pd.read_csv(ev / "mechanism.csv").set_index("unit")
    tot = mech.loc[lm["primary_unit"], "D1_minus_B4_per_1000"]
    ok = abs(sw["value_per_1000"].sum() - tot) < 1e-9 and (sw.loc[sw["from"] == sw["to"], "value_per_1000"] == 0).all()
    checks.append(ctx.check("M7.switch_table", "action_switch：对角线贡献 0，各格加总等于主单元 D1−B4",
                            {"sum": round(float(sw["value_per_1000"].sum()), 6), "D1-B4": round(float(tot), 6)}, ok))
    bs = load_json(ev / "bootstrap.json")
    if bs.get("applicable"):
        ok = bs["reps_done"] == bs["reps"] and not bs["failed_rounds"] and all("p_holm" in bs["contrasts"][c] for c in bs["secondary_family"])
        checks.append(ctx.check("M7.inference", "主单元四个预登记差的配对 Bootstrap 完成、无失败轮；次要三项 Holm 校正",
                                {c: [round(v["ci_low"], 2), round(v["ci_high"], 2)] for c, v in bs["contrasts"].items()}, ok))
    else:
        od = pd.read_csv(ev / "oracle.csv")
        ok = bool((od["regret_high_per_1000"] >= -1e-9).all() and (od["regret_low_per_1000"] <= od["regret_high_per_1000"] + 1e-12).all())
        checks.append(ctx.check("M7.oracle", "真值评分：U≥V、遗憾界有序；G0 真值差与遗憾为零（已在评价时强制）",
                                {"lists": int(len(od)), "max_regret_high": float(od["regret_high_per_1000"].max())}, ok))
    checks.append(ctx.check("M7.select_reproduction", "重载冻结模型在 Select 上复现 M6 结果（≤1e-9）",
                            em["select_reproduction_max_diff"], em["select_reproduction_max_diff"] <= 1e-9))
    acc = [json.loads(x) for x in b1["access_log.jsonl"].decode().splitlines()]
    tt = [r for r in acc if r["granted"] and (r["partition"] == "test" or r["kind"] == "truth")]
    la = load_json(ev / "label_access.json")
    ok = all(r["stage"] == "M7" for r in tt) and len(tt) > 0 and bool(la.get("first_access_utc"))
    checks.append(ctx.check("M7.access", "Test 标签与真值只在 M7 由独立进程接入；登记首次接入与恢复",
                            {"test_or_truth_reads": len(tt), "first_access": la.get("first_access_utc"),
                             "recoveries": len(la.get("recoveries", []))}, ok))
    text = b1["report.md"].decode()
    need = ["主比较", "机制差", "最佳单动作", "超支数", "δ"]
    checks.append(ctx.check("M7.report", "首屏含主差、区间或真值、机制差、最佳单动作对照、超支数与 δ 说明",
                            [n for n in need if n in text], all(n in text for n in need), evidence=rd / "report" / "report.md"))
    first_line = [x for x in text.splitlines() if x.startswith("- **主比较")]
    return StageResult(checks, outputs, research_status=first_line[0][2:] if first_line else None,
                       summary=f"报告写入 reports/v3/{cfg.dataset}/{ctx.mode}/{ctx.run_id}/")
