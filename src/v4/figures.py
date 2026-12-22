"""V4 报告图（静态 PNG）。标签用英文，避免无中文字体的环境缺字；同一环境下重建逐字节一致。"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

INK, MUTED, GRID, BG = "#191919", "#666666", "#e3e3e3", "#ffffff"
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")        # dataviz 参考色板前五位（浅色，已验证）


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                         "axes.facecolor": BG, "font.family": "DejaVu Sans"})
    return plt


def _save(plt, fig, path: Path) -> Path:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    path.write_bytes(buf.getvalue())
    return path


def budget_value(bv: pd.DataFrame, path: Path) -> Path:
    """横轴预算档，纵轴相对 A0 的每千人增量真值。神经方法彼此相差不到线宽，只画 B4-Neural。"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    p = bv.pivot(index="q", columns="method", values="gain_per_1000")
    o = bv.drop_duplicates("q").set_index("q")["oracle_gain_per_1000"].sort_index()
    ax.plot(o.index, o.values, color=MUTED, lw=1.5, ls=(0, (6, 4)), label="True-value optimum", zorder=2)
    names = [("B4-Neural", "B4-Neural (MB, MB-Gap, D1-30 overlap)"), ("segment", "Segment rule"), ("P1-30", "P1-30"),
             ("MB-Gap-single", "MB-Gap, one paid arm"), ("uniform", "Uniform")]
    for (m, lab), c in zip(names, SLOTS):
        if m in p:
            ax.plot(p.index, p[m], color=c, lw=2, marker="o", ms=6.5, mec=BG, mew=1.5, label=lab, zorder=3, solid_capstyle="round")
            ax.annotate(f"{p[m].iloc[-1]:.1f}", (p.index[-1], p[m].iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
    ax.set_xticks(list(p.index), [f"{int(q)}%" for q in p.index])
    ax.set_xlabel("Budget tier (share of the most expensive list; 65% is extrapolation)")
    ax.set_ylabel("Incremental events per 1,000 vs no contact")
    ax.set_ylim(bottom=0)
    ax.margins(x=0.08)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    return _save(plt, fig, path)


def diff_vs_b4(d: pd.DataFrame, path: Path) -> Path:
    """各档相对 B4-Neural 的配对真值差与 95% 配对 t 区间。"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ms = [m for m in ("MB-Gap", "MB", "D1-30") if m in set(d.method)]
    qs = sorted(d.q.unique())
    ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    for i, (m, c) in enumerate(zip(ms, SLOTS)):
        s = d[d.method == m].set_index("q").loc[qs]
        x = [j + (i - (len(ms) - 1) / 2) * 0.2 for j in range(len(qs))]
        ax.errorbar(x, s["mean"], yerr=[s["mean"] - s["ci_lo"], s["ci_hi"] - s["mean"]], fmt="o", color=c, ms=7, mec=BG, mew=1.5,
                    lw=2, capsize=0, label=f"{m} − B4-Neural", zorder=3)
    ax.set_xticks(range(len(qs)), [f"{int(q)}%" for q in qs])
    ax.set_xlabel("Budget tier (65% is extrapolation)")
    ax.set_ylabel("Difference per 1,000 (95% paired t)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    return _save(plt, fig, path)
