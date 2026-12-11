"""统一图表风格：英文标注（避免中文字体缺失乱码）、160 DPI、固定的“模型 → 颜色”映射（颜色跟随实体，不随排名变化）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
RANDOM_GRAY = "#9c9c9c"
# 参考调色板的分类色（固定顺序）；每个模型永久绑定一个色位
MODEL_COLORS = {
    "s_learner": "#257de0",      # blue
    "t_learner": "#f47230",      # orange
    "x_learner": "#00b894",      # aqua
    "dr_learner": "#f2a600",     # yellow
    "ipw_to": "#ee7fac",         # magenta
    "causal_forest": "#008a17",  # green
    "response": "#6a4ce2",       # violet（错误业务基线）
    "dragonnet": "#ec4647",      # red（深度因果网络）
    "random": RANDOM_GRAY,
}
MODEL_LABELS = {"response": "Response model", "s_learner": "S-Learner", "t_learner": "T-Learner",
                "x_learner": "X-Learner", "dr_learner": "DR-Learner", "ipw_to": "IPW-TO",
                "causal_forest": "Causal Forest", "dragonnet": "DragonNet", "random": "Random"}
ARM_COLORS = {"Mens E-Mail": "#257de0", "Womens E-Mail": "#f47230"}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(   # 负 = 红，0 = 灰，正 = 蓝
    "div_red_blue", ["#c42f30", "#f49a9a", "#efefef", "#84b9f3", "#1757ac"])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "lines.linewidth": 2, "axes.titlesize": 11,
                     "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def color(name: str) -> str:
    return MODEL_COLORS.get(name, INK)


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def save(fig: plt.Figure, path: Path, dpi: int = 160) -> None:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
