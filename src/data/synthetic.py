"""带明确标注的合成 RCT 夹具：仅用于单元测试与无真实数据时的 --smoke 接口烟测，严禁用于正式报告。

合成 Criteo：处理组 85%，处理效应只通过曝光（exposure，仅 T=1 时可能为 1）起作用，
因此 ITT = 依从率 × LATE；真实 CATE 含一个负效应区域（Sleeping Dogs），便于检验排序与尾部分位。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [f"f{i}" for i in range(12)]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def true_logit_effect(x: np.ndarray) -> np.ndarray:
    """曝光对访问 logit 的异质效应：x3 越大效应越强；x4 > 1 的人群为负效应。"""
    return 1.0 + 0.8 * x[:, 3] - 2.2 * (x[:, 4] > 1.0)


def make_synthetic_criteo(n: int, seed: int = 42, p_treat: float = 0.85) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12)).astype(np.float32)
    t = (rng.random(n) < p_treat).astype(np.int8)
    p_exp = _sigmoid(-0.9 + 0.6 * x[:, 5])                       # 约 30% 的处理组用户实际曝光
    exposure = ((rng.random(n) < p_exp) & (t == 1)).astype(np.int8)
    base = -2.9 + 0.7 * x[:, 0] + 0.5 * x[:, 1] - 0.4 * x[:, 2]
    p0 = _sigmoid(base)
    p1 = _sigmoid(base + true_logit_effect(x))
    visit = (rng.random(n) < np.where(exposure == 1, p1, p0)).astype(np.int8)
    p_conv = _sigmoid(-2.3 + 0.5 * x[:, 0] + 0.4 * exposure)
    conversion = ((rng.random(n) < p_conv) & (visit == 1)).astype(np.int8)
    df = pd.DataFrame(x, columns=FEATURES)
    df["treatment"], df["exposure"], df["visit"], df["conversion"] = t, exposure, visit, conversion
    # 真实个体效应（ITT 口径：p_exp × (p1 - p0)），只供测试使用，不会进入任何模型
    df.attrs["true_ite_visit"] = (p_exp * (p1 - p0)).astype(np.float64)
    return df


def make_synthetic_hillstrom(n: int = 64000, seed: int = 42) -> pd.DataFrame:
    """与 Hillstrom 原始列名一致的三臂合成数据。"""
    rng = np.random.default_rng(seed)
    seg_labels = np.array(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
    arm = rng.integers(0, 3, n)
    history = np.round(rng.gamma(1.6, 150, n) + 29.99, 2)
    mens, womens = rng.integers(0, 2, n), rng.integers(0, 2, n)
    womens[(mens == 0) & (womens == 0)] = 1
    recency = rng.integers(1, 13, n)
    newbie = rng.integers(0, 2, n)
    zip_code = rng.choice(["Urban", "Surburban", "Rural"], n, p=[0.4, 0.45, 0.15])
    channel = rng.choice(["Phone", "Web", "Multichannel"], n, p=[0.44, 0.44, 0.12])
    cuts = [0, 100, 200, 350, 500, 750, 1000, np.inf]
    names = ["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500",
             "5) $500 - $750", "6) $750 - $1,000", "7) $1,000 +"]
    hseg = np.array(names)[np.searchsorted(cuts, history, side="right") - 1]
    base = -2.2 - 0.08 * recency + 0.3 * (channel == "Web")
    eff = np.where(arm == 1, 0.25 + 0.5 * mens, np.where(arm == 2, 0.15 + 0.5 * womens - 0.3 * newbie, 0.0))
    visit = (rng.random(n) < _sigmoid(base + eff)).astype(int)
    conversion = ((rng.random(n) < 0.08 + 0.04 * (arm > 0)) & (visit == 1)).astype(int)
    spend = np.where(conversion == 1, np.round(rng.gamma(2.0, 60, n), 2), 0.0)
    return pd.DataFrame({"recency": recency, "history_segment": hseg, "history": history, "mens": mens,
                         "womens": womens, "zip_code": zip_code, "newbie": newbie, "channel": channel,
                         "segment": seg_labels[arm], "visit": visit, "conversion": conversion, "spend": spend})
