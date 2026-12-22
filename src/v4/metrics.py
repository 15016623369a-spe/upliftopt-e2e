"""V4 评价口径：差值列显式区分 *_dr 与 *_truth；付费臂使用按零个 / 一个 / 多个分开；触达分层（软期望 / 原生 argmax /
仅修复超支 / 最终名单）。

V3 勘误：mechanism.csv 的 `D1_minus_StopGrad_per_1000` 是 DR 口径却未标注，与真值口径混读会出符号错误
（G1、q=20% 下 DR −0.526、真值 +0.026/千人）；`single_paid_arm` 只认恰好一个付费臂，零投放未被标出。
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.v3 import allocation as AL
from src.v4 import fast_allocation as FA
from src.v3.errors import AcceptanceError

_AMBIG = re.compile(r"(minus|diff|_per_1000)", re.I)


def require_explicit_columns(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if _AMBIG.search(c) and not c.endswith(("_dr", "_truth", "_dr_per_1000", "_truth_per_1000"))
           and "_dr_" not in c and "_truth_" not in c]
    if bad:
        raise AcceptanceError(f"差值列必须显式标注口径（*_dr 或 *_truth），拒绝 {bad}")


def contrast_table(values: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """values: unit, method, value_dr[, value_truth]（每人平均）。输出每单元每对比较的 DR 差与真值差（每千人）。"""
    has_truth = "value_truth" in values.columns
    idx = values.set_index(["unit", "method"])
    rows = []
    for unit in sorted(values["unit"].unique()):
        for a, b in pairs:
            if (unit, a) not in idx.index or (unit, b) not in idx.index:
                continue
            d_dr = 1000 * (idx.loc[(unit, a), "value_dr"] - idx.loc[(unit, b), "value_dr"])
            d_tr = 1000 * (idx.loc[(unit, a), "value_truth"] - idx.loc[(unit, b), "value_truth"]) if has_truth else np.nan
            rows.append({"unit": unit, "contrast": f"{a} − {b}", "diff_dr_per_1000": float(d_dr),
                         "diff_truth_per_1000": float(d_tr),
                         "sign_conflict": bool(has_truth and np.sign(d_dr) * np.sign(d_tr) < 0)})
    out = pd.DataFrame(rows)
    require_explicit_columns(out)
    return out


def negative_results(table: pd.DataFrame) -> list[dict[str, Any]]:
    """没有 Bootstrap 也要列出的负结果：真值差 < 0（无真值时 DR 差 < 0），以及 DR 与真值符号冲突。"""
    out = []
    for _, r in table.iterrows():
        tr = r.get("diff_truth_per_1000")
        neg = (tr < 0) if tr == tr else (r["diff_dr_per_1000"] < 0)
        if neg or r.get("sign_conflict"):
            out.append({"unit": r["unit"], "contrast": r["contrast"], "diff_dr_per_1000": r["diff_dr_per_1000"],
                        "diff_truth_per_1000": tr, "why": "符号冲突" if r.get("sign_conflict") else "负差"})
    return out


def paid_arm_usage(actions: np.ndarray, k: int) -> dict[str, Any]:
    a = np.asarray(actions, dtype=np.int64)
    used = sorted(set(np.unique(a).tolist()) - {0})
    cat = "ZERO_PAID" if not used else ("SINGLE_PAID_ARM" if len(used) == 1 else "MULTI_PAID")
    return {"n_by_arm": np.bincount(a, minlength=k).tolist(), "paid_arms_used": used, "n_paid_arms_used": min(len(used), 2),
            "category": cat, "sends": int((a > 0).sum())}


def reach_layers(scores: np.ndarray, C: np.ndarray, mask: np.ndarray, *, B: int, row_id: np.ndarray, T: float) -> dict[str, Any]:
    """同一分数的四层触达：软期望（softmax(s/T)）、原生 argmax、只修复超支（只降档）、最终名单（M3 分配器）。"""
    s = np.asarray(scores, dtype=np.float64)
    rel = s - s[:, [0]]
    z = np.where(mask, rel / T, -np.inf)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    k = s.shape[1]
    rows = np.arange(s.shape[0])
    native = np.where(mask, rel, -np.inf).argmax(1)
    repair = AL.repair_overspend(rel, C, mask, B, row_id, native)
    final = FA.allocate(rel, C, mask, B, row_id).actions

    def layer(a: np.ndarray) -> dict[str, Any]:
        return paid_arm_usage(a, k) | {"spend": int(C[rows, a].sum())}

    paid = np.where(mask[:, 1:], rel[:, 1:], -np.inf)
    return {"soft_send_prob": float((1 - p[:, 0]).mean()), "soft_cost": float((p * C).sum()), "budget": int(B),
            "max_paid_relative_score": float(paid.max()), "native": layer(native), "repair_only": layer(repair),
            "final": layer(final)}
