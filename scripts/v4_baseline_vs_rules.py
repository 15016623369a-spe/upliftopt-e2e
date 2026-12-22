#!/usr/bin/env python
"""推荐方案（B4-Neural + 求解器）对规则投放：只读 v4f01 已解封的汇总表，不重新解封。

python scripts/v4_baseline_vs_rules.py      # 写 reports/v4/full/v4f01-supplement/baseline_vs_rules.csv

这些比较没有预先登记，属于解封后的补充分析。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v4.formal_eval import paired  # noqa: E402


def compare(pv: pd.DataFrame, qs: tuple[int, ...] = (8, 22, 40)) -> pd.DataFrame:
    """每个重复先对三档等权平均，再跨重复配对；gain 为相对不发的增量。"""
    m = pv[(pv.layer == "main") & pv.q.isin(qs)].pivot_table(index="block", columns="method", values="v_truth_minus_a0")
    rows = []
    for rule in ("segment", "uniform"):
        d = m["B4-Neural"] - m[rule]
        r = paired(d.to_numpy())
        rows.append({"rule": rule, "R": r["R"], "b4_gain_per_1000": m["B4-Neural"].mean(), "rule_gain_per_1000": m[rule].mean(),
                     "diff_per_1000": r["mean"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "positive_repeats": int((d > 0).sum()),
                     "relative": r["mean"] / m[rule].mean(), "status": "解封后补充分析，未预先登记"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = ROOT / "reports" / "v4" / "full" / "v4f01-supplement"
    out.mkdir(parents=True, exist_ok=True)
    t = compare(pd.read_csv(ROOT / "artifacts" / "v4" / "full" / "v4f01" / "policy_value.csv"))
    t.to_csv(out / "baseline_vs_rules.csv", index=False, float_format="%.6g")
    print(t.to_string(index=False))
