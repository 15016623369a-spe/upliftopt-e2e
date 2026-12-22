#!/usr/bin/env python
"""真实数据（Criteo 随机实验，Test）：只触达一部分人，能拿到全量投放多少增量，以及配对区间。

python scripts/real_data_coverage.py --data <含 processed/ 的数据目录>      # 写 reports/v4/real_data/coverage.csv

口径与主报告 5.1 节相同：触达人群内 e(X) 加权、各臂自归一化的组间差 × 触达人数，并列得分按比例分摊。
比例的区间用 Poisson 重抽样：每次重算触达切点，分子、分母与两种策略用同一组权重。
30% 是在验证集上冻结的预算；10% 与 20% 是探索性的。这份 Test 在 V1 / V2 中已经看过，本表是补充分析。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FRACS = (0.1, 0.2, 0.3)


class Ranked:
    """按得分降序排好的一份数据；同分的人作为一组，切点落在组内时按比例分摊。"""

    def __init__(self, score: np.ndarray, y: np.ndarray, t: np.ndarray, e: np.ndarray):
        self.o = np.argsort(-score, kind="stable")
        s = score[self.o]
        self.last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])          # 每个同分组的末位
        y, t, e = y[self.o], t[self.o], e[self.o]
        w1, w0 = t / e, (1 - t) / (1 - e)
        self.cols = (np.ones(len(y)), w1, w1 * y, w0, w0 * y)

    def cum(self, w: np.ndarray | None) -> list[np.ndarray]:
        w = None if w is None else w[self.o]
        return [np.r_[0.0, np.cumsum(c if w is None else c * w)[self.last]] for c in self.cols]

    def gains(self, w: np.ndarray | None = None) -> dict[float, float]:
        """各触达比例的增量（折算到原样本量 N）。1.0 为全员触达。"""
        c = self.cum(w)
        N, n = c[0][-1], len(self.o)
        out = {}
        for f in (*FRACS, 1.0):
            v = [np.interp(f * N, c[0], x) for x in c]
            out[f] = f * n * (v[2] / v[1] - v[4] / v[3])
        return out


def coverage(y: np.ndarray, t: np.ndarray, e: np.ndarray, scores: dict[str, np.ndarray], reps: int, seed: int) -> pd.DataFrame:
    R = {k: Ranked(s, y, t, e) for k, s in scores.items()}
    pt = {k: r.gains() for k, r in R.items()}
    rng = np.random.default_rng(seed)
    bs: dict[str, list[dict[float, float]]] = {k: [] for k in R}
    for _ in range(reps):
        w = rng.poisson(1.0, len(y)).astype(float)
        for k, r in R.items():
            bs[k].append(r.gains(w))
    ci = lambda v: np.percentile(v, [2.5, 97.5])                          # noqa: E731
    rows: list[dict[str, Any]] = []
    share = {k: {f: np.array([b[f] / b[1.0] for b in bs[k]]) for f in FRACS} for k in R}
    for f in FRACS:
        for k in R:
            lo, hi = ci(share[k][f])
            rows.append({"quantity": "占全量投放增量的比例", "policy": k, "frac": f, "incremental": pt[k][f], "all_incremental": pt[k][1.0],
                         "value": pt[k][f] / pt[k][1.0], "ci_lo": lo, "ci_hi": hi})
        a, b = "x_learner", "response"
        lo, hi = ci(share[a][f] - share[b][f])
        rows.append({"quantity": "两者比例之差", "policy": f"{a} − {b}", "frac": f, "value": pt[a][f] / pt[a][1.0] - pt[b][f] / pt[b][1.0],
                     "ci_lo": lo, "ci_hi": hi})
        lo, hi = ci(share[a][f] / f)
        rows.append({"quantity": "相当于随机触达的倍数", "policy": a, "frac": f, "value": pt[a][f] / pt[a][1.0] / f, "ci_lo": lo, "ci_hi": hi})
    d = pd.DataFrame(rows)
    d["status"] = np.where(d.frac == 0.3, "冻结预算", "探索性")
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ns = ap.parse_args()
    p = Path(ns.data) / "processed"
    pr = pd.read_parquet(p / "preds_visit_test.parquet")
    lab = pd.read_parquet(p / "criteo_test.parquet", columns=["row_id", "treatment", "visit"])
    d = pr.merge(lab, on="row_id", how="inner", validate="one_to_one", suffixes=("", "_lab"))
    if len(d) != len(pr) or len(pr) != len(lab):
        raise SystemExit("预测与标签不是一一对应")
    e = d["e"] if "e" in d else d["e_hat"]
    out = coverage(d["visit"].to_numpy(float), d["treatment"].to_numpy(float), e.to_numpy(float),
                   {k: d[k].to_numpy(float) for k in ("x_learner", "response")}, ns.reps, 42)
    ref = pd.read_csv(ROOT / "artifacts" / "budget_frontier_criteo.csv").set_index(["policy", "budget_frac"]).incremental
    for r in out.dropna(subset=["incremental"]).itertuples():
        if abs(r.incremental - ref[(r.policy, r.frac)]) > 0.5:
            raise SystemExit(f"与主报告不一致：{r.policy} {r.frac} {r.incremental} {ref[(r.policy, r.frac)]}")
    t = ROOT / "reports" / "v4" / "real_data"
    t.mkdir(parents=True, exist_ok=True)
    out.assign(n=len(d), reps=ns.reps).to_csv(t / "coverage.csv", index=False, float_format="%.6g")
    print(out.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
