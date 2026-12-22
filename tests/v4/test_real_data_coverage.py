"""触达比例对应的增量占比：与直接计算一致（含同分分摊）、全员触达为 100%、已知效应可还原、结果与行序无关。"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.real_data_coverage import Ranked, coverage


def _data(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.random(n)
    e = np.full(n, 0.85)
    t = (rng.random(n) < e).astype(float)
    p = 0.05 + t * np.where(z > 0.7, 0.20, 0.0)                          # 只有前 30% 的人有增量
    return z, (rng.random(n) < p).astype(float), t, e


def _direct(sel, y, t, e):
    w1, w0 = sel * t / e, sel * (1 - t) / (1 - e)
    return sel.sum() * ((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())


def test_matches_direct_formula_and_splits_ties():
    z, y, t, e = _data()
    g = Ranked(z, y, t, e).gains()
    k = np.argsort(-z)[:12_000]
    sel = np.zeros(len(z))
    sel[k] = 1
    assert g[0.3] == pytest.approx(_direct(sel, y, t, e)) and g[1.0] == pytest.approx(_direct(np.ones(len(z)), y, t, e))
    flat = Ranked(np.zeros(len(z)), y, t, e).gains()                       # 全部同分：等于按比例随机触达
    assert flat[0.3] == pytest.approx(0.3 * g[1.0])
    p = np.random.default_rng(1).permutation(len(z))
    assert Ranked(z[p], y[p], t[p], e[p]).gains()[0.1] == pytest.approx(g[0.1])


def test_weights_equal_repeated_rows():
    z, y, t, e = _data(3000)
    w = np.random.default_rng(2).poisson(1.0, 3000)
    i = np.repeat(np.arange(3000), w)
    a = Ranked(np.round(z, 2), y, t, e).gains(w.astype(float))
    b = Ranked(np.round(z, 2)[i], y[i], t[i], e[i]).gains()
    assert a[0.2] / a[1.0] == pytest.approx(b[0.2] / b[1.0])


def test_interval_covers_the_truth():
    """真实占比已知（前 30% 的人贡献全部增量 → 10 / 20 / 30% 档为 1/3、2/3、1）：多次重复，95% 区间应多数盖住真值。"""
    hits = {0.1: 0, 0.2: 0, 0.3: 0}
    for i in range(24):
        z, y, t, e = _data(6000, 100 + i)
        rnd = np.random.default_rng(i).random(len(z))
        d = coverage(y, t, e, {"x_learner": z, "response": rnd}, 100, i).set_index(["quantity", "policy", "frac"])
        for f in hits:
            r = d.loc[("占全量投放增量的比例", "x_learner", f)]
            hits[f] += r.ci_lo <= f / 0.3 <= r.ci_hi
    assert min(hits.values()) >= 20, hits
    assert d.loc[("两者比例之差", "x_learner − response", 0.3)].ci_lo > 0.3   # 能分辨有用的排序与随机排序
