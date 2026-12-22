"""配对 Bootstrap（Hillstrom 主场景主种子的四个预登记差）。

- 每轮按行有放回重抽样，所有策略共享同一组抽到的行；副本序号区分重复项（并列键唯一且稳定）；
- 保留冻结成本，每轮重算该轮 Bmax、B 与各策略硬名单（不能只重抽已选中的人）；
- 区间条件于已训练模型、情景成本与抽样假设，报告 2.5% 与 97.5% 分位；种子不能当独立用户；
- 近似双侧 p = (1 + #{|d* − d| ≥ |d|}) / (R + 1)；次要三项做 Holm 校正；
- 失败轮直接报错（先修复再同种子续算，禁止删轮）；记录并列比例与切点（λ*）不稳；不稳时补做 m-out-of-n 子抽样并降级解释。
"""
from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np

from src.v3 import allocation as AL
from src.v3 import costs as K
from src.v3.errors import AcceptanceError

TIE_LIMIT, LAMBDA_CV_LIMIT = 0.01, 0.5


def copy_keys(ids: np.ndarray, idx: np.ndarray) -> np.ndarray:
    order = np.argsort(idx, kind="stable")
    srt = idx[order]
    first = np.r_[0, np.flatnonzero(np.diff(srt)) + 1]
    rank = np.arange(srt.size) - np.repeat(first, np.diff(np.r_[first, srt.size]))
    copy = np.empty_like(rank)
    copy[order] = rank
    return ids[idx] * 4096 + copy


def p_value(d: float, draws: np.ndarray) -> float:
    draws = np.asarray(draws, dtype=np.float64)
    return float((1 + np.sum(np.abs(draws - d) >= abs(d))) / (draws.size + 1))


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def _solve(name: str, s: np.ndarray, C: np.ndarray, M: np.ndarray, B: int, keys: np.ndarray, rnd: int) -> AL.AllocResult:
    r = AL.allocate(s, C, M, B, keys)
    if r.status != "FEASIBLE":
        raise AcceptanceError(f"Bootstrap 第 {rnd} 轮（-1 为原样本）{name} 分配失败：{r.notes}；先修复再同种子续算，禁止删轮")
    return r


def tie_share(s: np.ndarray, C: np.ndarray, M: np.ndarray, actions: np.ndarray, lam: float) -> float:
    """原样本临界价格下，所选动作与另一合法动作调整分恰好并列的行比例。"""
    v = np.where(M, s - lam * C, -np.inf)
    rows = np.arange(actions.size)
    chosen = v[rows, actions]
    other = v.copy()
    other[rows, actions] = -np.inf
    return float(np.mean(np.isclose(other.max(1), chosen, rtol=0, atol=1e-12)))


def paired_bootstrap(G: np.ndarray, scores: dict[str, np.ndarray], C: np.ndarray, M: np.ndarray, ids: np.ndarray, *,
                     q: int, contrasts: list[tuple[str, str]], reps: int, seed: int,
                     subsample_reps: int = 200) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = ids.size
    rows = np.arange(n)
    names = sorted({x for c in contrasts for x in c})
    B = K.budget_points(K.bmax(C, M), q)
    orig = {m: _solve(m, scores[m], C, M, B, ids, -1) for m in names}
    val = {m: float(G[rows, orig[m].actions].mean()) for m in names}
    point = {f"{a}-{b}": 1000 * (val[a] - val[b]) for a, b in contrasts}
    rng = np.random.default_rng(np.random.SeedSequence((int(seed), 7001)))
    draws = np.zeros((reps, len(contrasts)))
    lams = {m: [] for m in names}
    for r in range(reps):
        idx = rng.integers(0, n, n)
        keys = copy_keys(ids, idx)
        Cb, Mb, Gb = C[idx], M[idx], G[idx]
        Bb = K.budget_points(K.bmax(Cb, Mb), q)
        vb = {}
        for m in names:
            res = _solve(m, scores[m][idx], Cb, Mb, Bb, keys, r)
            vb[m] = Gb[rows, res.actions].mean()
            lams[m].append(res.lambda_star or 0.0)
        draws[r] = [1000 * (vb[a] - vb[b]) for a, b in contrasts]
    ties = {m: tie_share(scores[m], C, M, orig[m].actions, orig[m].lambda_star or 0.0) for m in names}
    lam_cv = {m: (float(np.std(v) / np.mean(v)) if np.mean(v) > 0 else 0.0) for m, v in lams.items()}
    unstable = any(t > TIE_LIMIT for t in ties.values()) or any(c > LAMBDA_CV_LIMIT for c in lam_cv.values())
    out: dict[str, Any] = {
        "reps": reps, "reps_done": reps, "failed_rounds": [], "seed": seed, "n": int(n), "budget": B,
        "budget_rule": "每轮重算该轮 Bmax、B 并重解各策略硬名单；保留冻结成本",
        "resampling": "按行有放回、配对共享抽样行、副本序号区分重复",
        "conditional_on": "已训练模型、情景成本与抽样假设；种子不能当独立用户",
        "tie_share": ties, "lambda_cv": lam_cv, "unstable": unstable, "contrasts": {}, "seconds": None}
    for j, (a, b) in enumerate(contrasts):
        d, dj = point[f"{a}-{b}"], draws[:, j]
        lo, hi = np.quantile(dj, [0.025, 0.975])
        out["contrasts"][f"{a}-{b}"] = {"point": d, "ci_low": float(lo), "ci_high": float(hi), "se": float(dj.std(ddof=1)),
                                        "p_value": p_value(d, dj),
                                        "draws_sha256": hashlib.sha256(np.ascontiguousarray(dj).tobytes()).hexdigest()}
    if unstable:
        m_sub = n // 2
        rng2 = np.random.default_rng(np.random.SeedSequence((int(seed), 7002)))
        sub = np.zeros((subsample_reps, len(contrasts)))
        for r in range(subsample_reps):
            idx = np.sort(rng2.choice(n, m_sub, replace=False))
            Cb, Mb, Gb = C[idx], M[idx], G[idx]
            Bb = K.budget_points(K.bmax(Cb, Mb), q)
            vb = {m: Gb[np.arange(m_sub), _solve(m, scores[m][idx], Cb, Mb, Bb, ids[idx], r).actions].mean() for m in names}
            sub[r] = [1000 * (vb[a] - vb[b]) for a, b in contrasts]
        f = np.sqrt(m_sub / n)
        for j, (a, b) in enumerate(contrasts):
            d = point[f"{a}-{b}"]
            t = sub[:, j] - d
            out["contrasts"][f"{a}-{b}"]["subsampling_ci"] = [float(d - f * np.quantile(t, 0.975)),
                                                             float(d - f * np.quantile(t, 0.025))]
        out["subsampling"] = {"m": m_sub, "reps": subsample_reps, "note": "切点不稳或并列过多：补做子抽样，解释降级"}
    out["seconds"] = round(time.perf_counter() - t0, 2)
    out["_draws"] = draws
    return out
