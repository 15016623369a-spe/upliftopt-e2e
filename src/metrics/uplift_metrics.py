"""纯 NumPy / Pandas 手写的 Uplift 评估指标（支持非平衡处理组，如 Criteo 的 85/15）。

记号（按预测增益分降序排列，取前 k 个样本）
    N_T(k), N_C(k)   前 k 个样本中处理组 / 对照组人数
    Y_T(k), Y_C(k)   前 k 个样本中处理组 / 对照组的结果之和
    n(k) = N_T(k) + N_C(k),  N = n(全体),  φ = n(k) / N（触达比例，曲线横轴）

口径约定（全文唯一）
1. Qini 曲线（比例缩放，不平衡 T/C 必须如此）：
       G(k) = Y_T(k) - Y_C(k) · N_T(k) / N_C(k)            N_C(k)=0 时比例项记 0
   含义：在前 k 人里的处理组用户上，相比“假如他们未被处理”多出的结果数。
   绝不能用未缩放的 Y_T(k) - Y_C(k)：85/15 时零效应下它也约等于 0.7·k·p，严重虚高。
2. Qini 系数（归一化）：
       Q = ∫(G - G_rand) dφ / ∫(G* - G_rand) dφ ，G_rand(φ) = φ · G(N)
   G* 为完美排序（处理组响应者最前、对照组响应者最后，得分 y·t - y·(1-t)）。Q=1 为理论上界，随机≈0。
   normalize=False 时返回 ∫(G - G_rand)/N dφ（人均口径，单位：人均增量结果）。
3. Uplift 曲线 / AUUC（与 Qini 的区别）：
       U(k) = [Y_T(k)/N_T(k) - Y_C(k)/N_C(k)] · n(k)         任一组人数为 0 时记 0
   含义：前 k 人的平均处理效应 × 前 k 的全部人数，即“若前 k 人全部处理将获得的增量”。
   AUUC = ∫ U/N dφ（人均口径，随机基线为 ATE/2）。Qini 只按处理组人数计增量、对照组结果做比例缩放；
   AUUC 用组间转化率差乘以全部人数。85/15 下 G ≈ 0.85·U，且两者在小 k 处对对照组波动的敏感度不同。
4. 并列得分：曲线只在每个并列得分组的末尾取点并做梯形积分，相当于组内随机打散的期望，
   因此常数得分的 Qini 恰为 0，不受数据原始顺序影响。
5. 所有函数均接受可选 weights（自助法重抽样次数），用于在预排序上 O(n) 完成 Bootstrap，
   与按下标重抽样的结果在得分无并列时完全一致（见 tests/test_uplift_metrics.py）。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

Array = np.ndarray


# ---------------------------------------------------------------- 基础工具
def _check(y: Any, t: Any, score: Any, weights: Any = None) -> tuple[Array, Array, Array, Array]:
    y = np.asarray(y, dtype=np.float64).ravel()
    t_raw = np.asarray(t).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    if not (len(y) == len(t_raw) == len(s)):
        raise ValueError("y / t / score 长度不一致")
    if len(y) == 0:
        raise ValueError("空样本")
    if not np.isin(t_raw, (0, 1)).all():
        raise ValueError("treatment 必须为 0/1")
    if np.isnan(s).any() or np.isnan(y).any():
        raise ValueError("y / score 含 NaN")
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if len(w) != len(y) or (w < 0).any():
        raise ValueError("weights 长度不一致或含负数")
    return y, t_raw.astype(np.float64), s, w


def _safe_div(a: Array, b: Array) -> Array:
    out = np.zeros_like(a, dtype=np.float64)
    np.divide(a, b, out=out, where=b != 0)
    return out


def _trapz(x: Array, y: Array) -> float:
    """梯形积分 ∫ y dx。"""
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5))


def perfect_score(y: Any, t: Any) -> Array:
    """完美排序得分 y·t - y·(1-t)：处理组响应者最前、对照组响应者最后。"""
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return y * t - y * (1.0 - t)


@dataclass(frozen=True)
class Ranked:
    """按得分降序（稳定排序）后的 y、t，以及每个并列得分组末位的下标。"""
    order: Array
    y: Array
    t: Array
    group_end: Array


def rank_by_score(y: Array, t: Array, score: Array) -> Ranked:
    order = np.argsort(-score, kind="stable")
    s = score[order]
    group_end = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    return Ranked(order, y[order], t[order], group_end)


def _cum_at_groups(r: Ranked, w_sorted: Array) -> tuple[Array, Array, Array, Array]:
    """各并列组末尾处的累计 N_T, N_C, Y_T, Y_C（首位补 0 作为原点）。"""
    wt = w_sorted * r.t
    wc = w_sorted - wt
    ge = r.group_end
    z = np.zeros(1)
    n_t = np.r_[z, np.cumsum(wt)[ge]]
    n_c = np.r_[z, np.cumsum(wc)[ge]]
    y_t = np.r_[z, np.cumsum(wt * r.y)[ge]]
    y_c = np.r_[z, np.cumsum(wc * r.y)[ge]]
    return n_t, n_c, y_t, y_c


def _qini_values(n_t: Array, n_c: Array, y_t: Array, y_c: Array) -> Array:
    """G(k) = Y_T(k) - Y_C(k) · N_T(k)/N_C(k)。"""
    return y_t - y_c * _safe_div(n_t, n_c)


def _uplift_values(n_t: Array, n_c: Array, y_t: Array, y_c: Array) -> Array:
    """U(k) = [Y_T/N_T - Y_C/N_C] · (N_T + N_C)；任一组为 0 时记 0。"""
    diff = _safe_div(y_t, n_t) - _safe_div(y_c, n_c)
    diff[(n_t == 0) | (n_c == 0)] = 0.0
    return diff * (n_t + n_c)


def _qini_area(r: Ranked, w_sorted: Array) -> float:
    """∫ (G - G_rand)/N dφ（人均口径）。"""
    n_t, n_c, y_t, y_c = _cum_at_groups(r, w_sorted)
    n = n_t + n_c
    total = n[-1]
    x = n / total
    g = _qini_values(n_t, n_c, y_t, y_c)
    return _trapz(x, (g - x * g[-1]) / total)


def _auuc_area(r: Ranked, w_sorted: Array) -> tuple[float, float]:
    """返回 (∫ U/N dφ, U(N)/N = ATE)。"""
    n_t, n_c, y_t, y_c = _cum_at_groups(r, w_sorted)
    n = n_t + n_c
    total = n[-1]
    u = _uplift_values(n_t, n_c, y_t, y_c) / total
    return _trapz(n / total, u), float(u[-1])


# ---------------------------------------------------------------- 公开指标
def compute_qini_curve(y: Any, t: Any, score: Any, weights: Any = None) -> pd.DataFrame:
    """Qini 曲线（含随机策略连线）。

    返回列：n, frac(φ), n_t, n_c, y_t, y_c,
            qini = Y_T - Y_C·N_T/N_C（比例缩放增量），random = φ·G(N)（随机策略直线），
            uplift_curve = (Y_T/N_T - Y_C/N_C)·n（供 AUUC 使用）。
    首行为原点 (0, 0)；其余各行对应一个并列得分组的末尾。
    """
    y, t, s, w = _check(y, t, score, weights)
    r = rank_by_score(y, t, s)
    n_t, n_c, y_t, y_c = _cum_at_groups(r, w[r.order])
    n = n_t + n_c
    frac = n / n[-1]
    g = _qini_values(n_t, n_c, y_t, y_c)
    return pd.DataFrame({"n": n, "frac": frac, "n_t": n_t, "n_c": n_c, "y_t": y_t, "y_c": y_c,
                         "qini": g, "random": frac * g[-1], "uplift_curve": _uplift_values(n_t, n_c, y_t, y_c)})


def compute_qini_coefficient(y: Any, t: Any, score: Any, normalize: bool = True, weights: Any = None) -> float:
    """Qini 系数。normalize=True（全文主口径）：(模型 - 随机)/(完美 - 随机) 面积比，完美=1、随机≈0；
    normalize=False：∫(G - G_rand)/N dφ，人均增量结果口径。"""
    y, t, s, w = _check(y, t, score, weights)
    r = rank_by_score(y, t, s)
    area = _qini_area(r, w[r.order])
    if not normalize:
        return area
    rp = rank_by_score(y, t, perfect_score(y, t))
    best = _qini_area(rp, w[rp.order])
    return area / best if best > 0 else float("nan")


def compute_auuc(y: Any, t: Any, score: Any, normalize: bool = False, weights: Any = None) -> float:
    """AUUC：Uplift 曲线 U(k) = [Ȳ_T(k) - Ȳ_C(k)]·n(k) 的人均面积 ∫ U/N dφ。

    与 Qini 的区别：Qini 只在处理组人数上计增量，并把对照组结果按 N_T/N_C 缩放；
    AUUC 用前 k 人的组间平均效应乘以前 k 的全部人数（“若全部处理”的增量），随机基线面积 = ATE/2。
    normalize=True 时返回 (AUUC - ATE/2)/(AUUC* - ATE/2)，AUUC* 为完美排序。
    """
    y, t, s, w = _check(y, t, score, weights)
    r = rank_by_score(y, t, s)
    area, ate = _auuc_area(r, w[r.order])
    if not normalize:
        return area
    rp = rank_by_score(y, t, perfect_score(y, t))
    best, _ = _auuc_area(rp, w[rp.order])
    denom = best - ate / 2
    return (area - ate / 2) / denom if denom > 0 else float("nan")


def ipw_factor(t: Any, e: Any) -> Array:
    """逆概率因子 g_i = T_i/e_i + (1-T_i)/(1-e_i)：处理组按 1/e、对照组按 1/(1-e) 加权。"""
    t = np.asarray(t, dtype=np.float64).ravel()
    e = np.asarray(e, dtype=np.float64).ravel()
    if len(e) != len(t) or not np.all((e > 0) & (e < 1)):
        raise ValueError("e 必须与 t 等长且严格位于 (0, 1)")
    return t / e + (1.0 - t) / (1.0 - e)


def _group_cumsums(r: Ranked, w_sorted: Array, s_sorted: Array | None = None,
                   g_sorted: Array | None = None) -> dict[str, Array]:
    """各并列组末尾处的累计量（首位补 0），供按“人数位置”线性插值。

    切点始终按人数（n = Σw）定位；g_sorted（逆概率因子）给定时，组均值改用 e(X) 加权的自归一化（Hájek）形式，
    并额外累计 Σw·g²·(1, y, y²) 用于线性化标准误。w 为重抽样计数（Bootstrap）或全 1。
    """
    wt = w_sorted * r.t
    wc = w_sorted - wt
    cols = {"n": w_sorted, "n_t": wt, "n_c": wc}
    if g_sorted is None:
        cols |= {"y_t": wt * r.y, "y_c": wc * r.y, "yy_t": wt * r.y * r.y, "yy_c": wc * r.y * r.y}
    else:
        for g_name, base in (("t", wt), ("c", wc)):
            a = base * g_sorted
            q = a * g_sorted
            cols |= {f"W_{g_name}": a, f"y_{g_name}": a * r.y, f"q_{g_name}": q,
                     f"qy_{g_name}": q * r.y, f"qyy_{g_name}": q * r.y * r.y}
    if s_sorted is not None:
        cols["s"] = w_sorted * s_sorted
    return {k: np.r_[0.0, np.cumsum(v)[r.group_end]] for k, v in cols.items()}


def _interp_sums(cum: Mapping[str, Array], pos: Any) -> dict[str, Any]:
    """在累计人数 pos 处线性插值各累计量。

    并列组内部做线性插值 = 跨越切点的并列组按比例分摊到两侧 = 并列得分随机打散时的期望，
    因此 Uplift@K 与分位表不依赖数据原始顺序（得分无并列时与“边界样本部分计入”完全一致）。
    """
    return {k: np.interp(pos, cum["n"], v) for k, v in cum.items() if k != "n"}


def _topk_sums(r: Ranked, w_sorted: Array, k: float, g_sorted: Array | None = None) -> dict[str, float]:
    """前 k 比例（按人数）人群的分组和，并列得分组按比例分摊。"""
    cum = _group_cumsums(r, w_sorted, g_sorted=g_sorted)
    return {key: float(v) for key, v in _interp_sums(cum, k * cum["n"][-1]).items()}


def _rate_stats(s: Mapping[str, float]) -> dict[str, float]:
    """组内均值与组间差的标准误。

    未加权：样本方差（Bessel 校正）+ Welch 标准误。
    e(X) 加权（含 W_t 键）：Hájek 均值 m = Σa·y/Σa，Var(m) ≈ Σa²(y-m)²/(Σa)²（线性化），两组相加。
    """
    if "W_t" in s:
        out: dict[str, float] = {}
        var_total = 0.0
        for g in ("t", "c"):
            W = s[f"W_{g}"]
            m = s[f"y_{g}"] / W if W > 0 else float("nan")
            v = (s[f"qyy_{g}"] - 2 * m * s[f"qy_{g}"] + m * m * s[f"q_{g}"]) / (W * W) if W > 0 else float("nan")
            out[f"rate_{g}"] = m
            var_total += max(v, 0.0) if v == v else v
        out["uplift"] = out["rate_t"] - out["rate_c"]
        out["se"] = float(np.sqrt(var_total)) if var_total == var_total else float("nan")
        return out
    out = {}
    for g in ("t", "c"):
        n, sy, syy = s[f"n_{g}"], s[f"y_{g}"], s[f"yy_{g}"]
        m = sy / n if n > 0 else float("nan")
        var = (syy / n - m * m) * n / (n - 1) if n > 1 else float("nan")
        out[f"rate_{g}"], out[f"var_{g}"] = m, max(var, 0.0) if var == var else var
    out["uplift"] = out["rate_t"] - out["rate_c"]
    out["se"] = float(np.sqrt(out["var_t"] / s["n_t"] + out["var_c"] / s["n_c"])) if s["n_t"] > 1 and s["n_c"] > 1 else float("nan")
    return out


def compute_uplift_at_k(y: Any, t: Any, score: Any, k_list: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
                        alpha: float = 0.05, weights: Any = None, e: Any = None) -> pd.DataFrame:
    """得分前 k 比例人群中处理组与对照组真实结果率之差（含 95% CI）及绝对增量人数。

    e 为 None：未加权组间差 + Welch CI（处理比例恒定的 RCT 适用）。
    给定交叉拟合的 e(X)：组内均值按 e(X) 加权自归一化（处理比例随 X 变化时必须如此），线性化 CI；
    前 k 人仍按人数截取。
    incremental_if_all_treated = uplift × n_k（若前 k 人全部处理的增量人数）
    incremental_qini            = 处理组口径的增量人数（未加权时为 Y_T - Y_C·N_T/N_C，与 Qini 同口径；加权时为 uplift × N_T）
    """
    from scipy.stats import norm

    y, t, s, w = _check(y, t, score, weights)
    r = rank_by_score(y, t, s)
    ws = w[r.order]
    gs = ipw_factor(t, e)[r.order] if e is not None else None
    z = norm.ppf(1 - alpha / 2)
    rows = []
    for k in k_list:
        sums = _topk_sums(r, ws, float(k), gs)
        st = _rate_stats(sums)
        n_k = sums["n_t"] + sums["n_c"]
        inc_q = (st["uplift"] * sums["n_t"] if gs is not None else
                 sums["y_t"] - sums["y_c"] * (sums["n_t"] / sums["n_c"] if sums["n_c"] > 0 else 0.0))
        rows.append({"k": k, "n": n_k, "n_t": sums["n_t"], "n_c": sums["n_c"],
                     "rate_t": st["rate_t"], "rate_c": st["rate_c"], "uplift": st["uplift"], "se": st["se"],
                     "ci_low": st["uplift"] - z * st["se"], "ci_high": st["uplift"] + z * st["se"],
                     "incremental_if_all_treated": st["uplift"] * n_k, "incremental_qini": inc_q})
    return pd.DataFrame(rows)


def uplift_at_k(y: Any, t: Any, score: Any, k: float = 0.2, weights: Any = None, e: Any = None) -> float:
    """标量版 Uplift@k（供 Bootstrap 使用）；给定 e 时为 e(X) 加权口径。"""
    y, t, s, w = _check(y, t, score, weights)
    r = rank_by_score(y, t, s)
    gs = ipw_factor(t, e)[r.order] if e is not None else None
    return _rate_stats(_topk_sums(r, w[r.order], k, gs))["uplift"]


def _rankdata(a: Array) -> Array:
    """平均秩（并列取平均），1 起始。"""
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    avg = (end - counts + 1 + end) / 2.0
    return avg[inv]


def spearman_corr(a: Any, b: Any) -> float:
    """Spearman 秩相关 = 平均秩上的 Pearson 相关。"""
    ra, rb = _rankdata(np.asarray(a, float)), _rankdata(np.asarray(b, float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


@dataclass
class DecileResult:
    table: pd.DataFrame
    spearman: float            # corr(分位靠前程度, 真实 uplift)：+1 = 完美单调递减
    n_negative: int            # 真实 uplift < 0 的分位数
    n_sig_negative: int        # 95% CI 上界 < 0 的分位数（显著的“反感人群 / Sleeping Dogs”）
    tail_uplift: float         # 最后一个分位的真实 uplift


def compute_decile_table(y: Any, t: Any, score: Any, n_bins: int = 10, alpha: float = 0.05,
                         e: Any = None) -> DecileResult:
    """按预测分等频切 n_bins 个分位（1 = 预测增益最高），计算每个分位真实组间 Uplift 与 CI。

    跨越分位切点的并列得分组按比例分摊到相邻分位（随机打散的期望），人数可能为小数；
    这样大面积并列的预测（如 IPW-TO 的常数尾部）不会因数据原始顺序而产生虚假的分位差异。
    给定 e(X) 时分位内的组间差按 e(X) 加权自归一化（分位仍按人数等分）。
    """
    from scipy.stats import norm

    y, t, s, w = _check(y, t, score)
    r = rank_by_score(y, t, s)
    gs = ipw_factor(t, e)[r.order] if e is not None else None
    cum = _group_cumsums(r, w[r.order], s[r.order], gs)
    edges = _interp_sums(cum, np.linspace(0.0, cum["n"][-1], n_bins + 1))
    z = norm.ppf(1 - alpha / 2)
    rows = []
    for d in range(1, n_bins + 1):
        sums = {k: float(v[d] - v[d - 1]) for k, v in edges.items()}
        st = _rate_stats(sums)
        n_d = sums["n_t"] + sums["n_c"]
        rows.append({"decile": d, "n": n_d, "n_t": sums["n_t"], "n_c": sums["n_c"],
                     "score_mean": sums["s"] / n_d, "rate_t": st["rate_t"], "rate_c": st["rate_c"],
                     "uplift": st["uplift"], "se": st["se"],
                     "ci_low": st["uplift"] - z * st["se"], "ci_high": st["uplift"] + z * st["se"]})
    tab = pd.DataFrame(rows)
    rho = spearman_corr(-tab["decile"].to_numpy(), tab["uplift"].to_numpy())
    return DecileResult(tab, rho, int((tab["uplift"] < 0).sum()), int((tab["ci_high"] < 0).sum()),
                        float(tab["uplift"].iloc[-1]))


# ---------------------------------------------------------------- Bootstrap
Kernel = Callable[[Array], float]


@dataclass(frozen=True)
class Metric:
    """可 Bootstrap 的指标：fn(y, t, score) 为普通调用；kernel(y, t, score, shared) 预排序后返回 f(weights)。"""
    name: str
    fn: Callable[[Array, Array, Array], float]
    kernel: Callable[[Array, Array, Array, dict], Kernel] | None = None

    def __call__(self, y: Any, t: Any, score: Any) -> float:
        return self.fn(y, t, score)


def _qini_kernel(y: Array, t: Array, score: Array, shared: dict) -> Kernel:
    r = rank_by_score(y, t, score)
    if "perfect_rank" not in shared:
        shared["perfect_rank"] = rank_by_score(y, t, perfect_score(y, t))
    rp: Ranked = shared["perfect_rank"]

    def f(w: Array) -> float:
        if shared.get("perfect_w") is not w:      # 同一次重抽样内所有模型共用完美曲线面积
            shared["perfect_w"], shared["perfect_area"] = w, _qini_area(rp, w[rp.order])
        best = shared["perfect_area"]
        return _qini_area(r, w[r.order]) / best if best > 0 else float("nan")
    return f


def _auuc_kernel(y: Array, t: Array, score: Array, shared: dict) -> Kernel:
    r = rank_by_score(y, t, score)
    return lambda w: _auuc_area(r, w[r.order])[0]


def _uplift_k_kernel(k: float, e: Array | None = None) -> Callable[[Array, Array, Array, dict], Kernel]:
    def make(y: Array, t: Array, score: Array, shared: dict) -> Kernel:
        r = rank_by_score(y, t, score)
        gs = ipw_factor(t, e)[r.order] if e is not None else None
        return lambda w: _rate_stats(_topk_sums(r, w[r.order], k, gs))["uplift"]
    return make


QINI = Metric("qini", lambda y, t, s: compute_qini_coefficient(y, t, s, normalize=True), _qini_kernel)
AUUC = Metric("auuc", lambda y, t, s: compute_auuc(y, t, s), _auuc_kernel)


def uplift_at(k: float, e: Any = None) -> Metric:
    """Uplift@k 指标对象；给定 e(X) 时为加权口径（e 与传入 bootstrap_samples 的 y/t 按行对齐）。"""
    ee = None if e is None else np.asarray(e, dtype=np.float64).ravel()
    return Metric(f"uplift@{int(round(k * 100))}", lambda y, t, s: uplift_at_k(y, t, s, k, e=ee), _uplift_k_kernel(k, ee))


def bootstrap_samples(y: Any, t: Any, scores: Mapping[str, Any], metrics: Mapping[str, Metric | Callable],
                      n_boot: int = 500, seed: int = 42) -> dict[str, dict[str, Array]]:
    """在同一组重抽样上计算所有模型 × 所有指标（配对 Bootstrap 的基础）。

    带 kernel 的 Metric 走预排序 + 计数权重的 O(n) 快速路径；普通函数走按下标重抽样的通用路径。
    返回 samples[model][metric] = 长度 n_boot 的数组。
    """
    y, t, _, _ = _check(y, t, np.zeros(len(np.asarray(y))))
    sc = {m: np.asarray(s, dtype=np.float64).ravel() for m, s in scores.items()}
    shared: dict = {}
    kern: dict[tuple[str, str], Kernel | None] = {}
    for m, s in sc.items():
        for name, met in metrics.items():
            kern[(m, name)] = met.kernel(y, t, s, shared) if isinstance(met, Metric) and met.kernel else None
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {m: {name: np.empty(n_boot) for name in metrics} for m in sc}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        for (m, name), f in kern.items():
            out[m][name][b] = f(w) if f is not None else metrics[name](y[idx], t[idx], sc[m][idx])
    return out


def percentile_ci(samples: Array, alpha: float = 0.05) -> tuple[float, float]:
    s = np.asarray(samples)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))


Z975 = 1.959963984540054


def quantile_mc_interval(samples: Array, q: float, z: float = Z975) -> tuple[float, float]:
    """Bootstrap 分位点的蒙特卡洛误差：用次序统计量给出 q 分位的 95% 区间（二项近似，j = Bq ± z·sqrt(Bq(1-q))）。
    区间宽度只反映重抽样次数有限带来的随机性，与统计推断本身的不确定性无关。"""
    s = np.sort(np.asarray(samples, dtype=np.float64)[np.isfinite(samples)])
    B = len(s)
    if B < 2:
        return float("nan"), float("nan")
    j, sd = q * (B - 1), z * np.sqrt(B * q * (1 - q))
    return float(s[max(0, int(np.floor(j - sd)))]), float(s[min(B - 1, int(np.ceil(j + sd)))])


def mc_error(samples: Array, p_value: float | None, alpha: float = 0.05) -> dict[str, float]:
    """蒙特卡洛误差检查：p 值的二项标准误 sqrt(p(1-p)/B)，以及百分位 CI 两个端点的 95% 蒙特卡洛区间半宽。"""
    s = np.asarray(samples, dtype=np.float64)
    B = int(np.isfinite(s).sum())
    lo_i, hi_i = quantile_mc_interval(s, alpha / 2), quantile_mc_interval(s, 1 - alpha / 2)
    out = {"n_boot": B, "ci_low_mc_interval": list(lo_i), "ci_high_mc_interval": list(hi_i),
           "ci_endpoint_mc_halfwidth": float(max(lo_i[1] - lo_i[0], hi_i[1] - hi_i[0]) / 2)}
    if p_value is not None:
        out["p_mc_se"] = float(np.sqrt(p_value * (1 - p_value) / B)) if B else float("nan")
    return out


def bootstrap_p_value(d: Array) -> float:
    """配对差值的双侧 p 值 p = 2·min(P(d*≤0), P(d*≥0))（+1 平滑）。"""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    B = len(d)
    return float(min(1.0, 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1))))


def paired_summary(samples_a: Array, samples_b: Array, observed_a: float, observed_b: float,
                   alpha: float = 0.05) -> dict[str, float]:
    """配对差值 d = a - b 的均值、百分位 CI、双侧 p 值（+1 平滑），以及蒙特卡洛误差（p 值标准误、CI 端点半宽）。"""
    d = np.asarray(samples_a) - np.asarray(samples_b)
    d = d[np.isfinite(d)]
    B = len(d)
    lo, hi = percentile_ci(d, alpha)
    p = bootstrap_p_value(d)
    mc = mc_error(d, p, alpha)
    return {"observed_a": observed_a, "observed_b": observed_b, "diff_observed": observed_a - observed_b,
            "diff_mean": float(d.mean()), "ci_low": lo, "ci_high": hi, "p_value": float(p), "n_boot": B,
            "p_mc_se": mc["p_mc_se"], "ci_mc_halfwidth": mc["ci_endpoint_mc_halfwidth"]}


def paired_bootstrap_test(y: Any, t: Any, score_a: Any, score_b: Any, metric_fn: Metric | Callable = QINI,
                          n_boot: int = 500, seed: int = 42, alpha: float = 0.05) -> dict[str, float]:
    """两模型在同一测试集上的配对自助法显著性检验：差值均值、95% CI 与双侧 p 值。"""
    smp = bootstrap_samples(y, t, {"a": score_a, "b": score_b}, {"m": metric_fn}, n_boot, seed)
    return paired_summary(smp["a"]["m"], smp["b"]["m"], float(metric_fn(y, t, score_a)),
                          float(metric_fn(y, t, score_b)), alpha)


def holm_multipliers(pvalues: Mapping[str, float]) -> dict[str, int]:
    """Holm 校正中每个假设的乘数 m - i（i 为升序名次，从 0 起），用于把原始 p 的蒙特卡洛标准误换算到校正后尺度。"""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    return {k: len(items) - i for i, (k, _) in enumerate(items)}


def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni 多重比较校正。"""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
