"""同一资金上限下的策略比较：成本场景、确定性排序与整数预算分配。

- 成本一律用整数最小货币单位；预算 B = ⌊pct · Σc / 100⌋（pct 为整数百分数，避免浮点差一个单位）；
- 排序：分数降序，同分按固定盐与 row_id 的稳定哈希（splitmix64，不依赖进程的内置 hash）；
- 分配：按顺序逐个考虑，放得下就选、放不下就跳过并继续看后面更便宜的人，余额低于最小成本即停止；
- 重抽样版本把每个用户的计数视为同一位置上连续的副本，与“展开成逐副本再分配”逐个一致；
- 所有规则在同一场景、同一批人上共享同一个逐用户成本向量，成本只由已冻结的响应得分切点、行标识与种子生成，
  从不读取结果、曝光或残差。
"""
from __future__ import annotations

import numpy as np

from src.optimization.pacing import fill_in_order


def splitmix64(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def stable_keys(row_id: np.ndarray, salt: int) -> np.ndarray:
    """行标识与盐的稳定哈希（跨进程、跨平台一致）。"""
    with np.errstate(over="ignore"):
        return splitmix64(np.asarray(row_id, dtype=np.uint64) ^ splitmix64(np.array([salt], dtype=np.uint64))[0])


def ranking_order(score: np.ndarray, tie_keys: np.ndarray) -> np.ndarray:
    s = np.asarray(score, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("Invalid score")
    return np.lexsort((tie_keys, -s))                      # 主键：分数降序；次键：稳定哈希


def _check_costs(cost_units: np.ndarray, budget_units: int) -> np.ndarray:
    c = np.asarray(cost_units)
    if not np.issubdtype(c.dtype, np.integer) or (c <= 0).any():
        raise ValueError("Costs must be positive integers")
    if not isinstance(budget_units, (int, np.integer)) or budget_units < 0:
        raise ValueError("Budget must be a nonnegative integer")
    return c


def budget_units(cost_units: np.ndarray, pct: int, counts: np.ndarray | None = None) -> int:
    total = int(np.asarray(cost_units, dtype=np.int64) @ (np.ones(len(cost_units), dtype=np.int64) if counts is None
                                                          else np.asarray(counts, dtype=np.int64)))
    return (int(pct) * total) // 100


def allocate(order: np.ndarray, cost_units: np.ndarray, budget: int) -> tuple[np.ndarray, int]:
    """返回 (0/1 选择, 实际支出)。与逐个判断的参考实现逐用户一致。"""
    c = _check_costs(cost_units, budget)
    sel, _, _ = fill_in_order(np.asarray(order), c.astype(np.float64), float(budget))
    x = np.zeros(len(c), dtype=np.int8)
    x[sel] = 1
    spent = int(c[sel].sum())
    if spent > budget:
        raise ArithmeticError("Allocation exceeds budget")
    return x, spent


def _allocate_sorted(c_s: np.ndarray, k_s: np.ndarray, budget: int, block: int = 8192) -> tuple[np.ndarray, int]:
    """输入已按名次排好的成本与副本数，返回同顺序的选中副本数与支出（整数运算，逐副本“放不下就跳过”）。
    先用累计和装入最长前缀；余额很小时只需向后分块查找第一个放得下的人，余额低于最小成本立即停止。"""
    n = len(c_s)
    x = np.zeros(n, dtype=np.int64)
    rem, i = int(budget), 0
    cmin = int(c_s.min()) if n else 1
    while i < n and rem >= cmin:
        if rem >= 64 * cmin:                                 # 余额大：对剩余部分整段做累计和
            idx = np.arange(i, n)[(c_s[i:] <= rem) & (k_s[i:] > 0)] if i else None
            cc, kk = (c_s, k_s) if idx is None else (c_s[idx], k_s[idx])
            if not len(cc):
                break
            cum = np.cumsum(kk * cc)
            j = int(np.searchsorted(cum, rem, side="right"))  # 前 j 个位置的全部副本放得下
            x[slice(0, j) if idx is None else idx[:j]] = kk[:j]
            rem -= int(cum[j - 1]) if j else 0
            if j >= len(cc):
                break
            h = j if idx is None else int(idx[j])
        else:                                                # 余额小：找下一个放得下的人
            hits = np.flatnonzero((c_s[i:i + block] <= rem) & (k_s[i:i + block] > 0))
            if not hits.size:
                i += block
                continue
            h = i + int(hits[0])
        take = min(int(k_s[h]), rem // int(c_s[h]))          # 可能只放得下部分副本，其余副本跳过
        x[h] = take
        rem -= take * int(c_s[h])
        i = h + 1
    return x, int(budget) - rem


def allocate_weighted(order: np.ndarray, cost_units: np.ndarray, counts: np.ndarray, budget: int) -> tuple[np.ndarray, int]:
    """重抽样计数下的分配：用户 i 有 counts_i 个副本、在顺序中连续出现；返回每个用户被选中的副本数与支出。"""
    c = _check_costs(cost_units, budget).astype(np.int64)
    k = np.asarray(counts, dtype=np.int64)
    o = np.asarray(order)
    xs, spent = _allocate_sorted(c[o], k[o], budget)
    x = np.zeros(len(c), dtype=np.int64)
    x[o] = xs
    return x, spent


def bootstrap_reference(psi: np.ndarray, costs: list[np.ndarray], orders_a: list[np.ndarray], orders_b: list[np.ndarray],
                        pct: int, value: float, unit: float, n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """参考对照的批次级配对 Bootstrap：每轮对用户有放回抽样，A / B 与全部成本场景共享同一组抽样；保留用户重数，
    重算全员总成本、资金上限与两种规则的选择边界；同一用户的多个成本场景先取平均，再进入该轮统计量（样本量不是 5N）。
    名次顺序与重抽样无关（分数、成本、并列哈希都是逐用户固定的），因此只需按重数重新装预算。"""
    n = len(psi)
    pre = []
    for c, oa, ob in zip(costs, orders_a, orders_b):
        c = np.asarray(c, dtype=np.int64)
        pre.append((c, [(o, c[o], np.asarray(psi)[o]) for o in (oa, ob)]))
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in ("d_profit", "d_visits", "d_spend")}
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.int64)
        di, ds = 0.0, 0.0
        for c, arms in pre:
            budget = (pct * int(c @ w)) // 100
            inc, sp = [], []
            for o, cs, ps in arms:
                xs, spent = _allocate_sorted(cs, w[o], budget)
                inc.append(float(xs @ ps))
                sp.append(spent * unit)
            di += inc[1] - inc[0]
            ds += sp[1] - sp[0]
        di, ds = di / len(pre), ds / len(pre)
        out["d_visits"][i], out["d_spend"][i], out["d_profit"][i] = di, ds, value * di - ds
    return out


CONFIG_KEYS = {"schema_version", "target", "parent_mode", "budget_basis", "budget_fractions", "value_per_visit", "cost_unit",
               "fixed_cost_units", "tier_cost_units", "cost_scenarios", "policies", "random_cost_seeds", "tie_seed",
               "primary_scenario", "secondary_value_grid", "bootstrap_probe_reps", "bootstrap_reps", "bootstrap_max_minutes",
               "bootstrap_min_reps"}
POLICIES = ("response", "uplift", "response_per_cost", "uplift_per_cost")
SCENARIOS = ("fixed", "independent", "positive", "negative")


def validate_config(cfg: dict) -> dict:
    """逐项校验独立分析配置；未知键、未知场景、未知规则、非整数成本或非整数百分数预算都直接报错。"""
    def bad(msg):
        raise ValueError(f"monetary_analysis 配置错误：{msg}")
    unknown, miss = set(cfg) - CONFIG_KEYS, CONFIG_KEYS - set(cfg)
    if unknown or miss:
        bad(f"未知键 {sorted(unknown)}，缺少 {sorted(miss)}")
    if cfg["schema_version"] != 1:
        bad("schema_version 只支持 1")
    if cfg["budget_basis"] != "total_eligible_cost":
        bad("budget_basis 只支持 total_eligible_cost")
    if not set(cfg["cost_scenarios"]) <= set(SCENARIOS) or len(set(cfg["cost_scenarios"])) != len(cfg["cost_scenarios"]):
        bad(f"成本场景 {cfg['cost_scenarios']}")
    if not set(cfg["policies"]) <= set(POLICIES):
        bad(f"投放规则 {cfg['policies']}")
    for b in cfg["budget_fractions"]:
        if not 0 < b <= 1 or abs(b * 100 - round(b * 100)) > 1e-9:
            bad(f"预算比例 {b} 必须是 (0, 1] 内的整数百分数")
    for c in (cfg["fixed_cost_units"], *cfg["tier_cost_units"]):
        if not isinstance(c, int) or c <= 0:
            bad(f"成本 {c} 必须是正整数最小单位")
    ps = cfg["primary_scenario"]
    need = {"cost", "budget_fraction", "policy_a", "policy_b", "outcome", "estimator", "aggregate"}
    if set(ps) != need:
        bad(f"primary_scenario 的键应为 {sorted(need)}")
    if ps["cost"] not in cfg["cost_scenarios"] or ps["budget_fraction"] not in cfg["budget_fractions"] \
            or not {ps["policy_a"], ps["policy_b"]} <= set(cfg["policies"]):
        bad("参考对照必须落在基础矩阵内")
    if (ps["outcome"], ps["estimator"], ps["aggregate"]) != ("incremental_net_profit_difference", "dr", "mean_over_cost_seeds"):
        bad("参考对照的 outcome / estimator / aggregate 不受支持")
    return cfg


def rule_scores(rule: str, r: np.ndarray, tau: np.ndarray, c: np.ndarray, value: float) -> np.ndarray:
    if rule == "response":
        return r
    if rule == "uplift":
        return tau
    if rule == "response_per_cost":
        return r / c
    if rule == "uplift_per_cost":
        return value * tau / c
    raise ValueError(f"未知规则 {rule}")


def allocate_reference(scores, cost_units, tie_keys, budget_units_: int) -> tuple[list[int], int]:
    """逐个判断的参考实现（只用于测试与小样本核对）。"""
    from math import isfinite
    from numbers import Integral
    n = len(scores)
    if len(cost_units) != n or len(tie_keys) != n or len(set(tie_keys)) != n:
        raise ValueError("Invalid lengths or duplicate tie keys")
    if not isinstance(budget_units_, Integral) or budget_units_ < 0:
        raise ValueError("Budget must be a nonnegative integer")
    if any(not isinstance(c, Integral) or c <= 0 for c in cost_units):
        raise ValueError("Costs must be positive integers")
    if any(not isfinite(s) for s in scores):
        raise ValueError("Invalid score")
    order = sorted(range(n), key=lambda i: (-float(scores[i]), tie_keys[i]))
    left = int(budget_units_)
    selected = [0] * n
    for i in order:
        if cost_units[i] <= left:
            selected[i] = 1
            left -= int(cost_units[i])
        if left == 0:
            break
    return selected, int(budget_units_) - left


def check_row_ids(row_id: np.ndarray, n: int) -> np.ndarray:
    """行标识必须是长度为 n 的一维整数、非空且唯一：成本按行标识分发，标识不合法就无法保证“同一用户同一成本”。"""
    ids = np.asarray(row_id)
    if ids.ndim != 1 or len(ids) != n:
        raise ValueError(f"row_id 的形状 {ids.shape} 与 {n} 个分数不符")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"row_id 必须是不含空值的整数，实际类型 {ids.dtype}")
    if len(np.unique(ids)) != n:
        raise ValueError("row_id 存在重复")
    return ids


def cost_scenarios(response_score: np.ndarray, tier_cuts: list[float], tier_units: list[int], fixed_units: int,
                   row_id: np.ndarray, scenarios: list[str], random_seeds: list[int], tie_seed: int) -> dict[str, np.ndarray]:
    """逐用户整数成本向量。positive：冻结的响应得分切点分档（低 / 中 / 高响应 → 低 / 中 / 高成本，复现 V2 假设）；
    independent_<seed>：按行标识排序确定接收位置、按行标识与种子的稳定哈希确定成本来源，把 positive 向量置换一次
    （档位人数与总成本不变；同一用户的成本与输入行序无关）；
    negative：保持三档人数，按响应得分从高到低分配从低到高的成本（同分用稳定哈希打散）；fixed：每人相同成本。"""
    r = np.asarray(response_score, dtype=np.float64)
    row_id = check_row_ids(row_id, len(r))
    tiers = np.asarray(tier_units, dtype=np.int64)
    pos = tiers[np.searchsorted(np.asarray(tier_cuts, dtype=np.float64), r, side="right")]
    out: dict[str, np.ndarray] = {}
    known = {"fixed", "independent", "positive", "negative"}
    unknown = set(scenarios) - known
    if unknown:
        raise ValueError(f"未知成本场景 {sorted(unknown)}")
    for sc in scenarios:
        if sc == "fixed":
            out["fixed"] = np.full(len(r), int(fixed_units), dtype=np.int64)
        elif sc == "positive":
            out["positive"] = pos
        elif sc == "negative":
            order = ranking_order(r, stable_keys(row_id, tie_seed))   # 响应从高到低
            neg = np.empty(len(r), dtype=np.int64)
            neg[order] = np.sort(pos)                                  # 最高响应拿最低成本，档位人数不变
            out["negative"] = neg
        else:
            dst = np.argsort(row_id, kind="stable")                             # 接收位置：第 k 小的行标识
            for s in random_seeds:
                src = np.argsort(stable_keys(row_id, int(s)), kind="stable")     # 成本来源：第 k 小的稳定哈希
                cost = np.empty_like(pos)
                cost[dst] = pos[src]                                             # 两端都由行标识决定，与输入行序无关
                out[f"independent_{s}"] = cost
    return out
