"""同货币预算分配（T02、T04–T10）：参考实现逐用户一致、成本场景公平、整数预算、标签不影响名单、重抽样副本一致。"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

from src.optimization.monetary_policy import (allocate, allocate_reference, allocate_weighted, bootstrap_reference, budget_units,
                                              cost_scenarios, ranking_order, rule_scores, stable_keys, validate_config)
from src.utils.config import ROOT

CFG = yaml.safe_load((ROOT / "configs" / "monetary_analysis.yaml").read_text(encoding="utf-8"))


def _pop(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    r = np.round(rng.gamma(0.5, 0.1, n), 3)                                  # 带并列
    return np.arange(n) * 7 + 3, r, 0.3 * r + 0.01 * rng.normal(size=n), rng


def _costs(rid, r):
    return cost_scenarios(r, list(np.quantile(r, [1 / 3, 2 / 3])), [15, 20, 30], 20, rid, CFG["cost_scenarios"],
                          CFG["random_cost_seeds"], 42)


def test_reference_examples_from_plan():
    assert allocate_reference([3, 2, 1], [20, 30, 15], [0, 1, 2], 35) == ([1, 0, 1], 35)      # T07
    assert allocate_reference([1, 1], [20, 20], [8, 3], 20) == ([0, 1], 20)
    assert allocate_reference([1], [20], [0], 0) == ([0], 0)
    x, s = allocate(ranking_order(np.array([3., 2, 1]), np.arange(3, dtype=np.uint64)), np.array([20, 30, 15]), 35)
    assert x.tolist() == [1, 0, 1] and s == 35


def test_vectorized_matches_reference_and_weighted_matches_copies():
    rng = np.random.default_rng(3)
    for it in range(400):                                                    # T09
        n = int(rng.integers(1, 40))
        s = rng.integers(0, 6, n).astype(float)
        c = rng.choice([15, 20, 30] if it % 2 else [1, 7, 90, 400], n)
        k = stable_keys(np.arange(n), 42)
        B = int(rng.integers(0, int(c.sum()) + 60))
        o = ranking_order(s, k)
        x, sp = allocate(o, c, B)
        ref, sp_ref = allocate_reference(s.tolist(), [int(v) for v in c], [int(v) for v in k], B)
        assert x.tolist() == ref and sp == sp_ref <= B
        w = rng.integers(0, 4, n)                                            # T10：计数 = 连续副本
        xw, spw = allocate_weighted(o, c, w, B)
        exp, rem = np.zeros(n, int), B
        for i in o:
            for _ in range(w[i]):
                if c[i] <= rem:
                    exp[i] += 1
                    rem -= c[i]
        assert np.array_equal(xw, exp) and spw == B - rem


def test_cost_scenarios_share_margins_and_have_intended_direction():
    rid, r, _, _ = _pop()                                                    # T06
    C = _costs(rid, r)
    assert len(C) == 3 + 5
    tiers = {k: tuple((v == u).sum() for u in (15, 20, 30)) for k, v in C.items() if k != "fixed"}
    assert len(set(tiers.values())) == 1 and len({int(C[k].sum()) for k in tiers}) == 1
    corr = {k: np.corrcoef(v, r)[0, 1] for k, v in C.items() if k != "fixed"}
    assert corr["positive"] > 0.4 and corr["negative"] < -0.4
    assert all(abs(corr[f"independent_{s}"]) < 0.08 for s in CFG["random_cost_seeds"])
    assert not np.array_equal(C["independent_42"], C["independent_123"])
    perm = np.random.default_rng(1).permutation(len(r))                      # 同一行标识在任意行序下得到相同成本
    cuts = list(np.quantile(r, [1 / 3, 2 / 3]))
    Cp = cost_scenarios(r[perm], cuts, [15, 20, 30], 20, rid[perm], CFG["cost_scenarios"], CFG["random_cost_seeds"], 42)
    assert list(Cp) == list(C) and all(np.array_equal(Cp[k], C[k][perm]) for k in C)
    with pytest.raises(ValueError, match="未知成本场景"):
        cost_scenarios(r, cuts, [15, 20, 30], 20, rid, ["weekend"], [], 42)


def _independent_run(ids, r):
    """从原始分数重新生成独立成本并分配，返回按 row_id 还原的（成本, 入选）。"""
    c = cost_scenarios(r, [1 / 3, 2 / 3], [15, 20, 30], 20, ids, ["independent"], [42], 42)["independent_42"]
    x, _ = allocate(ranking_order(rule_scores("response_per_cost", r, r, c.astype(float), 3.0), stable_keys(ids, 42)), c, budget_units(c, 30))
    o = np.argsort(ids)
    return c[o], x[o]


def test_independent_cost_follows_user_not_row_position():
    """R01：3,000 人只换行序。V2.1 的 pos[perm] 按输入位置分发成本，1,941 人成本改变、582 人入选改变；修复后都必须为 0。"""
    rng = np.random.default_rng(42)
    ids, r, p = np.arange(3000), rng.random(3000), rng.permutation(3000)
    (c1, x1), (c2, x2) = _independent_run(ids, r), _independent_run(ids[p], r[p])
    assert int((c1 != c2).sum()) == 0 and int((x1 != x2).sum()) == 0

    old = lambda i, s: np.array([15, 20, 30])[np.searchsorted([1 / 3, 2 / 3], s, side="right")][np.argsort(stable_keys(i, 42), kind="stable")]  # noqa: E731
    assert int((old(ids, r) != old(ids[p], r[p])[np.argsort(ids[p])]).sum()) == 1941      # 夹具确实能暴露原缺陷
    assert np.array_equal(c1, old(ids, r))                                                 # 已按行标识排序的输入，数值与旧版相同


def test_every_cell_is_row_order_invariant():
    """R02：非连续行标识、同分、两种换序 × 5 个独立种子 × 4 类成本 × 4 档预算 × 4 种规则，每次都从原始分数重新造成本。"""
    n, rng = 2000, np.random.default_rng(9)
    rid = np.sort(rng.choice(10 ** 12, n, replace=False)) - 10 ** 6                        # 非连续，且含很大的值
    r = np.round(rng.gamma(0.5, 0.1, n), 2)                                                # 大量同分
    tau = np.round(0.3 * r + 0.02 * rng.normal(size=n), 2)
    cuts = list(np.quantile(r, [1 / 3, 2 / 3]))
    assert len(np.unique(r)) < n / 10

    def run(p):
        C = cost_scenarios(r[p], cuts, [15, 20, 30], 20, rid[p], CFG["cost_scenarios"], CFG["random_cost_seeds"], 42)
        back, out = np.argsort(rid[p]), {}
        for k, c in C.items():
            for rule in CFG["policies"]:
                order = ranking_order(rule_scores(rule, r[p], tau[p], c.astype(float), 3.0), stable_keys(rid[p], 42))
                for b in CFG["budget_fractions"]:
                    B = budget_units(c, round(b * 100))
                    x, spent = allocate(order, c, B)
                    assert spent <= B and spent == int(c[x == 1].sum())
                    out[k, rule, b] = (c[back], x[back], B)
        return out

    base = run(np.arange(n))
    assert len(base) == (3 + 5) * 4 * 4
    for p in (rng.permutation(n), np.arange(n)[::-1]):
        for k, (c, x, B) in run(p).items():
            assert np.array_equal(c, base[k][0]) and np.array_equal(x, base[k][1]) and B == base[k][2], k


def test_invalid_row_ids_rejected():
    """R03：行标识为空、重复、非整数或长度不符都拒绝，不生成成本。"""
    rid, r, _, _ = _pop(n=30)
    dup, nan, none = rid.copy(), rid.astype(float), rid.astype(object)
    dup[3], nan[3], none[3] = dup[4], np.nan, None
    for bad in (dup, nan, none, rid[:-1], rid.reshape(-1, 1), rid.astype(str)):
        with pytest.raises(ValueError, match="row_id"):
            _costs(bad, r)


def test_fixed_cost_keeps_ranking_and_selection_ignores_row_order():
    rid, r, tau, rng = _pop(seed=2)
    keys, c = stable_keys(rid, 42), np.full(len(r), 20)
    for rule in ("response", "uplift"):                                      # T05
        raw = ranking_order(rule_scores(rule, r, tau, c, 3.0), keys)
        assert np.array_equal(raw, ranking_order(rule_scores(f"{rule}_per_cost", r, tau, c, 3.0), keys))
    C = _costs(rid, r)["positive"]
    B = budget_units(C, 30)
    sel = set(rid[allocate(ranking_order(r, keys), C, B)[0] == 1])
    p = rng.permutation(len(r))                                              # T02：打乱行序后按行标识投放集合不变
    sel2 = set(rid[p][allocate(ranking_order(r[p], keys[p]), C[p], B)[0] == 1])
    assert sel == sel2


def test_budget_edges_and_invalid_inputs():
    c, o = np.array([15, 20, 30]), np.array([2, 0, 1])                       # T08
    assert allocate(o, c, 0)[1] == 0 and allocate(o, c, 14)[0].sum() == 0
    x, s = allocate(o, c, 10_000)
    assert x.sum() == 3 and s == 65
    assert budget_units(c, 30) == 19                                         # ⌊0.30 × 65⌋，整数运算
    for bad_c, bad_b in ((np.array([0, 20, 30]), 10), (np.array([1.5, 2, 3]), 10), (c, -1), (c, 3.5)):
        with pytest.raises(ValueError):
            allocate(o, bad_c, bad_b)
    with pytest.raises(ValueError):
        ranking_order(np.array([1.0, np.nan]), np.arange(2, dtype=np.uint64))


def test_reference_bootstrap_matches_expanded_copies_and_shares_resamples():
    rid, r, tau, rng = _pop(n=500, seed=4)
    psi = 0.01 + 0.2 * rng.normal(size=500)
    keys, C = stable_keys(rid, 42), _costs(rid, r)
    cs = [C["independent_42"], C["independent_123"]]
    oa = [ranking_order(rule_scores("response_per_cost", r, tau, c, 3.0), keys) for c in cs]
    ob = [ranking_order(rule_scores("uplift_per_cost", r, tau, c, 3.0), keys) for c in cs]
    out = bootstrap_reference(psi, cs, oa, ob, 30, 3.0, 0.001, 4, seed=7)
    assert np.array_equal(out["d_profit"], bootstrap_reference(psi, cs, oa, ob, 30, 3.0, 0.001, 4, seed=7)["d_profit"])
    g = np.random.default_rng(7)
    for i in range(4):
        w = np.bincount(g.integers(0, 500, 500), minlength=500)
        dp = []
        for c, a, b in zip(cs, oa, ob):
            idx = {}
            for nm, o in (("a", a), ("b", b)):
                ex = np.repeat(o, w[o])                                      # 按名次展开的逐副本顺序
                left, inc, sp = (30 * int(c[ex].sum())) // 100, 0.0, 0
                for u in ex:
                    if c[u] <= left:
                        left -= int(c[u])
                        inc += psi[u]
                        sp += int(c[u])
                idx[nm] = 3.0 * inc - sp * 0.001
            dp.append(idx["b"] - idx["a"])
        assert out["d_profit"][i] == pytest.approx(np.mean(dp), abs=1e-9)
    same = bootstrap_reference(psi, cs, oa, oa, 30, 3.0, 0.001, 3, seed=1)   # T01：自比为零
    assert (same["d_profit"] == 0).all()


def test_selection_does_not_use_outcomes_and_config_is_strict():
    import inspect

    import src.optimization.monetary_policy as mp
    for fn in (mp.cost_scenarios, mp.rule_scores, mp.allocate, mp.ranking_order):   # T04：名单只依赖得分、成本与行标识
        assert not {"y", "t", "psi", "outcome", "exposure", "visit"} & set(inspect.signature(fn).parameters)
    validate_config(copy.deepcopy(CFG))
    for mutate in (lambda c: c.update(surprise=1), lambda c: c["cost_scenarios"].append("weekend"),
                   lambda c: c.update(budget_fractions=[0.125]), lambda c: c.update(fixed_cost_units=20.5),
                   lambda c: c["primary_scenario"].update(budget_fraction=0.4), lambda c: c["policies"].append("oracle")):
        bad = copy.deepcopy(CFG)
        mutate(bad)
        with pytest.raises(ValueError):
            validate_config(bad)


def test_stage10_end_to_end_selection_unchanged_when_labels_flip(tmp_path, monkeypatch):
    """T04 端到端：反转 Test 的 visit 后，名单、成本、预算逐行不变，只有评价结果改变；两次分析身份不同，互不覆盖。"""
    import json

    import pandas as pd

    from src.data.loader import split_path
    from tests.policy_fixture import load_script, make_run

    ctx = make_run(tmp_path)
    load_script("02b_select_and_freeze").select_and_freeze(ctx)
    m10 = load_script("10_monetary_budget")
    ctx.args = {"config": "configs/monetary_analysis.yaml"}
    monkeypatch.setattr(m10, "context_from_cli", lambda *a, **k: ctx)
    m10.main()
    first = next((ctx.artifacts / "analysis").iterdir())
    p = split_path(ctx, "criteo", "test")
    d = pd.read_parquet(p)
    d["visit"] = np.random.default_rng(0).permutation(1 - d["visit"].to_numpy())           # R03：反转并打乱结果标签
    d.to_parquet(p, index=False)
    m10.main()
    dirs = list((ctx.artifacts / "analysis").iterdir())
    assert len(dirs) == 2
    second = next(x for x in dirs if x != first)
    a, b = (pd.read_csv(x / "monetary_policy.csv") for x in (first, second))
    assert len(a) == 128
    key = ["cost_scenario", "cost_seed", "budget_frac", "policy", "budget_cap", "spend", "n_selected", "selection_sha256"]
    pd.testing.assert_frame_equal(a[key], b[key])
    assert not np.allclose(a["net_profit"], b["net_profit"])
    ca, cb = (pd.read_csv(x / "cost_diagnostics.csv")["cost_fingerprint"] for x in (first, second))
    assert ca.equals(cb) and (a["spend"] <= a["budget_cap"] + 1e-9).all()
    s = json.loads((first / "monetary_summary.json").read_text(encoding="utf-8"))
    assert s["reference"]["definition"]["budget_fraction"] == 0.30 and s["reference"]["n_users"] == len(d)


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_replay_aborts_on_missing_or_changed_inputs_and_keeps_results(tmp_path, monkeypatch):
    """R09：缺预测、预测或切分清单被改、Test 内容被改时，复算前的核对都中止，原有分析结果逐字节不变。"""
    import json

    import pandas as pd

    from scripts.check_replay_inputs import check_replay_inputs
    from src.data.loader import split_path
    from src.policy.analysis import AnalysisError
    from src.policy.registry import PolicyError
    from tests.policy_fixture import load_script, make_run

    ctx = make_run(tmp_path)
    load_script("02b_select_and_freeze").select_and_freeze(ctx)
    m10 = load_script("10_monetary_budget")
    ctx.args = {"config": "configs/monetary_analysis.yaml"}
    monkeypatch.setattr(m10, "context_from_cli", lambda *a, **k: ctx)
    m10.main()
    aid = next((ctx.artifacts / "analysis").iterdir()).name
    assert check_replay_inputs(ctx, aid)["analysis_id"] == aid
    before = _tree(ctx.artifacts / "analysis")

    preds, test, splits = ctx.processed / "preds_visit_test.parquet", split_path(ctx, "criteo", "test"), ctx.artifacts / "splits.json"
    raw = {p: p.read_bytes() for p in (preds, test, splits)}

    def bump(p, col):
        d = pd.read_parquet(p)
        d[col] = d[col].to_numpy()[::-1]
        d.to_parquet(p, index=False)

    def edit_splits():
        s = json.loads(splits.read_text(encoding="utf-8"))
        s["criteo"]["splits"]["test"]["n"] += 1
        splits.write_text(json.dumps(s), encoding="utf-8")

    for change, err, stops_stage10 in ((preds.unlink, AnalysisError, True), (lambda: bump(preds, "response"), PolicyError, True),
                                       (edit_splits, PolicyError, True), (lambda: bump(test, "visit"), AnalysisError, False)):
        change()
        with pytest.raises(err):
            check_replay_inputs(ctx, aid)
        if stops_stage10:                                                    # 阶段 10 自身也会中止，不只靠预检
            with pytest.raises(err):
                m10.main()
        assert _tree(ctx.artifacts / "analysis") == before
        for p, b in raw.items():
            p.write_bytes(b)
    assert check_replay_inputs(ctx, aid)["analysis_id"] == aid
