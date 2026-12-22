"""V4 M1 · 三个缺陷的失败用例（V3 历史包只附勘误，在 V4 适配层修复）。

1. 访问时间：分离访问尝试、首次成功读取、评价完成；意图先落盘，成功对齐立即追加；恢复不覆盖；悬空意图标不确定。
2. 差值列：*_dr 与 *_truth 分开，符号冲突与真值负结果在没有 Bootstrap 时也要被抓到。
3. 付费臂：零个 / 一个 / 多个付费臂分开计；软期望、原生 argmax、仅修复、最终名单分别验。
"""
from __future__ import annotations

import datetime as dt
import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.v3.errors import AcceptanceError
from src.v4 import metrics as MT
from src.v4.access import AccessJournal, LabelGateV4, UnsealCredential, journal_summary


def _cred(run="r1", scope="smoke"):
    return UnsealCredential(run, scope, (0,), "a" * 64, "b" * 64, _verified=True)


def _lab(ids):
    return pd.DataFrame({"row_id": np.asarray(ids, np.int64), "y": np.arange(len(ids))})


# ---------------------------------------------------------------- 1. 访问事件
def test_intent_is_persisted_before_reader_and_success_right_after(tmp_path):
    j = tmp_path / "access.jsonl"
    gate = LabelGateV4("semi", "smoke", "r1", "M6", unseal=_cred(), log_path=j)

    def reader():
        rows = [json.loads(x) for x in j.read_text().splitlines()]
        assert rows[-1]["event"] == "intent", "读取前必须先持久化意图"
        return _lab([2, 1])

    gate.read("eval", reader, expected_ids=np.array([1, 2]), kind="truth", block=0)
    ev = [json.loads(x) for x in j.read_text().splitlines()]
    assert [e["event"] for e in ev] == ["intent", "read_ok"]
    assert ev[1]["intent_id"] == ev[0]["intent_id"] and ev[1]["time"] >= ev[0]["time"]


def test_crash_after_read_before_report_and_recovery_does_not_overwrite(tmp_path):
    j = tmp_path / "access.jsonl"
    g1 = LabelGateV4("semi", "smoke", "r1", "M6", unseal=_cred(), log_path=j)
    g1.read("eval", lambda: _lab([1, 2]), expected_ids=np.array([1, 2]), kind="truth", block=0)
    first_ok = [json.loads(x) for x in j.read_text().splitlines()][-1]["time"]
    with pytest.raises(RuntimeError):                                     # 注入：读取后、写报告前崩溃
        raise RuntimeError("crash before report")
    n_before = len(j.read_text().splitlines())
    g2 = LabelGateV4("semi", "smoke", "r1", "M6", unseal=_cred(), log_path=j)   # 恢复
    g2.read("eval", lambda: _lab([1, 2]), expected_ids=np.array([1, 2]), kind="truth", block=0)
    AccessJournal(j).complete("evaluation")
    s = journal_summary(j)
    assert len(j.read_text().splitlines()) == n_before + 3                 # 只追加，不覆盖
    assert s["first_success_utc"] == first_ok and s["first_attempt_utc"] <= first_ok
    assert s["completed_utc"] > s["first_success_utc"] and s["recoveries"] == 1 and s["uncertain"] == []


def test_dangling_intent_is_uncertain_and_retry_is_explicit(tmp_path):
    j = tmp_path / "access.jsonl"
    gate = LabelGateV4("semi", "smoke", "r1", "M6", unseal=_cred(), log_path=j)

    def dies():
        raise SystemExit("power loss")                                    # 读取后断电：没有结果事件

    with pytest.raises(SystemExit):
        gate.read("eval", dies, expected_ids=np.array([1]), kind="truth", block=0)
    s = journal_summary(j)
    assert len(s["uncertain"]) == 1 and s["first_success_utc"] is None
    gate.read("eval", lambda: _lab([1]), expected_ids=np.array([1]), kind="truth", block=0)
    ev = [json.loads(x) for x in j.read_text().splitlines()]
    assert ev[-2]["event"] == "intent" and ev[-2]["retry_of"] == s["uncertain"][0]
    assert journal_summary(j)["uncertain_resolved_by_retry"] == s["uncertain"]


def test_failed_read_is_recorded_not_dangling(tmp_path):
    j = tmp_path / "access.jsonl"
    gate = LabelGateV4("semi", "smoke", "r1", "M6", unseal=_cred(), log_path=j)
    with pytest.raises(Exception):
        gate.read("eval", lambda: _lab([1, 1]), expected_ids=np.array([1, 1]), kind="truth", block=0)
    assert [json.loads(x)["event"] for x in j.read_text().splitlines()] == ["intent", "read_failed"]
    assert journal_summary(j)["uncertain"] == []


def test_v3_late_first_access_is_corrected():
    """V3 把 first_access_utc 写在评价末尾（hsF01 晚 245 秒）；V4 首读取取最早成功事件。"""
    t0 = dt.datetime(2026, 12, 21, 13, 52, 58, tzinfo=dt.timezone.utc)
    rows = [{"event": "intent", "intent_id": "i1", "time": t0.isoformat()},
            {"event": "read_ok", "intent_id": "i1", "time": t0.isoformat()},
            {"event": "complete", "what": "evaluation", "time": (t0 + dt.timedelta(seconds=245)).isoformat()}]
    s = journal_summary(rows)
    assert s["first_success_utc"] == t0.isoformat()
    assert (dt.datetime.fromisoformat(s["completed_utc"]) - dt.datetime.fromisoformat(s["first_success_utc"])).total_seconds() == 245


# ---------------------------------------------------------------- 2. *_dr 与 *_truth
V3_FIXTURE = pd.DataFrame([
    {"unit": "budget_q20", "method": "D1-Implicit", "value_dr": 0.1505260, "value_truth": 0.1590830},
    {"unit": "budget_q20", "method": "D1-StopGrad", "value_dr": 0.1510516, "value_truth": 0.1590567},
    {"unit": "primary_q30", "method": "D1-Implicit", "value_dr": 0.1681000, "value_truth": 0.1678400},
    {"unit": "primary_q30", "method": "D1-StopGrad", "value_dr": 0.1682939, "value_truth": 0.1678829},
])


def test_contrast_columns_are_split_and_sign_conflict_flagged():
    t = MT.contrast_table(V3_FIXTURE, [("D1-Implicit", "D1-StopGrad")])
    assert {"diff_dr_per_1000", "diff_truth_per_1000", "sign_conflict"} <= set(t.columns)
    r = t.set_index("unit").loc["budget_q20"]
    assert r["diff_dr_per_1000"] == pytest.approx(-0.5256, abs=1e-3)
    assert r["diff_truth_per_1000"] == pytest.approx(0.0263, abs=1e-3)
    assert bool(r["sign_conflict"])


def test_truth_negative_results_caught_without_bootstrap():
    t = MT.contrast_table(V3_FIXTURE, [("D1-Implicit", "D1-StopGrad")])
    neg = MT.negative_results(t)
    assert any(n["unit"] == "primary_q30" and n["diff_truth_per_1000"] == pytest.approx(-0.0429, abs=1e-3) for n in neg)


def test_ambiguous_difference_column_rejected():
    bad = pd.DataFrame({"unit": ["u"], "D1_minus_StopGrad_per_1000": [0.1]})
    with pytest.raises(AcceptanceError, match="_dr"):
        MT.require_explicit_columns(bad)


# ---------------------------------------------------------------- 3. 付费臂与触达
@pytest.mark.parametrize("acts,cat", [([0, 0, 0], "ZERO_PAID"), ([0, 2, 2], "SINGLE_PAID_ARM"), ([1, 2, 0], "MULTI_PAID")])
def test_paid_arm_category(acts, cat):
    u = MT.paid_arm_usage(np.array(acts), 3)
    assert u["category"] == cat and u["n_paid_arms_used"] == {"ZERO_PAID": 0, "SINGLE_PAID_ARM": 1, "MULTI_PAID": 2}[cat]


def test_reach_layers_zero_hard_reach_with_positive_soft_probability():
    """两臂等成本：所有人付费得分低于 A0，但温度下软发信概率 0.3 —— 硬名单可以零触达。"""
    n = 1000
    s = np.zeros((n, 2))
    s[:, 1] = np.log(0.3 / 0.7)                                          # softmax(T=1) 的发信概率恰为 0.3
    C = np.tile([0, 5], (n, 1))
    r = MT.reach_layers(s, C, np.ones_like(C, bool), B=int(5 * n * 0.5), row_id=np.arange(n), T=1.0)
    assert r["soft_send_prob"] == pytest.approx(0.3, abs=1e-12)
    assert r["max_paid_relative_score"] < 0
    for layer in ("native", "repair_only", "final"):
        assert r[layer]["sends"] == 0 and r[layer]["category"] == "ZERO_PAID"


def test_reach_layers_differ_when_native_overspends():
    rng = np.random.default_rng(0)
    s = np.c_[np.zeros(500), rng.normal(1, 0.3, 500), rng.normal(0.8, 0.3, 500)]
    C = np.tile([0, 12, 6], (500, 1))
    B = int(12 * 500 * 0.3)
    r = MT.reach_layers(s, C, np.ones_like(C, bool), B=B, row_id=np.arange(500), T=1.0)
    assert r["native"]["spend"] > B >= r["repair_only"]["spend"] and r["final"]["spend"] <= B
    assert r["final"]["category"] in ("SINGLE_PAID_ARM", "MULTI_PAID")
