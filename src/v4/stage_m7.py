"""V4 M7 · 本地动态预算决策（纯合成候选，SYNTHETIC_DO_NOT_REPORT）。

场景：同一模型 30%→10%→40%、价格翻转、缓存失效、资格改变、重复请求、并发争用（独立进程）、乱序、超时与预案、
写事务中崩溃（独立进程）、100/72/80/60 缩额、硬违规拦截、零触达、撤销。全局审计：重复扣费、重复承诺与新增超支均为零。
产物：ledger_tests.json、request_log.jsonl（不含 ID 与逐行名单）、replay_summary.csv。
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v3.run import StageResult, atomic_write_json
from src.v4 import replay_fixtures as F
from src.v4.ledger import Ledger, Model, canon
from src.v4.run import REPO_ROOT, RunContext

LOG_KEYS = ("request_id", "op", "campaign", "version", "status", "reason", "list_hash", "spend", "used", "remaining", "arms",
            "score_cache", "list_cache", "replayed", "gap")


def biased(m: Model, bias: list[float], version: str) -> Model:
    b = list(m.biases)
    b[-1] = b[-1] + np.asarray(bias, dtype=np.float64)
    return replace(m, version=version, biases=tuple(b))


class Driver:
    def __init__(self, work: Path):
        self.work = work
        self.db = work / "ledger.sqlite"
        self.log = work / "request_log.jsonl"
        self.L = Ledger(self.db)
        self.summary: list[dict[str, Any]] = []
        self.n = 0

    def h(self, scenario: str, req: dict[str, Any]) -> dict[str, Any]:
        rec = self.L.handle(json.loads(canon(req)))
        self._note(scenario, rec)
        return rec

    def _note(self, scenario: str, rec: dict[str, Any]) -> None:
        with open(self.log, "a") as f:
            f.write(canon({"scenario": scenario, **{k: rec.get(k) for k in LOG_KEYS}}) + "\n")
        t = rec.get("timing_s", {})
        self.summary.append({"scenario": scenario, "op": rec.get("op"), "version": rec.get("version"), "status": rec.get("status"),
                             "cap": rec.get("cap"), "spend": rec.get("spend"), "remaining": rec.get("remaining_after", rec.get("remaining")),
                             "list_hash": (rec.get("list_hash") or "")[:12], "score_cache": rec.get("score_cache"),
                             "list_cache": rec.get("list_cache"), "replayed": bool(rec.get("replayed")),
                             **{f"t_{k}": v for k, v in t.items()}})

    def cli(self, scenario: str, req: dict[str, Any], name: str, *, env: dict[str, str] | None = None,
            wait: bool = True) -> Any:
        self.n += 1
        rp = self.work / "req" / f"{self.n:03d}_{name}.json"
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(canon(req))
        out = self.work / "out" / f"{self.n:03d}_{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen([sys.executable, "-B", str(REPO_ROOT / "scripts" / "v4_replay.py"), "--request", str(rp), "--db",
                              str(self.db), "--output", str(out), "--log", str(self.work / "cli_log.jsonl")], cwd=REPO_ROOT,
                             env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if not wait:
            return p, out
        return self.finish(scenario, p, out)

    def finish(self, scenario: str, p: Any, out: Path) -> dict[str, Any]:
        p.communicate(timeout=300)
        rec = json.loads(out.read_text()) if out.is_file() else None
        if rec:
            self._note(scenario, rec)
        return {"rc": p.returncode, "receipt": rec}


def common(m: Model, cv: str, **kw: Any) -> dict[str, Any]:
    return {"cost_version": cv, "model_version": m.version, **kw}


def run_scenarios(work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    for f in ("ledger.sqlite", "ledger.sqlite-wal", "ledger.sqlite-shm", "request_log.jsonl", "cli_log.jsonl"):
        (work / f).unlink(missing_ok=True)
    d = Driver(work)
    L = d.L
    res: dict[str, dict[str, Any]] = {}
    m5 = F.model(11, 5)
    L.register_model(m5)
    av5 = "actions-k5"

    # 1 同一模型 30% → 10% → 40%（同批，换预算只重算名单）
    b = F.batch(1, 400, 5)
    caps = {q: F.cap_for(b["C"], b["M"], q) for q in (30, 10, 40)}
    d.h("budget_switch", F.request("open", "bs-open", "bs", 1, cap=caps[30], action_version=av5,
                                   **common(m5, "c1")))
    rs = []
    for v, q in enumerate((30, 10, 40), start=1):
        rs.append(d.h("budget_switch", F.request("plan", f"bs-p{q}", "bs", v, b, cap=caps[q], action_version=av5, batch="b1",
                                                 **common(m5, "c1"))))
    again = d.h("budget_switch", F.request("plan", "bs-p40-again", "bs", 3, b, cap=caps[40], action_version=av5, batch="b1",
                                           **common(m5, "c1")))
    res["budget_switch_30_10_40"] = {
        "pass": [r["status"] for r in rs] == ["PLANNED"] * 3 and [r["score_cache"] for r in rs] == ["miss", "hit", "hit"]
        and [r["list_cache"] for r in rs] == ["miss"] * 3 and all(r["spend"] <= c for r, c in zip(rs, caps.values()))
        and len({r["list_hash"] for r in rs}) == 3 and again["list_cache"] == "hit" and again["list_hash"] == rs[2]["list_hash"],
        "caps": caps, "spend": [r["spend"] for r in rs], "score_cache": [r["score_cache"] for r in rs],
        "list_cache": [r["list_cache"] for r in rs], "repeat_40": again["list_cache"], "model_sha": m5.sha[:16]}

    # 2 价格翻转：重新校验并求解；旧成本版本不得发布
    b2 = F.batch(2, 300, 5)
    cap = F.cap_for(b2["C"], b2["M"], 30)
    d.h("price_flip", F.request("open", "pf-open", "pf", 1, cap=cap, action_version=av5, **common(m5, "c1")))
    p1 = d.h("price_flip", F.request("plan", "pf-p1", "pf", 1, b2, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    flip = dict(b2)
    flip["C"] = b2["C"][:, [0, 4, 3, 2, 1]]
    p2 = d.h("price_flip", F.request("plan", "pf-p2", "pf", 2, flip, cap=cap, action_version=av5, batch="b", **common(m5, "c2")))
    c_old = d.h("price_flip", F.request("commit", "pf-c1", "pf", 1, draft_id="pf-p1", list_hash=p1["list_hash"]))
    old_cost = d.h("price_flip", F.request("plan", "pf-p3", "pf", 3, b2, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    mism = d.h("price_flip", F.request("plan", "pf-p4", "pf", 3, b2, cap=cap, action_version=av5, batch="b", **common(m5, "c2")))
    c_new = d.h("price_flip", F.request("commit", "pf-c2", "pf", 2, draft_id="pf-p2", list_hash=p2["list_hash"]))
    res["price_flip"] = {"pass": p2["score_cache"] == "hit" and p2["list_cache"] == "miss" and p2["list_hash"] != p1["list_hash"]
                         and c_old["status"] in ("STALE", "STALE_COST") and old_cost["status"] == "STALE_COST"
                         and mism["status"] == "COST_MISMATCH" and c_new["status"] == "COMMITTED",
                         "statuses": [p1["status"], p2["status"], c_old["status"], old_cost["status"], mism["status"], c_new["status"]]}

    # 3 缓存失效：特征内容、行顺序（名单按 ID 不变）
    b3 = F.batch(3, 300, 5)
    cap = F.cap_for(b3["C"], b3["M"], 22)
    d.h("cache", F.request("open", "ci-open", "ci", 1, cap=cap, action_version=av5, **common(m5, "c1")))
    a = d.h("cache", F.request("plan", "ci-a", "ci", 1, b3, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    a2 = d.h("cache", F.request("plan", "ci-a2", "ci", 1, b3, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    bx = {k: v.copy() for k, v in b3.items()}
    bx["X"][7, 3] += 0.5
    x = d.h("cache", F.request("plan", "ci-x", "ci", 1, bx, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    perm = np.random.default_rng(9).permutation(300)
    bp = {k: v[perm] for k, v in b3.items()}
    pr = d.h("cache", F.request("plan", "ci-p", "ci", 1, bp, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    res["cache_invalidation"] = {"pass": a["score_cache"] == "miss" and a2["score_cache"] == "hit" and a2["list_cache"] == "hit"
                                 and x["score_cache"] == "miss" and pr["score_cache"] == "miss" and pr["list_hash"] == a["list_hash"],
                                 "same_input": [a2["score_cache"], a2["list_cache"]], "feature_change": x["score_cache"],
                                 "row_order": pr["score_cache"], "row_order_same_list": pr["list_hash"] == a["list_hash"]}

    # 4 资格改变 + 5 重复请求
    b4 = F.batch(4, 200, 5)
    cap = F.cap_for(b4["C"], b4["M"], 30)
    d.h("eligibility", F.request("open", "el-open", "el", 1, cap=cap, action_version=av5, **common(m5, "c1")))
    pe = d.h("eligibility", F.request("plan", "el-p", "el", 1, b4, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    rows = json.loads(L.con.execute("SELECT rows FROM drafts WHERE draft_id='el-p'").fetchone()[0])
    elig = {str(int(i)): [j for j in range(5) if b4["M"][n, j]] for n, i in enumerate(b4["ids"])}
    changed = json.loads(json.dumps(elig))
    u, act, _ = rows[0]
    changed[str(u)] = [j for j in changed[str(u)] if j != act]
    bad = d.h("eligibility", F.request("commit", "el-c-bad", "el", 1, draft_id="el-p", list_hash=pe["list_hash"], eligibility_now=changed))
    used_after_bad = L.committed("el")[0]
    creq = F.request("commit", "el-c", "el", 1, draft_id="el-p", list_hash=pe["list_hash"], eligibility_now=elig)
    ok = d.h("eligibility", creq)
    res["eligibility_change"] = {"pass": bad["status"] == "ELIGIBILITY_CHANGED" and used_after_bad == 0 and ok["status"] == "COMMITTED",
                                 "statuses": [bad["status"], ok["status"]]}
    dup = d.h("duplicate", creq)
    conf = d.h("duplicate", {**creq, "list_hash": "0" * 64})
    used_el = L.committed("el")[0]
    res["duplicate_request"] = {"pass": dup.get("replayed") is True and dup["status"] == "COMMITTED" and dup["list_hash"] == ok["list_hash"]
                                and conf["status"] == "CONFLICT" and used_el == ok["spend"],
                                "replayed": dup.get("replayed"), "conflict": conf["status"], "used": used_el, "spend": ok["spend"]}

    # 6 并发争用（独立进程）：余额 10，两笔各 7 同时提交最多一笔成功
    pos2 = biased(F.model(21, 2), [0.0, 50.0], "syn-pos-k2")
    L.register_model(pos2)
    rounds = []
    for r in range(3):
        cid = f"cc{r}"
        one = lambda uid: {"ids": np.array([uid]), "X": np.zeros((1, F.D_FEATS)), "C": np.array([[0, 7]]),  # noqa: E731
                           "M": np.ones((1, 2), dtype=bool)}
        d.h("concurrency", F.request("open", f"{cid}-open", cid, 1, cap=10, action_version="actions-k2",
                                     **common(pos2, "c1")))
        drafts = [d.h("concurrency", F.request("plan", f"{cid}-p{u}", cid, 1, one(u), cap=10, action_version="actions-k2",
                                               batch=f"b{u}", **common(pos2, "c1"))) for u in (1000, 1001)]
        L.con.execute("PRAGMA wal_checkpoint(FULL)")
        procs = [d.cli("concurrency", F.request("commit", f"{cid}-c{u}", cid, 1, draft_id=f"{cid}-p{u}", list_hash=dr["list_hash"]),
                       f"{cid}_c{u}", wait=False) for u, dr in zip((1000, 1001), drafts)]
        outs = [d.finish("concurrency", p, o) for p, o in procs]
        st = sorted(o["receipt"]["status"] for o in outs)
        rounds.append({"spend": [dr["spend"] for dr in drafts], "statuses": st, "used": L.committed(cid)[0],
                       "rc": [o["rc"] for o in outs]})
    res["concurrency_10_7_7"] = {"pass": all(r["statuses"] == ["COMMITTED", "INSUFFICIENT_BALANCE"] and r["used"] == 7
                                             and r["spend"] == [7, 7] for r in rounds), "rounds": rounds}

    # 7 乱序：旧版本迟到拒绝
    late = d.h("out_of_order", F.request("plan", "bs-late", "bs", 2, b, cap=caps[10], action_version=av5, batch="b1", **common(m5, "c1")))
    res["out_of_order"] = {"pass": late["status"] == "STALE", "status": late["status"]}

    # 8 超时：无预案暂停；预案版本不一致暂停；已授权且版本一致时重新校验 B4 预案，候选与回退分开报告
    b8 = F.batch(8, 300, 5)
    cap = F.cap_for(b8["C"], b8["M"], 22)
    b4m = F.model(404, 5, version="syn-b4-fallback")
    L.register_model(b4m)
    d.h("timeout", F.request("open", "to-open", "to", 1, cap=cap, action_version=av5, **common(m5, "c1")))
    t1 = d.h("timeout", F.request("plan", "to-1", "to", 1, b8, cap=cap, action_version=av5, batch="b", timeout_s=0.0, **common(m5, "c1")))
    t2 = d.h("timeout", F.request("plan", "to-2", "to", 1, b8, cap=cap, action_version=av5, batch="b", timeout_s=0.0,
                                  fallback={"authorized": True, "version": 0, "model_version": b4m.version}, **common(m5, "c1")))
    t3 = d.h("timeout", F.request("plan", "to-3", "to", 1, b8, cap=cap, action_version=av5, batch="b", timeout_s=0.0,
                                  fallback={"authorized": True, "version": 1, "model_version": b4m.version}, **common(m5, "c1")))
    res["timeout_fallback"] = {"pass": t1["status"] == "PAUSED" and t2["status"] == "PAUSED" and t3["status"] == "FALLBACK"
                               and t3["candidate"]["status"] == "TIMEOUT" and t3["fallback"]["verified"] and t3["spend"] <= cap,
                               "statuses": [t1["status"], t2["status"], t3["status"]], "candidate": t3.get("candidate"),
                               "fallback": t3.get("fallback")}

    # 9 写事务中崩溃（独立进程）：回滚、可恢复、只入账一次
    b9 = F.batch(9, 200, 5)
    cap = F.cap_for(b9["C"], b9["M"], 30)
    d.h("crash", F.request("open", "cr-open", "cr", 1, cap=cap, action_version=av5, **common(m5, "c1")))
    p9 = d.h("crash", F.request("plan", "cr-p", "cr", 1, b9, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    L.con.execute("PRAGMA wal_checkpoint(FULL)")
    creq9 = F.request("commit", "cr-c", "cr", 1, draft_id="cr-p", list_hash=p9["list_hash"])
    crash = d.cli("crash", creq9, "cr_crash", env={"UPLIFT_V4_INJECT_LEDGER_CRASH": "crash_mid_commit"})
    after = L.con.execute("SELECT COUNT(*) FROM commitments WHERE campaign='cr'").fetchone()[0]
    st9 = L.con.execute("SELECT status FROM drafts WHERE draft_id='cr-p'").fetchone()[0]
    integ = L.con.execute("PRAGMA integrity_check").fetchone()[0]
    redo = d.cli("crash", creq9, "cr_redo")
    redo2 = d.cli("crash", creq9, "cr_redo2")
    res["crash_recovery"] = {"pass": crash["rc"] == 17 and crash["receipt"] is None and after == 0 and st9 == "draft" and integ == "ok"
                             and redo["receipt"]["status"] == "COMMITTED" and redo2["receipt"].get("replayed") is True
                             and L.committed("cr")[0] == p9["spend"],
                             "crash_rc": crash["rc"], "rows_after_crash": after, "draft_after_crash": st9, "integrity": integ,
                             "redo": redo["receipt"]["status"], "redo_again_replayed": redo2["receipt"].get("replayed")}

    # 10 100 点已承诺 72；降至 80 只可再用 8；降至 60 冻结并报缺口 12；余额为零只允许 A0
    old = {"ids": np.arange(5000, 5009), "X": np.zeros((9, F.D_FEATS)), "C": np.tile([0, 8], (9, 1)), "M": np.ones((9, 2), bool)}
    d.h("cap_shrink", F.request("open", "cs-open", "cs", 1, cap=100, action_version="actions-k2", **common(pos2, "c1")))
    pa = d.h("cap_shrink", F.request("plan", "cs-pa", "cs", 1, old, cap=100, action_version="actions-k2", batch="A", **common(pos2, "c1")))
    ca = d.h("cap_shrink", F.request("commit", "cs-ca", "cs", 1, draft_id="cs-pa", list_hash=pa["list_hash"]))
    new = {"ids": np.arange(5000, 5019), "X": np.zeros((19, F.D_FEATS)),
           "C": np.vstack([np.tile([0, 8], (9, 1)), np.tile([0, 3], (10, 1))]), "M": np.ones((19, 2), bool)}
    pb = d.h("cap_shrink", F.request("plan", "cs-pb", "cs", 2, new, cap=80, action_version="actions-k2", batch="B", **common(pos2, "c2")))
    fz = d.h("cap_shrink", F.request("plan", "cs-pc", "cs", 3, new, cap=60, action_version="actions-k2", batch="B", **common(pos2, "c2")))
    z = d.h("cap_shrink", F.request("plan", "cs-pz", "cs", 4, new, cap=72, action_version="actions-k2", batch="B", **common(pos2, "c2")))
    res["cap_100_72_80_60"] = {"pass": ca["status"] == "COMMITTED" and ca["used"] == 72 and pb["remaining"] == 8 and pb["spend"] <= 8
                               and pb["skipped_committed"] == 9 and fz["status"] == "FROZEN" and fz["gap"] == 12
                               and z["spend"] == 0 and z["arms"].get("1", 0) == 0 and L.committed("cs")[0] == 72,
                               "committed": ca.get("used"), "remaining_at_80": pb["remaining"], "spend_at_80": pb["spend"],
                               "skipped_committed": pb["skipped_committed"], "at_60": fz["status"], "gap": fz.get("gap"),
                               "zero_balance_spend": z["spend"], "historic_repriced": L.committed("cs")[0] != 72}
    cancel_c = d.h("cancel", F.request("cancel", "cs-x", "cs", 4, draft_id="cs-pa"))

    # 11 硬违规拦截
    b11 = F.batch(11, 50, 5)
    d.h("violations", F.request("open", "hv-open", "hv", 1, cap=100, action_version=av5, **common(m5, "c1")))
    base = dict(cap=100, action_version=av5, batch="b", **common(m5, "c1"))
    neg = {k: v.copy() for k, v in b11.items()}
    neg["C"][3, 2] = -1
    dupb = {k: v.copy() for k, v in b11.items()}
    dupb["ids"][5] = dupb["ids"][4]
    big = {k: v.copy() for k, v in b11.items()}
    big["C"] = big["C"].astype(object)
    big["C"][0, 1] = 2 ** 62
    mis = {k: v.copy() for k, v in b11.items()}
    mis["C"][0, 1] += 1
    cases = {
        "negative_cost": F.request("plan", "hv-neg", "hv", 1, neg, **base),
        "duplicate_ids": F.request("plan", "hv-dup", "hv", 1, dupb, **base),
        "overflow_cost": F.request("plan", "hv-big", "hv", 1, big, **base),
        "overflow_cap": F.request("plan", "hv-cap", "hv", 2, b11, **{**base, "cap": 2 ** 60}),
        "unknown_action": F.request("plan", "hv-act", "hv", 1, b11, **{**base, "action_version": "actions-k7"}),
        "cost_mismatch": F.request("plan", "hv-mis", "hv", 1, mis, **base),
        "unknown_eligibility": {**F.request("plan", "hv-el", "hv", 1, b11, **base), "eligibility": None},
        "missing_request_id": {**F.request("plan", "", "hv", 1, b11, **base)},
    }
    okp = d.h("violations", F.request("plan", "hv-ok", "hv", 1, b11, **base))
    got = {k: d.h("violations", v)["status"] for k, v in cases.items()}
    expect = {"negative_cost": "REJECTED", "duplicate_ids": "REJECTED", "overflow_cost": "OVERFLOW", "overflow_cap": "OVERFLOW",
              "unknown_action": "UNKNOWN_ACTION", "cost_mismatch": "COST_MISMATCH", "unknown_eligibility": "UNKNOWN_ELIGIBILITY",
              "missing_request_id": "REJECTED"}
    res["hard_violations"] = {"pass": okp["status"] == "PLANNED" and got == expect and L.committed("hv")[0] == 0, "got": got}

    # 12 零触达告警（允许合理不发）
    neg5 = biased(m5, [0, -100, -100, -100, -100], "syn-neg-k5")
    L.register_model(neg5)
    b12 = F.batch(12, 100, 5)
    d.h("zero_reach", F.request("open", "zr-open", "zr", 1, cap=F.cap_for(b12["C"], b12["M"], 40), action_version=av5,
                                **common(neg5, "c1")))
    zr = d.h("zero_reach", F.request("plan", "zr-p", "zr", 1, b12, cap=F.cap_for(b12["C"], b12["M"], 40), action_version=av5,
                                     batch="b", **common(neg5, "c1")))
    w = zr.get("warnings") or [{}]
    res["zero_reach"] = {"pass": zr["status"] == "PLANNED" and zr["spend"] == 0 and w[0].get("code") == "ZERO_REACH"
                         and w[0]["max_paid_relative_score"] < 0, "warning": w[0]}

    # 13 撤销：只废弃未提交草案；已承诺不可撤销
    b13 = F.batch(13, 80, 5)
    cap = F.cap_for(b13["C"], b13["M"], 30)
    d.h("cancel", F.request("open", "cn-open", "cn", 1, cap=cap, action_version=av5, **common(m5, "c1")))
    pc = d.h("cancel", F.request("plan", "cn-p", "cn", 1, b13, cap=cap, action_version=av5, batch="b", **common(m5, "c1")))
    cc = d.h("cancel", F.request("cancel", "cn-x", "cn", 1, draft_id="cn-p"))
    cm = d.h("cancel", F.request("commit", "cn-c", "cn", 1, draft_id="cn-p", list_hash=pc["list_hash"]))
    res["cancel"] = {"pass": cc["status"] == "CANCELLED" and cm["status"] == "REJECTED" and cancel_c["status"] == "IRREVOCABLE"
                     and L.committed("cn")[0] == 0, "statuses": [cc["status"], cm["status"], cancel_c["status"]]}

    # 全局审计
    camps = [r[0] for r in L.con.execute("SELECT campaign FROM campaigns").fetchall()]
    aud = {c: L.audit(c) for c in camps}
    glob = {"duplicate_charges": sum(1 for c in camps for _ in [0] if not aud[c]["ledger_matches_log"]),
            "duplicate_commitments": sum(a["duplicate_commitments"] for a in aud.values()),
            "new_overspend": sum(a["new_overspend"] for a in aud.values()),
            "integrity": L.con.execute("PRAGMA integrity_check").fetchone()[0], "campaigns": len(camps),
            "requests": L.con.execute("SELECT COUNT(*) FROM requests").fetchone()[0]}
    res["global_audit"] = {"pass": glob["duplicate_charges"] == 0 and glob["duplicate_commitments"] == 0 and glob["new_overspend"] == 0
                           and glob["integrity"] == "ok", **glob}
    stats = dict(L.stats)
    L.close()
    return {"label": "SYNTHETIC_DO_NOT_REPORT", "scenarios": res, "cache_stats_in_process": stats,
            "all_pass": all(v["pass"] for v in res.values()), "summary": d.summary}


def run_m7(ctx: RunContext) -> StageResult:
    rd = ctx.run_dir
    t0 = time.perf_counter()
    work = rd / "ledger"
    out = run_scenarios(work)
    summary = out.pop("summary")
    p1 = rd / "ledger_tests.json"
    atomic_write_json(p1, out)
    p2 = rd / "replay_summary.csv"
    pd.DataFrame(summary).to_csv(p2, index=False)
    p3 = rd / "request_log.jsonl"
    lines = [json.loads(x) for x in (work / "request_log.jsonl").read_text().splitlines()]
    p3.write_text("".join(canon(x) + "\n" for x in lines))
    checks = [ctx.check(f"M7.{k}", k, {kk: vv for kk, vv in v.items() if kk != "pass"}, bool(v["pass"]), evidence=p1)
              for k, v in out["scenarios"].items()]
    has_ids = any(isinstance(x.get("ids"), list) for x in lines)
    checks.append(ctx.check("M7.no_row_export", "请求日志不含 ID 与逐行名单（只记状态、哈希、人数与金额）", {"lines": len(lines)},
                            not has_ids, t0=t0, evidence=p3))
    for f in ("ledger.sqlite-wal", "ledger.sqlite-shm"):
        (work / f).unlink(missing_ok=True)
    return StageResult(checks, [p1, p2, p3], summary=f"{len(out['scenarios'])} 个账本场景 {'全部通过' if out['all_pass'] else '有失败'}")
