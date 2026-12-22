"""M8 性能工作进程（纯合成夹具，SYNTHETIC_DO_NOT_REPORT）。

python -m src.v4.bench_worker --kind cold|warm --path full_recompute|score_reuse|v3_hard --fixture F.npz --k K --seed S
    --qs 30[,..] --warmup W --out out.json [--chunk 100000]

分别计：加载、推理、求解、序列化、事务（新建 SQLite 写入付费名单并提交）与端到端。
cold：一次完整重算（加载 → 推理 → 求解 → 序列化 → 事务）。warm：预热 W 次后对 qs 中每个预算各计时一次；
score_reuse 只在首次推理并写入分数缓存，此后命中缓存只重算名单；v3_hard 用缓存分数调用 V3 硬分配（不含 V4 整数复算）。
预热与计时重复不复用最终名单。另核：分块打分与整批同分、同名单（分块不重置约束）。
"""
from __future__ import annotations

import argparse
import json
import resource
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from src.v3 import allocation as AL3
from src.v4 import replay_fixtures as F
from src.v4.ledger import allocate, array_sha, list_hash, score, score_key


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def txn(ids: np.ndarray, acts: np.ndarray, cost: np.ndarray) -> float:
    t = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        con = sqlite3.connect(str(Path(d) / "b.sqlite"), isolation_level=None)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        con.execute("CREATE TABLE commitments (user_id INTEGER PRIMARY KEY, action INTEGER NOT NULL, cost INTEGER NOT NULL)")
        paid = acts > 0
        con.execute("BEGIN IMMEDIATE")
        con.executemany("INSERT INTO commitments VALUES (?,?,?)", zip(ids[paid].tolist(), acts[paid].tolist(), cost[paid].tolist()))
        con.execute("COMMIT")
        con.close()
    return time.perf_counter() - t


def one(path: str, X, C, M, ids, m, q: int, cache: dict, *, k: int) -> dict:
    ph: dict[str, float] = {}
    t0 = time.perf_counter()
    key = score_key(m, X, ids, f"actions-k{k}") if path != "full_recompute" else None
    t = time.perf_counter()
    if path == "full_recompute" or key not in cache:
        s = score(X, m)
        if path != "full_recompute":
            cache[key] = s
        hit = False
    else:
        s = cache[key]
        hit = True
    ph["infer"] = time.perf_counter() - t
    B = F.cap_for(C, M, q)
    t = time.perf_counter()
    if path == "v3_hard":
        r = AL3.allocate(s, C, M, B, ids)
        acts = np.asarray(r.actions, dtype=np.int64)
    else:
        acts = np.asarray(allocate(s, C, M, B, ids)["actions"], dtype=np.int64)
    ph["solve"] = time.perf_counter() - t
    t = time.perf_counter()
    cost = C[np.arange(ids.size), acts]
    blob = np.stack([ids, acts, cost], 1).astype(np.int64).tobytes()
    lh = list_hash(ids, acts) if ids.size <= 200_000 else array_sha(np.stack([ids, acts], 1))
    ph["serialize"] = time.perf_counter() - t
    ph["txn"] = txn(ids, acts, cost)
    ph["e2e"] = time.perf_counter() - t0
    spend = int(cost.sum())
    return {"q": q, "budget": B, "spend": spend, "over": spend > B, "list_hash": lh, "bytes": len(blob), "cache_hit": hit,
            "paid": int((acts > 0).sum()), **{f"{k_}_s": v for k_, v in ph.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("cold", "warm"), required=True)
    ap.add_argument("--path", choices=("full_recompute", "score_reuse", "v3_hard"), default="full_recompute")
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--qs", required=True)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args()
    t0 = time.perf_counter()
    z = np.load(ns.fixture)
    ids, X, C, M = z["ids"], z["X"], z["C"], z["M"]
    m = F.model(ns.seed, ns.k)
    load_s = time.perf_counter() - t0
    qs = [int(x) for x in ns.qs.split(",")]
    cache: dict = {}
    out: dict = {"kind": ns.kind, "path": ns.path, "k": ns.k, "n": int(ids.size), "load_s": load_s, "model_sha": m.sha,
                 "fixture_sha": array_sha(X), "runs": []}
    if ns.kind == "cold":
        r = one("full_recompute", X, C, M, ids, m, qs[0], cache, k=ns.k)
        r["load_s"] = load_s
        r["e2e_s"] += load_s
        out["runs"].append(r)
        out["score_sha"] = array_sha(score(X, m)) if ids.size <= 200_000 else None
    else:
        for i in range(ns.warmup):
            one(ns.path, X, C, M, ids, m, qs[i % len(qs)], cache, k=ns.k)
        for q in qs:
            out["runs"].append(one(ns.path, X, C, M, ids, m, q, cache, k=ns.k))
        s_full = score(X, m)
        out["score_sha"] = array_sha(s_full)
        if ns.chunk:
            parts = [score(X[i:i + ns.chunk], m) for i in range(0, ids.size, ns.chunk)]
            s_ch = np.concatenate(parts)
            B = F.cap_for(C, M, qs[0])
            a1 = allocate(s_full, C, M, B, ids)["actions"]
            a2 = allocate(s_ch, C, M, B, ids)["actions"]
            out["chunked"] = {"chunk": ns.chunk, "scores_equal": bool(np.array_equal(s_full, s_ch)),
                              "max_abs_diff": float(np.abs(s_full - s_ch).max()), "same_list": bool(np.array_equal(a1, a2)),
                              "budget_shared": True}
    out["peak_rss_mb"] = peak_rss_mb()
    out["wall_s"] = time.perf_counter() - t0
    Path(ns.out).write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
