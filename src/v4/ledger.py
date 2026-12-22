"""V4 M7 · 只在本地执行的动态预算决策：纯函数打分 / 分配 + SQLite 已承诺状态账本。

纯函数
- `score(batch, model)`：标准化 + 前馈网络（纯 NumPy，合成候选），返回 N×K 分数；
- `allocate(scores, costs, mask, budget, ids)`：调用 V4 统一分配器（V3 拉格朗日 + 独立整数复算），返回名单与求解界。

缓存
- 分数键 = 模型哈希、预处理哈希、特征内容、行顺序（ID 序列）与动作版本；
- 名单键 = 分数键 + 预算、成本表、掩码、求解器版本、承诺版本（已承诺状态的序号）。相同权重换预算只重算名单。

账本（SQLite，写事务 BEGIN IMMEDIATE）
- plan：只预览（存草案，不扣余额）；commit：写事务内重新校验版本、成本版本、资格、余额与名单哈希，唯一约束保护
  请求 ID 与「活动内用户」，承诺只入账一次；cancel：只废弃未提交草案；replan：新绝对上限减历史锁定费用，只处理未承诺用户，
  不重新定价历史动作；上限低于已承诺金额则冻结并报告缺口。
- 相同请求 ID 同内容返回原回执；同 ID 异内容冲突；旧版本迟到拒绝；异常回滚。
- 只把付费动作（动作 ≠ 0）记为承诺；A0 用户保持未承诺，可在后续批次重排。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.v4 import allocator as AL4

SCHEMA = "upliftopt-v4.0/ledger-1"
SOLVER_VERSION = "v3.allocation.lagrangian+v4.verify_list"
INT_LIMIT = 2 ** 53                      # 金额、上限与累计花费的安全整数范围


class LedgerReject(Exception):
    """可预期的拦截：返回带状态码的回执，不改账本。"""

    def __init__(self, status: str, reason: str):
        super().__init__(f"{status}: {reason}")
        self.status, self.reason = status, reason


def canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_default)


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


def sha(obj: Any) -> str:
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def array_sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- 合成候选（纯 NumPy 前馈网络）
@dataclass(frozen=True)
class Model:
    version: str
    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]
    mean: np.ndarray
    std: np.ndarray

    @property
    def k(self) -> int:
        return int(self.biases[-1].shape[0])

    @property
    def sha(self) -> str:
        return sha([array_sha(w) for w in self.weights] + [array_sha(b) for b in self.biases])

    @property
    def pre_sha(self) -> str:
        return sha([array_sha(self.mean), array_sha(self.std)])


def make_model(seed: int, d: int, k: int, hidden: tuple[int, ...] = (64, 32), version: str | None = None) -> Model:
    rng = np.random.default_rng(seed)
    dims = [d, *hidden, k]
    W = tuple(rng.normal(0, 1 / np.sqrt(a), size=(a, b)).astype(np.float64) for a, b in zip(dims[:-1], dims[1:]))
    B = tuple(rng.normal(0, 0.05, size=b).astype(np.float64) for b in dims[1:])
    return Model(version or f"syn-mlp-s{seed}-d{d}-k{k}", W, B, np.zeros(d), np.ones(d))


def score(batch: np.ndarray, model: Model) -> np.ndarray:
    """纯函数：同输入同输出；不读写任何状态。"""
    h = (np.asarray(batch, dtype=np.float64) - model.mean) / model.std
    for i, (w, b) in enumerate(zip(model.weights, model.biases)):
        h = h @ w + b
        if i < len(model.weights) - 1:
            h = np.maximum(h, 0.0)
    return h


def allocate(scores: np.ndarray, costs: np.ndarray, mask: np.ndarray, budget: int, ids: np.ndarray) -> dict[str, Any]:
    """纯函数：整批求解（预算与价格全批共享），返回名单与求解界。"""
    r = AL4.solve(np.asarray(scores, dtype=np.float64), np.asarray(costs, dtype=np.int64), np.asarray(mask, dtype=bool),
                  int(budget), np.asarray(ids, dtype=np.int64))
    return r


def score_key(model: Model, X: np.ndarray, ids: np.ndarray, action_version: str) -> str:
    return sha({"model": model.sha, "pre": model.pre_sha, "X": array_sha(np.asarray(X, dtype=np.float64)),
                "order": array_sha(np.asarray(ids, dtype=np.int64)), "actions": action_version})


def list_key(skey: str, budget: int, C: np.ndarray, M: np.ndarray, commit_version: int) -> str:
    return sha({"score": skey, "budget": int(budget), "C": array_sha(np.asarray(C, dtype=np.int64)),
                "M": array_sha(np.asarray(M, dtype=bool)), "solver": SOLVER_VERSION, "commit_version": int(commit_version)})


def list_hash(ids: np.ndarray, actions: np.ndarray) -> str:
    o = np.argsort(ids, kind="stable")
    return sha({"ids": np.asarray(ids)[o].tolist(), "actions": np.asarray(actions)[o].tolist()})


# ---------------------------------------------------------------- 账本
DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS models (version TEXT PRIMARY KEY, sha TEXT NOT NULL, blob BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS cost_versions (campaign TEXT NOT NULL, version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active','retired')), PRIMARY KEY (campaign, version));
CREATE TABLE IF NOT EXISTS cost_rows (campaign TEXT NOT NULL, version TEXT NOT NULL, user_id INTEGER NOT NULL, dig TEXT NOT NULL,
    PRIMARY KEY (campaign, version, user_id));
CREATE TABLE IF NOT EXISTS campaigns (campaign TEXT PRIMARY KEY, version INTEGER NOT NULL, cap INTEGER NOT NULL CHECK (cap >= 0),
    cost_version TEXT NOT NULL, model_version TEXT NOT NULL, action_version TEXT NOT NULL, commit_seq INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS requests (request_id TEXT PRIMARY KEY, content_sha TEXT NOT NULL, receipt TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS drafts (draft_id TEXT PRIMARY KEY, campaign TEXT NOT NULL, batch TEXT NOT NULL, version INTEGER NOT NULL,
    cost_version TEXT NOT NULL, list_hash TEXT NOT NULL, spend INTEGER NOT NULL, rows TEXT NOT NULL, rows_sha TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('draft','committed','cancelled')));
CREATE TABLE IF NOT EXISTS commit_log (draft_id TEXT PRIMARY KEY, campaign TEXT NOT NULL, cap INTEGER NOT NULL,
    used_before INTEGER NOT NULL, spend INTEGER NOT NULL, used_after INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS commitments (campaign TEXT NOT NULL, user_id INTEGER NOT NULL, action INTEGER NOT NULL CHECK (action > 0),
    cost INTEGER NOT NULL CHECK (cost >= 0), draft_id TEXT NOT NULL, version INTEGER NOT NULL, UNIQUE (campaign, user_id));
CREATE TABLE IF NOT EXISTS score_cache (key TEXT PRIMARY KEY, n INTEGER NOT NULL, k INTEGER NOT NULL, blob BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS list_cache (key TEXT PRIMARY KEY, actions BLOB NOT NULL, list_hash TEXT NOT NULL, bounds TEXT NOT NULL);
"""


def _model_blob(m: Model) -> bytes:
    import io
    buf = io.BytesIO()
    np.savez(buf, *m.weights, *m.biases, m.mean, m.std, n=np.array(len(m.weights)))
    return buf.getvalue()


def _model_from_blob(version: str, blob: bytes) -> Model:
    import io
    z = np.load(io.BytesIO(blob))
    n = int(z["n"])
    arr = [z[f"arr_{i}"] for i in range(2 * n + 2)]
    return Model(version, tuple(arr[:n]), tuple(arr[n:2 * n]), arr[2 * n], arr[2 * n + 1])


class Ledger:
    def __init__(self, path: Path | str, *, timeout: float = 30.0):
        self.path = Path(path)
        self.con = sqlite3.connect(str(self.path), timeout=timeout, isolation_level=None)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=FULL")
        self.con.executescript(DDL)
        self.con.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (SCHEMA,))
        self.stats = {"score_hit": 0, "score_miss": 0, "list_hit": 0, "list_miss": 0}

    def close(self) -> None:
        self.con.close()

    # ---------- 注册（模型、成本版本）
    def register_model(self, m: Model) -> None:
        row = self.con.execute("SELECT sha FROM models WHERE version=?", (m.version,)).fetchone()
        if row and row[0] != m.sha:
            raise LedgerReject("MODEL_CONFLICT", f"模型版本 {m.version} 已登记为不同权重")
        if not row:
            self.con.execute("INSERT INTO models VALUES (?,?,?)", (m.version, m.sha, _model_blob(m)))

    def model(self, version: str) -> Model:
        row = self.con.execute("SELECT sha, blob FROM models WHERE version=?", (version,)).fetchone()
        if not row:
            raise LedgerReject("UNKNOWN_MODEL", f"未登记模型 {version}")
        m = _model_from_blob(version, row[1])
        if m.sha != row[0]:
            raise LedgerReject("MODEL_CORRUPT", "模型权重与登记哈希不符")
        return m

    # ---------- 缓存
    def cached_scores(self, m: Model, X: np.ndarray, ids: np.ndarray, action_version: str) -> tuple[np.ndarray, str, bool]:
        key = score_key(m, X, ids, action_version)
        row = self.con.execute("SELECT n, k, blob FROM score_cache WHERE key=?", (key,)).fetchone()
        if row:
            self.stats["score_hit"] += 1
            return np.frombuffer(row[2], dtype=np.float64).reshape(row[0], row[1]).copy(), key, True
        self.stats["score_miss"] += 1
        s = score(X, m)
        self.con.execute("INSERT OR IGNORE INTO score_cache VALUES (?,?,?,?)", (key, s.shape[0], s.shape[1], s.tobytes()))
        return s, key, False

    # ---------- 请求
    def handle(self, req: dict[str, Any], *, inject: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        rid = str(req.get("request_id", ""))
        csha = sha({k: v for k, v in req.items() if k != "timing"})
        if not rid:
            return self._receipt(req, "REJECTED", reason="缺少请求 ID", t0=t0)
        old = self.con.execute("SELECT content_sha, receipt FROM requests WHERE request_id=?", (rid,)).fetchone()
        if old:
            if old[0] == csha:
                rec = json.loads(old[1])
                rec["replayed"] = True
                return rec
            return self._receipt(req, "CONFLICT", reason="同一请求 ID 内容不同", t0=t0, store=False)
        op = req.get("op")
        try:
            if op in ("plan", "replan"):
                rec = self._plan(req, t0)
            elif op == "commit":
                rec = self._commit(req, t0, inject=inject)
            elif op == "cancel":
                rec = self._cancel(req, t0)
            elif op == "open":
                rec = self._open(req, t0)
            else:
                raise LedgerReject("REJECTED", f"未知操作 {op}")
        except LedgerReject as e:
            rec = self._receipt(req, e.status, reason=e.reason, t0=t0)
        except sqlite3.IntegrityError as e:
            if self.con.in_transaction:
                self.con.execute("ROLLBACK")
            rec = self._receipt(req, "REJECTED", reason=f"唯一约束：{e}", t0=t0)
        except Exception:
            if self.con.in_transaction:
                self.con.execute("ROLLBACK")
            raise
        self._store(rid, csha, rec)
        return rec

    def _store(self, rid: str, csha: str, rec: dict[str, Any]) -> None:
        if rec.get("_nostore"):
            rec.pop("_nostore")
            return
        self.con.execute("INSERT OR IGNORE INTO requests VALUES (?,?,?)", (rid, csha, canon(rec)))

    def _receipt(self, req: dict[str, Any], status: str, *, reason: str = "", t0: float, store: bool = True,
                 **kw: Any) -> dict[str, Any]:
        rec = {"schema": SCHEMA, "request_id": req.get("request_id"), "op": req.get("op"), "campaign": req.get("campaign"),
               "batch": req.get("batch"), "version": req.get("version"), "status": status, "reason": reason, **kw}
        rec.setdefault("timing_s", {})["end_to_end"] = round(time.perf_counter() - t0, 6)
        if not store:
            rec["_nostore"] = True
        return rec

    def _campaign(self, cid: str) -> dict[str, Any] | None:
        row = self.con.execute("SELECT version, cap, cost_version, model_version, action_version, commit_seq FROM campaigns "
                               "WHERE campaign=?", (cid,)).fetchone()
        if not row:
            return None
        return dict(zip(("version", "cap", "cost_version", "model_version", "action_version", "commit_seq"), row))

    def committed(self, cid: str) -> tuple[int, set[int]]:
        rows = self.con.execute("SELECT user_id, cost FROM commitments WHERE campaign=?", (cid,)).fetchall()
        return int(sum(r[1] for r in rows)), {int(r[0]) for r in rows}

    def _open(self, req: dict[str, Any], t0: float) -> dict[str, Any]:
        cid = req["campaign"]
        if self._campaign(cid):
            raise LedgerReject("CONFLICT", "活动已存在")
        cap = _int(req.get("cap"), "cap")
        _arms(str(req.get("action_version")))
        self.model(req["model_version"])
        self.con.execute("BEGIN IMMEDIATE")
        self.con.execute("INSERT INTO campaigns VALUES (?,?,?,?,?,?,0)", (cid, int(req["version"]), cap, req["cost_version"],
                                                                          req["model_version"], req["action_version"]))
        self.con.execute("INSERT INTO cost_versions VALUES (?,?, 'active')", (cid, req["cost_version"]))
        self.con.execute("COMMIT")
        return self._receipt(req, "OPENED", t0=t0, cap=cap)

    def _inputs(self, req: dict[str, Any], camp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ids = np.asarray(req["ids"], dtype=np.int64)
        X = np.asarray(req["X"], dtype=np.float64)
        C = _costs(req)
        M = np.asarray(req.get("eligibility"), dtype=object)
        if ids.ndim != 1 or len(np.unique(ids)) != ids.size:
            raise LedgerReject("REJECTED", "候选 ID 重复或格式错误")
        if req.get("eligibility") is None or M.shape != C.shape or any(v is None for v in M.ravel()):
            raise LedgerReject("UNKNOWN_ELIGIBILITY", "资格缺失或与成本表形状不符")
        M = M.astype(bool)
        if X.shape[0] != ids.size or C.shape[0] != ids.size:
            raise LedgerReject("REJECTED", "候选、特征与成本行数不一致")
        k = C.shape[1]
        if req.get("action_version") != camp["action_version"] or k != _arms(camp["action_version"]):
            raise LedgerReject("UNKNOWN_ACTION", f"动作版本 {req.get('action_version')} 与活动 {camp['action_version']} 不符")
        if not M[:, 0].all():
            raise LedgerReject("REJECTED", "A0 必须对所有人可用")
        return ids, X, C, M

    def _plan(self, req: dict[str, Any], t0: float) -> dict[str, Any]:
        cid = req["campaign"]
        camp = self._campaign(cid)
        if not camp:
            raise LedgerReject("REJECTED", "活动未开启")
        v = int(req["version"])
        if v < camp["version"]:
            raise LedgerReject("STALE", f"请求版本 {v} 旧于活动版本 {camp['version']}（迟到）")
        tm: dict[str, float] = {}
        t = time.perf_counter()
        ids, X, C, M = self._inputs(req, camp)
        cap = _int(req.get("cap", camp["cap"]), "cap")
        cv = req["cost_version"]
        row = self.con.execute("SELECT status FROM cost_versions WHERE campaign=? AND version=?", (cid, cv)).fetchone()
        if row and row[0] == "retired":
            raise LedgerReject("STALE_COST", f"成本版本 {cv} 已退役，不得发布")
        if v == camp["version"] and (cap != camp["cap"] or cv != camp["cost_version"]):
            raise LedgerReject("CONFLICT", "改上限或价格须递增版本")
        if req.get("model_version") != camp["model_version"]:
            raise LedgerReject("REJECTED", "模型版本与活动不符（换模型须新活动）")
        m = self.model(req["model_version"])
        tm["load"] = time.perf_counter() - t
        self.con.execute("BEGIN IMMEDIATE")
        try:
            if v > camp["version"] or cv != camp["cost_version"]:
                if not row:
                    self.con.execute("UPDATE cost_versions SET status='retired' WHERE campaign=? AND status='active'", (cid,))
                    self.con.execute("INSERT INTO cost_versions VALUES (?,?, 'active')", (cid, cv))
                self.con.execute("UPDATE campaigns SET version=?, cap=?, cost_version=? WHERE campaign=?", (v, cap, cv, cid))
            bad = self._cost_rows(cid, cv, ids, C)
            if bad:
                raise LedgerReject("COST_MISMATCH", f"成本版本 {cv} 下 {bad} 人的价格与已登记不同（改价须新版本）")
            used, done = self.committed(cid)
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise
        camp = self._campaign(cid)
        open_rows = np.array([i not in done for i in ids.tolist()], dtype=bool)
        remaining = cap - used
        t = time.perf_counter()
        s, skey, s_hit = self.cached_scores(m, X, ids, camp["action_version"])
        tm["score"] = time.perf_counter() - t
        base = {"cap": cap, "used": used, "remaining": max(0, remaining), "skipped_committed": int((~open_rows).sum()),
                "score_key": skey, "score_cache": "hit" if s_hit else "miss"}
        if remaining < 0:
            return self._receipt(req, "FROZEN", reason=f"新上限 {cap} 低于已承诺 {used}：停止新增，缺口 {used - cap}",
                                 t0=t0, gap=used - cap, **base, timing_s=_r(tm))
        Mo = M.copy()
        Mo[~open_rows, 1:] = False
        if remaining == 0:
            Mo[:, 1:] = False
        lkey = list_key(skey, remaining, C, Mo, camp["commit_seq"])
        t = time.perf_counter()
        hit = self.con.execute("SELECT actions, list_hash, bounds FROM list_cache WHERE key=?", (lkey,)).fetchone()
        timed_out = False
        if hit:
            self.stats["list_hit"] += 1
            acts = np.frombuffer(hit[0], dtype=np.int64).copy()
            bounds = json.loads(hit[2])
        else:
            self.stats["list_miss"] += 1
            r = allocate(s, C, Mo, remaining, ids)
            acts = np.asarray(r["actions"], dtype=np.int64)
            bounds = {"lower": r["objective"], "upper": r["upper"], "claim": r["claim"], "solve_s": r["elapsed_s"]}
            timed_out = req.get("timeout_s") is not None and r["elapsed_s"] > float(req["timeout_s"])
            if not timed_out:
                self.con.execute("INSERT OR IGNORE INTO list_cache VALUES (?,?,?,?)",
                                 (lkey, acts.tobytes(), list_hash(ids, acts), canon(bounds)))
        tm["solve"] = time.perf_counter() - t
        fb = None
        if timed_out:
            fb = self._fallback(req, camp, X, C, Mo, remaining, ids)
            if fb is None:
                return self._receipt(req, "PAUSED", reason="求解超时且无已授权、版本一致的预案", t0=t0, **base,
                                     list_cache="miss", candidate={"status": "TIMEOUT", "solve_s": bounds["solve_s"]},
                                     timing_s=_r(tm))
            acts, bounds = fb["actions"], fb["bounds"]
        t = time.perf_counter()
        spend = AL4.verify_list(acts, C, Mo, remaining, ids, ids)
        cost = C[np.arange(ids.size), acts]
        lh = list_hash(ids, acts)
        rows = [[int(i), int(a), int(c)] for i, a, c in zip(ids, acts, cost) if a > 0]
        tm["serialize"] = time.perf_counter() - t
        t = time.perf_counter()
        self.con.execute("INSERT OR REPLACE INTO drafts VALUES (?,?,?,?,?,?,?,?,?, 'draft')",
                         (req["request_id"], cid, str(req.get("batch", "")), v, cv, lh, int(spend), canon(rows), sha(rows)))
        tm["txn"] = time.perf_counter() - t
        paid = acts > 0
        warn = []
        if not paid.any():
            rel = np.where(Mo[:, 1:], s[:, 1:] - s[:, :1], -np.inf)
            warn.append({"code": "ZERO_REACH", "max_paid_relative_score": float(rel.max()) if np.isfinite(rel).any() else None,
                         "a0_all": True, "note": "零触达：先查最高付费相对分与 A0；允许合理不发"})
        prev = self.con.execute("SELECT list_hash FROM drafts WHERE campaign=? AND batch=? AND draft_id<>? AND status='draft' "
                                "ORDER BY rowid DESC LIMIT 1", (cid, str(req.get("batch", "")), req["request_id"])).fetchone()
        change = None if not prev else ("unchanged" if prev[0] == lh else _why(req, camp))
        return self._receipt(req, "FALLBACK" if fb else "PLANNED", t0=t0, **base, list_cache="hit" if hit else "miss",
                             list_key=lkey, list_hash=lh, draft_id=req["request_id"], spend=int(spend),
                             remaining_after=int(remaining - spend), arms={str(j): int((acts == j).sum()) for j in range(C.shape[1])},
                             bounds=bounds, warnings=warn, change_reason=change,
                             candidate={"status": "TIMEOUT"} if fb else {"status": "OK"},
                             fallback=fb and {"model_version": fb["model_version"], "verified": True}, timing_s=_r(tm))

    def _cost_rows(self, cid: str, cv: str, ids: np.ndarray, C: np.ndarray) -> int:
        """同一成本版本内每人价格不可变：已登记者须一致，新用户登记。返回不一致人数。"""
        digs = [hashlib.blake2b(np.ascontiguousarray(C[i]).tobytes(), digest_size=16).hexdigest() for i in range(ids.size)]
        self.con.execute("CREATE TEMP TABLE IF NOT EXISTS _rows (user_id INTEGER PRIMARY KEY, dig TEXT NOT NULL)")
        self.con.execute("DELETE FROM _rows")
        self.con.executemany("INSERT INTO _rows VALUES (?,?)", zip(ids.tolist(), digs))
        bad = self.con.execute("SELECT COUNT(*) FROM _rows r JOIN cost_rows c ON c.campaign=? AND c.version=? "
                               "AND c.user_id=r.user_id WHERE c.dig<>r.dig", (cid, cv)).fetchone()[0]
        if not bad:
            self.con.execute("INSERT OR IGNORE INTO cost_rows SELECT ?, ?, user_id, dig FROM _rows", (cid, cv))
        return int(bad)

    def _fallback(self, req: dict[str, Any], camp: dict[str, Any], X, C, M, B, ids) -> dict[str, Any] | None:
        f = req.get("fallback") or {}
        if not f.get("authorized") or int(f.get("version", -1)) != camp["version"]:
            return None
        try:
            m = self.model(f["model_version"])
        except LedgerReject:
            return None
        s = score(X, m)
        r = allocate(s, C, M, B, ids)
        AL4.verify_list(r["actions"], C, M, B, ids, ids)                       # 重新校验 B4 预案
        return {"actions": np.asarray(r["actions"], dtype=np.int64), "model_version": m.version,
                "bounds": {"lower": r["objective"], "upper": r["upper"], "claim": r["claim"], "solve_s": r["elapsed_s"]}}

    def _commit(self, req: dict[str, Any], t0: float, *, inject: str | None) -> dict[str, Any]:
        cid, did = req["campaign"], req["draft_id"]
        tm: dict[str, float] = {}
        t = time.perf_counter()
        self.con.execute("BEGIN IMMEDIATE")
        try:
            camp = self._campaign(cid)
            d = self.con.execute("SELECT version, cost_version, list_hash, spend, rows, status, batch, rows_sha FROM drafts "
                                 "WHERE draft_id=? AND campaign=?", (did, cid)).fetchone()
            if not camp or not d:
                raise LedgerReject("REJECTED", "活动或草案不存在")
            dv, dcv, dlh, dspend, drows, dst, dbatch, drsha = d
            if dst != "draft":
                raise LedgerReject("REJECTED", f"草案状态为 {dst}，不能再提交")
            if int(req["version"]) != camp["version"] or dv != camp["version"]:
                raise LedgerReject("STALE", f"版本冲突：请求 {req['version']}、草案 {dv}、活动 {camp['version']}")
            if dcv != camp["cost_version"]:
                raise LedgerReject("STALE_COST", "草案的成本版本已退役，不得发布")
            if req.get("list_hash") != dlh:
                raise LedgerReject("HASH_MISMATCH", "名单哈希与草案不符")
            rows = json.loads(drows)
            if sha(rows) != drsha or sum(c for _, _, c in rows) != dspend:
                raise LedgerReject("REJECTED", "草案内容与登记哈希或花费不符")
            elig = req.get("eligibility_now")
            if elig is not None:
                E = {int(k): set(v) for k, v in elig.items()}
                bad = [u for u, a, _ in rows if u not in E or a not in E[u]]
                if bad:
                    raise LedgerReject("ELIGIBILITY_CHANGED", f"{len(bad)} 人的动作已不再合格")
            used, _ = self.committed(cid)
            if dspend > camp["cap"] - used:
                raise LedgerReject("INSUFFICIENT_BALANCE", f"余额 {camp['cap'] - used} < 草案花费 {dspend}")
            for n, (u, a, c) in enumerate(rows):
                self.con.execute("INSERT INTO commitments VALUES (?,?,?,?,?,?)", (cid, u, a, c, did, dv))
                if inject == "crash_mid_commit" and n == len(rows) // 2:
                    os._exit(17)                                             # 模拟进程在写事务中崩溃
            self.con.execute("UPDATE drafts SET status='committed' WHERE draft_id=?", (did,))
            self.con.execute("UPDATE campaigns SET commit_seq = commit_seq + 1 WHERE campaign=?", (cid,))
            used2, _ = self.committed(cid)
            if used2 > camp["cap"] or used2 != used + dspend:
                raise LedgerReject("OVERSPEND", "提交后超支或入账不一致（拒绝并回滚）")
            self.con.execute("INSERT INTO commit_log VALUES (?,?,?,?,?,?)", (did, cid, camp["cap"], used, dspend, used2))
            self._store(req["request_id"], sha({k: v for k, v in req.items() if k != "timing"}),
                        rec := self._receipt(req, "COMMITTED", t0=t0, draft_id=did, list_hash=dlh, spend=int(dspend),
                                             used=used2, remaining=camp["cap"] - used2, batch=dbatch,
                                             arms=_arm_counts(rows)))
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise
        tm["txn"] = time.perf_counter() - t
        rec["timing_s"] = {**_r(tm), "end_to_end": rec["timing_s"]["end_to_end"]}
        rec["_nostore"] = True                                               # 已在事务内入库
        return rec

    def _cancel(self, req: dict[str, Any], t0: float) -> dict[str, Any]:
        self.con.execute("BEGIN IMMEDIATE")
        try:
            d = self.con.execute("SELECT status FROM drafts WHERE draft_id=? AND campaign=?",
                                 (req["draft_id"], req["campaign"])).fetchone()
            if not d:
                raise LedgerReject("REJECTED", "草案不存在")
            if d[0] == "committed":
                raise LedgerReject("IRREVOCABLE", "已承诺动作不可撤销")
            self.con.execute("UPDATE drafts SET status='cancelled' WHERE draft_id=?", (req["draft_id"],))
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise
        return self._receipt(req, "CANCELLED", t0=t0, draft_id=req["draft_id"])

    # ---------- 审计
    def audit(self, cid: str) -> dict[str, Any]:
        camp = self._campaign(cid)
        used, users = self.committed(cid)
        n = self.con.execute("SELECT COUNT(*), COUNT(DISTINCT user_id) FROM commitments WHERE campaign=?", (cid,)).fetchone()
        drafts = self.con.execute("SELECT status, COUNT(*) FROM drafts WHERE campaign=? GROUP BY status", (cid,)).fetchall()
        log = self.con.execute("SELECT COUNT(*), COALESCE(SUM(spend),0), COALESCE(SUM(used_after > cap),0) FROM commit_log "
                               "WHERE campaign=?", (cid,)).fetchone()
        return {"campaign": cid, "cap": camp and camp["cap"], "version": camp and camp["version"], "used": used,
                "commits": log[0], "ledger_matches_log": int(log[1]) == used, "new_overspend": int(log[2]),
                "gap_vs_current_cap": max(0, used - camp["cap"]) if camp else 0,
                "commit_rows": n[0], "distinct_users": n[1], "duplicate_commitments": n[0] - n[1], "drafts": dict(drafts)}


def _arm_counts(rows: list[list[int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, a, _ in rows:
        out[str(a)] = out.get(str(a), 0) + 1
    return out


def _why(req: dict[str, Any], camp: dict[str, Any]) -> str:
    return f"版本 {camp['version']}：上限 {camp['cap']}、成本 {camp['cost_version']}；已承诺序号 {camp['commit_seq']}"


def _r(tm: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 6) for k, v in tm.items()}


def _arms(action_version: str) -> int:
    try:
        return int(action_version.rsplit("k", 1)[1])
    except Exception as e:
        raise LedgerReject("UNKNOWN_ACTION", f"无法解析动作版本 {action_version}") from e


def _int(x: Any, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
        raise LedgerReject("REJECTED", f"{name} 必须是整数")
    if x < 0:
        raise LedgerReject("REJECTED", f"{name} 不能为负")
    if x >= INT_LIMIT:
        raise LedgerReject("OVERFLOW", f"{name} 超出安全整数范围")
    return int(x)


def _costs(req: dict[str, Any]) -> np.ndarray:
    raw = req.get("costs")
    try:
        C = np.asarray(raw, dtype=object)
        if C.ndim != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in C.ravel()):
            raise LedgerReject("REJECTED", "成本必须是整数矩阵")
        if any(v < 0 for v in C.ravel()):
            raise LedgerReject("REJECTED", "负成本")
        if any(v >= INT_LIMIT for v in C.ravel()) or sum(max(r) for r in C.tolist()) >= INT_LIMIT:
            raise LedgerReject("OVERFLOW", "成本或总成本溢出")
        C = C.astype(np.int64)
    except LedgerReject:
        raise
    except Exception as e:
        raise LedgerReject("REJECTED", f"成本格式错误：{e}") from e
    if (C[:, 0] != 0).any():
        raise LedgerReject("REJECTED", "A0 成本必须为 0")
    return C
