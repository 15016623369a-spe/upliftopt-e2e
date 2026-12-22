"""M1 数据工具：V2 指纹兼容、加盐哈希排序、最大余数配额、Cal/Select 拆分、列白名单读取、平衡与分流审计。

匿名 row_id 只能验证行级隔离，不能证明两行来自不同自然人。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.v3.errors import AcceptanceError


# ---------------------------------------------------------------- 指纹
def v2_array_sha256(a: Any) -> str:
    """与 V2 src/utils/fingerprint.array_sha256 相同：dtype + shape + 原始字节。"""
    arr = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def v2_set_sha256(ids: Any) -> str:
    return v2_array_sha256(np.sort(np.asarray(ids, dtype=np.int64)))


def salted_hash_keys(ids: np.ndarray, salt: str) -> tuple[np.ndarray, np.ndarray]:
    """SHA256(salt + 十进制 ID) 的前 128 位，拆成两个 uint64 用于排序。"""
    raw = b"".join(hashlib.sha256(f"{salt}{int(i)}".encode()).digest()[:16] for i in np.asarray(ids))
    k = np.frombuffer(raw, dtype=">u8").reshape(-1, 2) if len(ids) else np.zeros((0, 2), dtype=">u8")
    return k[:, 0].astype(np.uint64), k[:, 1].astype(np.uint64)


def salted_hash_order(ids: np.ndarray, salt: str) -> np.ndarray:
    """按加盐哈希升序排列的下标；128 位前缀并列时按 ID 破并列。与输入行序无关。"""
    ids = np.asarray(ids, dtype=np.int64)
    k1, k2 = salted_hash_keys(ids, salt)
    return np.lexsort((ids, k2, k1))


# ---------------------------------------------------------------- 配额与拆分
def largest_remainder(counts: Sequence[int], total: int) -> np.ndarray:
    """按比例把 total 分到各组（精确整数算术），余数按小数部分降序、并列时低序号优先。"""
    c = np.asarray(counts, dtype=np.int64)
    s = int(c.sum())
    if s <= 0 or total < 0 or total > s:
        raise ValueError(f"无法从 {s} 人中分配 {total} 个名额")
    num = c * total
    base = num // s
    rem = num - base * s
    extra = total - int(base.sum())
    order = np.lexsort((np.arange(c.size), -rem))
    base[order[:extra]] += 1
    return base


def split_cal_select(ids: np.ndarray, action: np.ndarray, n_cal: int, seed: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """按动作分层、最大余数法定各臂 Cal 配额；每臂按 ID 升序后用固定种子打乱取前若干个。"""
    ids, action = np.asarray(ids, dtype=np.int64), np.asarray(action, dtype=np.int64)
    srt = np.argsort(ids, kind="stable")
    ids, action = ids[srt], action[srt]
    quota = largest_remainder(np.bincount(action, minlength=k), n_cal)
    rng = np.random.default_rng(seed)
    cal = []
    for a in range(k):
        arm = ids[action == a]
        cal.append(arm[rng.permutation(arm.size)[:quota[a]]])
    cal_ids = np.sort(np.concatenate(cal))
    return cal_ids, np.setdiff1d(ids, cal_ids)


# ---------------------------------------------------------------- 读取
def read_columns(path: Path, columns: Sequence[str] | None) -> pd.DataFrame:
    """只按列白名单读取 Parquet；禁止不带列名的全表读取。"""
    if not columns:
        raise ValueError("必须给出列白名单")
    names = pq.read_schema(path).names
    missing = [c for c in columns if c not in names]
    if missing:
        raise AcceptanceError(f"{Path(path).name} 缺少列 {missing}")
    return pq.read_table(path, columns=list(columns)).to_pandas()


def check_feature_columns(cols: Sequence[str], features: Sequence[str], forbidden: Sequence[str]) -> None:
    bad = sorted(set(cols) & set(forbidden))
    if bad:
        raise AcceptanceError(f"特征表含禁用列 {bad}")
    if list(cols) != list(features):
        raise AcceptanceError(f"特征列 {list(cols)} 与配置 {list(features)} 不一致")


# ---------------------------------------------------------------- 审计
def max_abs_smd(X: pd.DataFrame, a: np.ndarray, k: int) -> dict[str, Any]:
    """各特征在两两动作之间的标准化均值差（合并方差），返回最大绝对值与所在位置。"""
    a = np.asarray(a)
    by_feat: dict[str, float] = {}
    worst = (None, None, 0.0)
    for col in X.columns:
        x = X[col].to_numpy(dtype=np.float64)
        m = [x[a == j].mean() if (a == j).any() else np.nan for j in range(k)]
        v = [x[a == j].var() if (a == j).sum() > 1 else np.nan for j in range(k)]
        best = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                den = np.sqrt((v[i] + v[j]) / 2)
                d = 0.0 if den == 0 and m[i] == m[j] else abs(m[i] - m[j]) / den if den > 0 else np.inf
                if np.isnan(d):
                    continue
                best = max(best, float(d))
                if d > worst[2]:
                    worst = (col, f"A{i}-A{j}", float(d))
        by_feat[col] = best
    return {"max_abs_smd": max(by_feat.values()) if by_feat else 0.0, "by_feature": by_feat,
            "worst": {"feature": worst[0], "pair": worst[1], "smd": worst[2]}}


def srm_test(counts: Sequence[int], probs: Sequence[float]) -> dict[str, Any]:
    """设计分流的卡方 SRM 检验。"""
    from scipy.stats import chi2

    o = np.asarray(counts, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    e = o.sum() * p / p.sum()
    stat = float(((o - e) ** 2 / e).sum())
    return {"observed": o.astype(int).tolist(), "expected": e.tolist(), "chi2": stat,
            "p_value": float(chi2.sf(stat, o.size - 1))}


# ---------------------------------------------------------------- Hillstrom 合成夹具（smoke）
def make_synthetic_hillstrom(n: int, seed: int) -> pd.DataFrame:
    """与 V3 Hillstrom 特征同名的三臂合成样本（SYNTHETIC_DO_NOT_REPORT），只供 smoke。"""
    rng = np.random.default_rng(seed)
    arm = rng.integers(0, 3, n)
    history = np.round(rng.gamma(1.6, 150, n) + 29.99, 2)
    mens = rng.integers(0, 2, n)
    womens = rng.integers(0, 2, n)
    womens[(mens == 0) & (womens == 0)] = 1
    recency = rng.integers(1, 13, n).astype(float)
    newbie = rng.integers(0, 2, n)
    zip_lv = rng.choice(3, n, p=[0.4, 0.45, 0.15])
    ch_lv = rng.choice(3, n, p=[0.44, 0.44, 0.12])
    hseg = np.searchsorted([100, 200, 350, 500, 750, 1000], history, side="right") + 1
    df = pd.DataFrame({"row_id": np.arange(n, dtype=np.int64), "recency": recency, "history": history,
                       "history_segment": hseg.astype(float), "mens": mens.astype(float),
                       "womens": womens.astype(float), "newbie": newbie.astype(float)})
    for j, lv in enumerate(("urban", "surburban", "rural")):
        df[f"zip_code_{lv}"] = (zip_lv == j).astype(float)
    for j, lv in enumerate(("phone", "web", "multichannel")):
        df[f"channel_{lv}"] = (ch_lv == j).astype(float)
    base = -2.2 - 0.08 * recency + 0.3 * (ch_lv == 1)
    eff = np.where(arm == 1, 0.25 + 0.5 * mens, np.where(arm == 2, 0.15 + 0.5 * womens - 0.3 * newbie, 0.0))
    visit = (rng.random(n) < 1 / (1 + np.exp(-(base + eff)))).astype(np.int64)
    conversion = ((rng.random(n) < 0.08 + 0.04 * (arm > 0)) & (visit == 1)).astype(np.int64)
    df["arm"], df["visit"], df["conversion"] = arm.astype(np.int64), visit, conversion
    return df
