"""Criteo / Hillstrom 读取与 --smoke / --dev / --full 联合分层抽样。

- Criteo 原始 csv.gz 首次读取后缓存为全量 Parquet（float32 特征 + int8 标志位），之后秒级加载。
- smoke / dev 按 (treatment, visit, conversion) 联合分层抽样，保证处理比例与两种结果率与全量一致。
- 解析后、任何排序或抽样前生成稳定行标识 row_id = 原始文件中的行序号（数据版本记录在切分清单中）。
  row_id 只用于审计与对齐，属于 causal_guard 的 id_like 封禁列，永不入模；它不能证明两个匿名样本来自不同自然人。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.synthetic import make_synthetic_criteo, make_synthetic_hillstrom
from src.utils.config import ROOT, RunContext, raw_path

FLAG_COLS = ["treatment", "conversion", "visit", "exposure"]


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def stratified_sample(df: pd.DataFrame, key: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    """按分层键等比例抽取 n 行（最大余数法分配名额，总数严格为 n）。"""
    if n >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    strata, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    quota_f = counts / counts.sum() * n
    quota = np.floor(quota_f).astype(int)
    rest = n - quota.sum()
    quota[np.argsort(-(quota_f - quota), kind="stable")[:rest]] += 1
    picks = []
    for s in range(len(strata)):
        idx = np.flatnonzero(inv == s)
        picks.append(rng.choice(idx, size=quota[s], replace=False))
    sel = np.sort(np.concatenate(picks))
    return df.iloc[sel].reset_index(drop=True)


def _criteo_cache(ctx: RunContext) -> Path:
    return ROOT / "data" / "processed" / ctx.cfg["data"]["criteo"]["cache_file"]


def build_criteo_cache(ctx: RunContext) -> Path:
    """原始 csv.gz → 全量 Parquet 缓存（仅首次执行）。"""
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.parquet as pq

    cache = _criteo_cache(ctx)
    if cache.exists():
        return cache
    feats = ctx.cfg["columns"]["features"]
    types = {c: pa.float32() for c in feats} | {c: pa.int8() for c in FLAG_COLS}
    table = pcsv.read_csv(raw_path(ctx.cfg, "criteo"), convert_options=pcsv.ConvertOptions(column_types=types))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.select(feats + FLAG_COLS), cache, compression="zstd")
    return cache


def load_criteo(ctx: RunContext) -> tuple[pd.DataFrame, dict]:
    """返回 (数据, 加载元信息)。full 模式核对官方行数。"""
    cfg, n_rows = ctx.cfg, ctx.mcfg["n_rows"]
    if ctx.sources["criteo"] == "synthetic":
        df = make_synthetic_criteo(n_rows or 50000, seed=ctx.seed)
        df.attrs.clear()
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
        return df, {"source": "synthetic", "data_version": f"synthetic-seed{ctx.seed}", "n_population": len(df),
                    "n_loaded": len(df), "sampling_ratio": 1.0}
    df = pd.read_parquet(build_criteo_cache(ctx))
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))      # 原始行序号，在任何抽样 / 切分之前生成
    n_pop = len(df)
    meta = {"source": "real", "raw_file": cfg["data"]["criteo"]["raw_file"], "n_population": n_pop,
            "data_version": f"criteo-uplift-v2.1:{cfg['data']['criteo']['sha256'][:12]}"}
    if n_rows is None:
        if n_pop != cfg["data"]["criteo"]["expected_rows"]:
            raise ValueError(f"全量行数 {n_pop} 与官方 {cfg['data']['criteo']['expected_rows']} 不一致")
    else:
        key = df["treatment"].to_numpy() * 4 + df["visit"].to_numpy() * 2 + df["conversion"].to_numpy()
        df = stratified_sample(df, key, n_rows, ctx.seed)
        meta["sampling_key"] = "treatment*4 + visit*2 + conversion"
    meta |= {"n_loaded": len(df), "sampling_ratio": len(df) / n_pop}
    return df, meta


def split_path(ctx: RunContext, dataset: str, split: str) -> Path:
    return ctx.processed / f"{dataset}_{split}.parquet"


def save_split(ctx: RunContext, df: pd.DataFrame, dataset: str, split: str) -> Path:
    p = split_path(ctx, dataset, split)
    df.to_parquet(p, index=False)
    return p


def load_split(ctx: RunContext, dataset: str, split: str) -> pd.DataFrame:
    p = split_path(ctx, dataset, split)
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在，请先运行 01_rct_audit_and_split.py --{ctx.mode}")
    return pd.read_parquet(p)


HILLSTROM_HSEG = {"1) $0 - $100": 1, "2) $100 - $200": 2, "3) $200 - $350": 3, "4) $350 - $500": 4,
                  "5) $500 - $750": 5, "6) $750 - $1,000": 6, "7) $1,000 +": 7}


def load_hillstrom(ctx: RunContext) -> tuple[pd.DataFrame, list[str], dict]:
    """返回 (数据, 处理前特征列, 元信息)。arm: 0=No E-Mail, 1=Mens, 2=Womens。"""
    if ctx.sources["hillstrom"] == "synthetic":
        raw = make_synthetic_hillstrom(seed=ctx.seed)
    else:
        raw = pd.read_csv(raw_path(ctx.cfg, "hillstrom"))
    arms = ctx.cfg["data"]["hillstrom"]["arms"]
    df = pd.DataFrame({
        "recency": raw["recency"].astype(float),
        "history": raw["history"].astype(float),
        "history_segment": raw["history_segment"].map(HILLSTROM_HSEG).astype(float),
        "mens": raw["mens"].astype(float),
        "womens": raw["womens"].astype(float),
        "newbie": raw["newbie"].astype(float),
    })
    for col, levels in (("zip_code", ["Urban", "Surburban", "Rural"]), ("channel", ["Phone", "Web", "Multichannel"])):
        for lv in levels:
            df[f"{col}_{lv.lower()}"] = (raw[col] == lv).astype(float)
    features = list(df.columns)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    df["arm"] = raw["segment"].map(arms).astype(int)
    for c in ("visit", "conversion"):
        df[c] = raw[c].astype(int)
    df["spend"] = raw["spend"].astype(float)
    if df["arm"].isna().any() or df["history_segment"].isna().any():
        raise ValueError("Hillstrom 存在无法识别的 segment / history_segment 取值")
    return df, features, {"source": ctx.sources["hillstrom"], "n_rows": len(df)}
