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
from src.utils.reproducibility import load_json, save_json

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


CACHE_FORMAT_VERSION = 2          # 预处理逻辑（列选择、dtype）变化时递增，旧缓存自动失效


def manifest_path(cache: Path) -> Path:
    return cache.with_suffix(".manifest.json")


def _expected_schema(feats: list[str]) -> dict[str, str]:
    return {c: "float32" for c in feats} | {c: "int8" for c in FLAG_COLS}


def build_cache(raw: Path, cache: Path, feats: list[str], expected_sha256: str | None) -> Path:
    """原始 csv(.gz) → Parquet 缓存，并写来源清单（原始文件 SHA256、大小、预处理版本、列顺序与类型、行数）。"""
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.parquet as pq

    raw_sha = sha256_of(raw)
    if expected_sha256 and raw_sha != expected_sha256:
        raise ValueError(f"{raw.name} 的 SHA256 {raw_sha[:12]}… 与配置中的 {expected_sha256[:12]}… 不一致，拒绝使用")
    schema = _expected_schema(feats)
    types = {c: (pa.float32() if t == "float32" else pa.int8()) for c, t in schema.items()}
    table = pcsv.read_csv(raw, convert_options=pcsv.ConvertOptions(column_types=types)).select(list(schema))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, cache, compression="zstd")
    st = raw.stat()
    save_json({"raw_file": raw.name, "raw_sha256": raw_sha, "raw_size": st.st_size, "raw_mtime_ns": st.st_mtime_ns,
               "format_version": CACHE_FORMAT_VERSION, "columns": list(schema), "dtypes": schema, "n_rows": table.num_rows,
               "cache_sha256": sha256_of(cache)}, manifest_path(cache))
    return cache


def cache_is_valid(raw: Path, cache: Path, feats: list[str]) -> tuple[bool, str]:
    """缓存只有在来源清单存在、预处理版本与列定义一致、原始文件未变（大小与修改时间相同，否则重算哈希）、
    缓存文件本身未被改动时才能复用。"""
    mp = manifest_path(cache)
    if not cache.exists():
        return False, "缓存不存在"
    if not mp.exists():
        return False, "缓存缺少来源清单"
    m = load_json(mp)
    if m.get("format_version") != CACHE_FORMAT_VERSION or m.get("dtypes") != _expected_schema(feats):
        return False, "预处理版本或列定义已变化"
    st = raw.stat()
    if (st.st_size, st.st_mtime_ns) != (m["raw_size"], m["raw_mtime_ns"]) and sha256_of(raw) != m["raw_sha256"]:
        return False, "原始文件已变化"
    if sha256_of(cache) != m.get("cache_sha256"):
        return False, "缓存文件与清单记录的哈希不一致"
    return True, "ok"


def build_criteo_cache(ctx: RunContext) -> Path:
    """校验来源清单后复用缓存；清单缺失或来源变化时停止复用并从原始文件重建。"""
    cache, raw = _criteo_cache(ctx), raw_path(ctx.cfg, "criteo")
    feats = ctx.cfg["columns"]["features"]
    ok, why = cache_is_valid(raw, cache, feats)
    if not ok:
        print(f"[cache] 不复用 {cache.name}：{why}，从原始文件重建", flush=True)
        build_cache(raw, cache, feats, ctx.cfg["data"]["criteo"].get("sha256"))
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
    cache = build_criteo_cache(ctx)
    df = pd.read_parquet(cache)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))      # 原始行序号，在任何抽样 / 切分之前生成
    n_pop = len(df)
    prov = load_json(manifest_path(cache))
    meta = {"source": "real", "raw_file": cfg["data"]["criteo"]["raw_file"], "n_population": n_pop,
            "raw_sha256": prov["raw_sha256"], "cache_manifest": {k: prov[k] for k in ("format_version", "n_rows", "cache_sha256")},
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
        sha = None
    else:
        raw = pd.read_csv(raw_path(ctx.cfg, "hillstrom"))
        sha = sha256_of(raw_path(ctx.cfg, "hillstrom"))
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
    return df, features, {"source": ctx.sources["hillstrom"], "n_rows": len(df), "raw_sha256": sha}
