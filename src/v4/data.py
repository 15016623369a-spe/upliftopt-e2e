"""V4 数据：Criteo 特征数据块、块内切分、Hillstrom 开发分区、纯合成 smoke 与生成计划。

半合成：只投影读取 row_id + f0…f11；按 V3 盐 `v31|pool|` 排序后排除头 1,100,000 个已用 ID，余下按 `v4|pool|` 重排，
每块 100,000 人（块 0 开发、1–6 先导、7–66 正式）；块间交集为零；容量不足直接停，不回抽旧样本。
块内按盐 `v4/split/<块号>/` 切 Train / Model Valid / Cal / Select / Eval = 60 / 10 / 5 / 5 / 20%。
Hillstrom：只允许 processed 下 train、model_valid、policy_valid 三个 parquet；旧 Test 没有任何可达路径。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.v3.data import salted_hash_order
from src.v3.errors import AccessDenied, AcceptanceError
from src.v3.run import atomic_write_bytes

PARTS = ("train", "model_valid", "cal", "select", "eval")
VISIBLE = ("train", "model_valid", "cal", "select")
HILLSTROM_ALLOWED = ("train", "model_valid", "policy_valid")
FEATS = [f"f{i}" for i in range(12)]


def write_parquet(path: Path, df: pd.DataFrame) -> Path:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False), sink)
    atomic_write_bytes(Path(path), sink.getvalue().to_pybytes())
    return Path(path)


def check_pool_columns(columns: list[str]) -> None:
    if columns != ["row_id", *FEATS]:
        raise AcceptanceError(f"源池列白名单必须恰为 row_id + f0…f11，拒绝 {columns}")


def read_pool(path: Path, semi: dict[str, Any]) -> pd.DataFrame:
    check_pool_columns(list(semi["columns"]))
    meta = pq.ParquetFile(path).metadata
    if meta.num_rows != semi["pool_rows"]:
        raise AcceptanceError(f"源池行数 {meta.num_rows} ≠ 约定 {semi['pool_rows']}（上游版本不符，停正式线）")
    df = pq.read_table(path, columns=list(semi["columns"])).to_pandas()
    if not df["row_id"].is_unique:
        raise AcceptanceError("源池 row_id 不唯一")
    return df


def pool_blocks(ids: np.ndarray, semi: dict[str, Any], blocks: list[int]) -> dict[int, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    v3_order = ids[salted_hash_order(ids, semi["v3_pool_salt"])]
    rest = v3_order[int(semi["v3_used_head"]):]
    rest = rest[salted_hash_order(rest, semi["pool_salt"])]
    cap = rest.size // int(semi["block_size"])
    out = {}
    for b in blocks:
        if b >= cap:
            raise AcceptanceError(f"源池容量不足：扣除 V3 已用后只有 {cap} 个整块，无法取块 {b}")
        out[int(b)] = np.sort(rest[b * semi["block_size"]:(b + 1) * semi["block_size"]])
    return out


def split_block(ids: np.ndarray, semi: dict[str, Any], block: int) -> dict[str, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    srt = ids[salted_hash_order(ids, semi["split_salt"].format(block=block))]
    out, start = {}, 0
    for i, p in enumerate(PARTS):
        m = srt.size - start if i == len(PARTS) - 1 else srt.size * semi["split_pct"][p] // 100
        out[p] = np.sort(srt[start:start + m])
        start += m
    return out


def hillstrom_partition_path(data_root: Path, v3cfg: Any, partition: str) -> Path:
    if partition == "test" or "test" in str(partition).lower():
        raise AccessDenied("禁止重新打开 Hillstrom 旧 Test（含 ID、含该分区的全表与整目录扫描）")
    if partition not in HILLSTROM_ALLOWED:
        raise AccessDenied(f"Hillstrom 只允许开发分区 {HILLSTROM_ALLOWED}，拒绝 {partition!r}")
    return Path(data_root) / v3cfg.raw["data"]["processed"][partition]


def synthetic_frame(cfg: Any, *, arms: int, block: int) -> dict[str, np.ndarray]:
    """纯合成协变量（SYNTHETIC_DO_NOT_REPORT）：按 (种子根, 模式码, 90+臂数, 块号, 0) 派生，跨块 ID 不重叠。"""
    sim = cfg.raw["simulation"]
    n = int(cfg.raw["data"]["synthetic"]["n_rows"])
    rng = np.random.default_rng(np.random.SeedSequence((sim["seed_root"], sim["mode_codes"][cfg.mode], 90 + arms, block, 0)))
    return {"ids": np.int64(block) * 1_000_000 + np.arange(n, dtype=np.int64), "X": rng.normal(size=(n, 12))}


def generation_plan(cfg: Any) -> list[dict[str, Any]]:
    """各模式在 M1 生成的数据块与世界。full 的正式块在签收后的 --evaluate 中按冻结配方生成。"""
    raw, mode = cfg.raw, cfg.mode
    b = raw["data"]["semi"]["blocks"]
    prim = raw["simulation"]["primary_world"]
    if mode == "smoke":
        pilot = b["pilot"][:raw["pilot"]["n_blocks"]]
        full = list(range(b["full_first"], b["full_first"] + raw["pilot"]["r_max"]))
        diag = full[:raw["diagnostics"]["first_blocks"]]
        plan = [{"dataset": "syn3", "block": 0, "worlds": ["T3"], "k": 3}]
        plan += [{"dataset": "syn5", "block": x, "worlds": [prim], "k": 5} for x in [*b["dev"], *pilot]]
        plan += [{"dataset": "syn5", "block": x, "worlds": [prim, *(raw["diagnostics"]["worlds"] if x in diag else [])], "k": 5}
                 for x in full]
        return plan
    if mode == "dev":
        return [{"dataset": "semi", "block": x, "worlds": [prim], "k": 5} for x in b["dev"]]
    if mode == "pilot":
        return [{"dataset": "semi", "block": x, "worlds": [prim], "k": 5} for x in b["pilot"][:raw["pilot"]["n_blocks"]]]
    return []


def catalog(rd: Path, cfg: Any) -> list[dict[str, Any]]:
    """运行目录内已生成的数据单元：(数据集, 块, 世界, 臂数, 特征列, 分区, 结果列, 权限数据集)。供 M2 及以后各阶段共用。"""
    from src.v3.config import load_config as load_v3
    from src.v3.run import load_json
    items: list[dict[str, Any]] = []
    for gm in (Path(rd) / "gen_manifest.json", Path(rd) / "formal_gen_manifest.json"):
        if not gm.is_file():
            continue
        for it in load_json(gm)["items"]:
            items.append({"dataset": it["dataset"], "block": int(it["block"]), "worlds": list(it["worlds"]), "k": int(it["k"]),
                          "feats": FEATS, "parts": list(PARTS), "outcomes": ["y"],
                          "gate": "semi" if it["dataset"] == "semi" else "synthetic",
                          "v3cfg": "hillstrom" if it["k"] == 3 else "semi_synthetic", "formal": gm.name != "gen_manifest.json"})
    if (Path(rd) / "data" / "hillstrom" / "b0" / "features" / "train.parquet").is_file():
        items.append({"dataset": "hillstrom", "block": 0, "worlds": ["REAL"], "k": 3,
                      "feats": load_v3("hillstrom").raw["features"], "parts": list(VISIBLE), "outcomes": ["y", "y2"],
                      "gate": "hillstrom", "v3cfg": "hillstrom"})
    return items
