"""V4 数据生成器（单独进程）：`python -m src.v4.datagen --run-dir <运行目录> [--verify]`

按运行目录里的 config.resolved.json 与 run.json 生成 M1 计划中的数据块与世界：
- data/<数据集>/b<块>/features/<分区>.parquet：row_id + z（Train 拟合标准化，零方差尺度 1，截至 ±3）；Eval 只导出 ID 与 X；
- data/<数据集>/b<块>/<世界>/labels/<可见分区>.parquet：row_id、a、e、y（训练可见的开发分区事实数据）；
- sealed/<数据集>/b<块>/<世界>/labels/eval.parquet 与 sealed/.../truth/<分区>.parquet：Eval 的 A、Y 与全部 μ*，单独封存；
- gen_manifest.json 最后写，登记计划、来源、标准化与每个文件的 SHA-256。
所有文件同盘原子替换；中途崩溃后重跑逐位一致。--verify 只在内存重算第一块并比对已写文件哈希（同种重现）。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.v3.run import atomic_write_json, load_json, sha256_file
from src.v3.simulation import standardize
from src.v4 import data as D
from src.v4.simulation import simulate

CRASH_ENV = "UPLIFT_V4_INJECT_GEN_CRASH"


def _cfg(rd: Path) -> SimpleNamespace:
    r = load_json(rd / "config.resolved.json")
    return SimpleNamespace(mode=r["mode"], raw=r["config"])


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False), sink)
    return sink.getvalue().to_pybytes()


def _block_frames(item: dict[str, Any], cfg: SimpleNamespace, pool: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray, dict]:
    raw = cfg.raw
    if item["dataset"] == "semi":
        ids = item["_ids"]
        pos = pd.Index(pool["row_id"].to_numpy(np.int64)).get_indexer(ids)
        X = pool[D.FEATS].to_numpy(np.float64)[pos]
        return ids, X, {"kind": "criteo_train_covariates", "block_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest()}
    f = D.synthetic_frame(cfg, arms=item["k"], block=item["block"])
    return f["ids"], f["X"], {"kind": f"synthetic_{item['k']}arm", "n": int(f["ids"].size)}


def build_item(item: dict[str, Any], cfg: SimpleNamespace, pool: pd.DataFrame | None) -> dict[str, bytes | Any]:
    """返回 {相对路径: parquet 字节} 与元信息；不写盘。"""
    raw = cfg.raw
    semi = raw["data"]["semi"]
    ids, X, src = _block_frames(item, cfg, pool)
    order = np.argsort(ids)
    ids, X = ids[order], X[order]
    parts = D.split_block(ids, semi, item["block"])
    tr = np.searchsorted(ids, parts["train"])
    z, info = standardize(X[tr], X, float(semi["z_clip"]))
    base = f"{item['dataset']}/b{item['block']}"
    files: dict[str, bytes] = {}
    zdf = pd.DataFrame(z, columns=D.FEATS)
    zdf.insert(0, "row_id", ids)
    for p, pid in parts.items():
        files[f"data/{base}/features/{p}.parquet"] = _parquet_bytes(zdf.iloc[np.searchsorted(ids, pid)])
    for w in item["worlds"]:
        r = simulate(z, w, raw["simulation"], cfg.mode, block=item["block"], k=item["k"])
        lab = pd.DataFrame({"row_id": ids, "a": r["a"], "e": r["e"], "y": r["y"]})
        tru = pd.DataFrame(r["mu"], columns=[f"mu_A{j}" for j in range(item["k"])])
        tru.insert(0, "row_id", ids)
        for p, pid in parts.items():
            pos = np.searchsorted(ids, pid)
            where = "sealed" if p == "eval" else "data"
            files[f"{where}/{base}/{w}/labels/{p}.parquet"] = _parquet_bytes(lab.iloc[pos])
            files[f"sealed/{base}/{w}/truth/{p}.parquet"] = _parquet_bytes(tru.iloc[pos])
    meta = {"dataset": item["dataset"], "block": item["block"], "worlds": item["worlds"], "k": item["k"], "source": src,
            "partitions": {p: int(v.size) for p, v in parts.items()},
            "partition_sets_sha256": {p: hashlib.sha256(np.sort(v).tobytes()).hexdigest() for p, v in parts.items()},
            "standardization": {k: v for k, v in info.items()}}
    return {"files": files, "meta": meta}


def _resolve_blocks(plan: list[dict[str, Any]], cfg: SimpleNamespace, data_root: str | None) -> tuple[pd.DataFrame | None, dict]:
    semi = cfg.raw["data"]["semi"]
    need = sorted({it["block"] for it in plan if it["dataset"] == "semi"})
    if not need:
        return None, {"kind": "synthetic_only"}
    path = Path(data_root) / semi["source_file"]
    pool = D.read_pool(path, semi)
    blocks = D.pool_blocks(pool["row_id"].to_numpy(np.int64), semi, need)
    for it in plan:
        if it["dataset"] == "semi":
            it["_ids"] = blocks[it["block"]]
    allb = np.concatenate(list(blocks.values()))
    src = {"source_file": semi["source_file"], "pool_rows": int(len(pool)), "ids_unique": True,
           "projected_columns": semi["columns"], "source_file_sha256": sha256_file(path),
           "v3_used_head_excluded": int(semi["v3_used_head"]), "blocks": need,
           "blocks_disjoint": bool(np.unique(allb).size == allb.size),
           "block_sets_sha256": {int(b): hashlib.sha256(v.tobytes()).hexdigest() for b, v in blocks.items()},
           "feature_row_duplicate_share": float(pd.DataFrame(pool.loc[pool["row_id"].isin(allb), D.FEATS]).duplicated().mean())}
    return pool, src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--plan", help="显式生成计划 JSON（正式块）；缺省按模式的 M1 计划")
    ap.add_argument("--manifest", default="gen_manifest.json")
    ns = ap.parse_args()
    rd = Path(ns.run_dir)
    cfg = _cfg(rd)
    run = load_json(rd / "run.json")
    plan = load_json(Path(ns.plan)) if ns.plan else D.generation_plan(cfg)
    t0 = time.perf_counter()
    pool, src = _resolve_blocks(plan, cfg, run["data_root"])
    if ns.verify:
        out = build_item(plan[0], cfg, pool)
        same = all((rd / rel).is_file() and hashlib.sha256(b).hexdigest() == sha256_file(rd / rel)
                   for rel, b in out["files"].items())
        print(json.dumps({"reproduced": bool(same), "item": {k: plan[0][k] for k in ("dataset", "block", "worlds")},
                          "files": len(out["files"])}))
        return 0 if same else 4
    files, metas = {}, []
    for i, it in enumerate(plan):
        out = build_item(it, cfg, pool)
        for rel, b in out["files"].items():
            from src.v3.run import atomic_write_bytes
            atomic_write_bytes(rd / rel, b)
            files[rel] = hashlib.sha256(b).hexdigest()
        metas.append(out["meta"])
        if i == 0 and os.environ.get(CRASH_ENV) == "after_first_block":
            print("注入崩溃：第一块之后退出", file=sys.stderr)
            sys.exit(9)
    atomic_write_json(rd / ns.manifest, {"plan": [{k: v for k, v in it.items() if not k.startswith("_")} for it in plan],
                                                 "source": src, "items": metas, "files": files,
                                                 "generator": "python -m src.v4.datagen（独立进程）",
                                                 "timing": {"seconds": round(time.perf_counter() - t0, 2)}})
    print(json.dumps({"generated": len(files), "items": len(metas)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
