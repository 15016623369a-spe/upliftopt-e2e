"""策略冻结测试共用的微型运行目录：合成切分文件 + 不含标签的预测文件 + 切分清单（不训练任何模型）。"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import load_hillstrom, save_split
from src.data.splitter import SCORED_SPLITS, joint_strata_key, split_four_way, split_manifest
from src.data.synthetic import make_synthetic_criteo
from src.utils.config import ROOT, RunContext, load_config

MODELS = ["s_learner", "t_learner", "x_learner", "dr_learner", "ipw_to"]


def load_script(name: str):
    """以文件路径导入数字开头的实验脚本（如 02b_select_and_freeze.py）。"""
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_preds(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    x = df[[f"f{i}" for i in range(12)]].to_numpy()
    tau = 0.02 * np.tanh(x[:, 0]) + 0.01
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "mu0_hat": 0.04 + 0.01 * np.tanh(x[:, 1]),
                        "mu1_hat": 0.05 + 0.01 * np.tanh(x[:, 1]) + tau, "e_hat": np.full(len(df), 0.85),
                        "e_raw": np.full(len(df), 0.85), "response": 0.05 + 0.02 * np.tanh(x[:, 1]) + 0.01 * tau})
    for k, m in enumerate(MODELS):
        out[m] = tau + (0.002 + 0.004 * k) * rng.normal(size=len(df))
    return out


def make_run(tmp: Path, n: int = 20000, seed: int = 7) -> RunContext:
    cfg = copy.deepcopy(load_config())
    cfg["policy"]["candidates"] = MODELS
    ctx = RunContext(cfg, "smoke", tmp / "artifacts", tmp / "processed", {"criteo": "synthetic", "hillstrom": "synthetic"})
    ctx.artifacts.mkdir(parents=True)
    ctx.processed.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    df = make_synthetic_criteo(n, seed=seed)
    df.attrs.clear()
    df.insert(0, "row_id", np.arange(n, dtype=np.int64))
    parts = split_four_way(joint_strata_key(df["treatment"].to_numpy(), df["visit"].to_numpy()), cfg["split"],
                           cfg["valid_split"], seed)
    for s, idx in parts.items():
        save_split(ctx, df.iloc[idx].reset_index(drop=True), "criteo", s)
    hdf, _, _ = load_hillstrom(ctx)
    hparts = split_four_way(joint_strata_key(hdf["arm"].to_numpy(), hdf["visit"].to_numpy()), cfg["split"],
                            cfg["valid_split"], seed)
    for s, idx in hparts.items():
        save_split(ctx, hdf.iloc[idx].reset_index(drop=True), "hillstrom", s)
    manifest = {"criteo": {"data_version": "synthetic-test", **split_manifest(df, parts, "treatment", ["visit", "conversion"])},
                "hillstrom": {"data_version": "hillstrom:synthetic", **split_manifest(hdf, hparts, "arm", ["visit", "spend"])}}
    ctx.save(manifest, "splits.json")
    for s in SCORED_SPLITS:
        sub = df.iloc[parts[s]].reset_index(drop=True)
        for tg in (cfg["target"], cfg["secondary_target"]):
            _fake_preds(sub, rng).to_parquet(ctx.processed / f"preds_{tg}_{s}.parquet", index=False)
        h = hdf.iloc[hparts[s]].reset_index(drop=True)
        pd.DataFrame({"row_id": h["row_id"].to_numpy(), "tau_1": 0.5 + h["history"].to_numpy() / 1000,
                      "tau_2": 0.4 + h["recency"].to_numpy() / 20}).to_parquet(ctx.processed / f"hillstrom_preds_{s}.parquet", index=False)
    return ctx
