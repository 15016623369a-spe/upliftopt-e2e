"""工程基准：LightGBM 的 OpenMP 自旋等待对 econml 因果森林（joblib 并行）的拖慢。

同一进程里先做若干次 8 线程 LightGBM 拟合（模拟 02 中先跑元学习器、后跑因果森林的真实顺序），
再拟合 CausalForestDML；分别在 OMP_WAIT_POLICY 默认值与 PASSIVE 下各跑一次（子进程隔离，环境变量必须在导入前设置）。
结果写入 artifacts/engineering_benchmark.json。用法：python scripts/benchmark_openmp.py [--rows 100000]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {root!r})
import numpy as np, pandas as pd, lightgbm as lgb
from src.utils.config import load_config
from src.models.lgbm_base import spec_from_config
from src.models.causal_forest import CausalForestModel
cfg = load_config()
df = pd.read_parquet({cache!r}).sample(n={rows}, random_state=42)
X = df[cfg["columns"]["features"]].to_numpy(np.float32); t = df["treatment"].to_numpy(); y = df["visit"].to_numpy().astype(float)
for _ in range(5):
    lgb.LGBMClassifier(n_estimators=100, verbose=-1, n_jobs=8).fit(X, y)
spec = spec_from_config(cfg, {{"num_leaves": 31, "min_child_samples": 1000}})
m = CausalForestModel(spec, 100, cfg["causal_forest"], {rows})
t0 = time.perf_counter(); m.fit(X, t, y)
print(json.dumps({{"omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", "default"), "rows": {rows}, "fit_seconds": time.perf_counter() - t0}}))
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=100000)
    a = p.parse_args()
    cache = ROOT / "data" / "processed" / "criteo_full.parquet"
    if not cache.exists():
        raise SystemExit("需要先运行 01 生成 data/processed/criteo_full.parquet")
    code = CHILD.format(root=str(ROOT), cache=str(cache), rows=a.rows)
    results = []
    for policy in (None, "PASSIVE"):
        env = {k: v for k, v in os.environ.items() if k != "OMP_WAIT_POLICY"}
        if policy:
            env["OMP_WAIT_POLICY"] = policy
        load_before = os.getloadavg()[0]
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        results.append(json.loads(out.stdout.strip().splitlines()[-1]) | {"loadavg_1m_before": round(load_before, 2)})
        print(results[-1], flush=True)
    res = {"description": "先做 5 次 8 线程 LightGBM 拟合，再拟合 CausalForestDML（同一进程）",
           "runs": results, "slowdown_default_vs_passive": results[0]["fit_seconds"] / results[1]["fit_seconds"],
           "date": time.strftime("%Y-%m-%d")}
    (ROOT / "artifacts" / "engineering_benchmark.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(res["slowdown_default_vs_passive"])


if __name__ == "__main__":
    main()
