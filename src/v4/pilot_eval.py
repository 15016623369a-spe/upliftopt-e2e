"""先导解封（独立进程）：`python -m src.v4.pilot_eval --run-dir <运行目录>`

只在每块名单冻结（pilot_lists_manifest.json 记录哈希）后接入该块 Eval 的真值 μ*；只输出配对差的标准差与资源摘要，
不输出均值（先导只测方差、时长与资源，不参与正式推断）。核对父进程持有运行锁与名单哈希后才构造解封凭据。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.v3.data import read_columns
from src.v3.errors import AcceptanceError, V3Error
from src.v3.run import atomic_write_json, load_json, sha256_file
from src.v4.access import AccessJournal, LabelGateV4, UnsealCredential


def verify_pilot_lists(rd: Path) -> tuple[UnsealCredential, dict]:
    man = load_json(rd / "pilot_lists_manifest.json")
    if sha256_file(rd / man["lists_file"]) != man["lists_sha256"]:
        raise AcceptanceError("先导名单在冻结后被改动，拒绝解封")
    run = load_json(rd / "run.json")
    cred = UnsealCredential(run["run_id"], run["mode"], tuple(int(b) for b in man["blocks"]), man["lock_sha256"],
                            man["lists_sha256"], _verified=True)
    return cred, man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    rd = Path(ap.parse_args().run_dir)
    t0 = time.perf_counter()
    lock = rd / ".lock"
    if not lock.exists() or json.loads(lock.read_text())["pid"] != os.getppid():
        print("[pilot_eval] 必须由持有运行锁的进程启动", file=sys.stderr)
        return 4
    try:
        cred, man = verify_pilot_lists(rd)
        run = load_json(rd / "run.json")
        lists = read_columns(rd / man["lists_file"], ["unit", "method", "q", "row_id", "action"])
        out: dict[str, dict] = {}
        diffs: dict[str, list[float]] = {f"{a} − {b}": [] for a, b in man["contrasts"]}
        for unit in man["units"]:
            ds, b, w = unit["dataset"], int(unit["block"]), unit["world"]
            gate = LabelGateV4(unit["gate"], run["mode"], run["run_id"], "M5", unseal=cred, log_path=rd / "access.jsonl")
            L = lists[lists.unit == unit["key"]]
            ids = np.sort(L["row_id"].unique())
            tru = gate.read("eval", lambda: read_columns(rd / "sealed" / ds / f"b{b}" / w / "truth" / "eval.parquet",
                                                         ["row_id", *[f"mu_A{j}" for j in range(unit["k"])]]),
                            expected_ids=ids, kind="truth", block=b)
            mu = tru[[f"mu_A{j}" for j in range(unit["k"])]].to_numpy()
            V = {}
            for (m, q), g in L.groupby(["method", "q"]):
                a = g.set_index("row_id").loc[ids, "action"].to_numpy()
                V[(m, int(q))] = 1000 * float(mu[np.arange(ids.size), a].mean())
            for a_, b_ in man["contrasts"]:
                diffs[f"{a_} − {b_}"].append(float(np.mean([V[(a_, q)] - V[(b_, q)] for q in man["q"]])))
        for k, v in diffs.items():
            out[k] = {"n_blocks": len(v), "sd_per_1000": float(np.std(v, ddof=1)) if len(v) > 1 else None}
        AccessJournal(rd / "access.jsonl").complete("pilot_evaluation")
        atomic_write_json(rd / "pilot_variance.json", {"contrasts": out, "q": man["q"], "only": "配对差标准差（不含均值）",
                                                       "seconds": round(time.perf_counter() - t0, 2)})
        print(json.dumps({k: v["sd_per_1000"] for k, v in out.items()}))
        return 0
    except V3Error as e:
        print(f"[pilot_eval] {type(e).__name__}: {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
