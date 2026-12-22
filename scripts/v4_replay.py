#!/usr/bin/env python
"""V4 本地动态预算决策 CLI（只在本地，不外发）。

python scripts/v4_replay.py --request request.json --db ledger.sqlite --output receipt.json [--log request_log.jsonl]

request.json 可含 register_models: [{"version","seed","d","k"}]（合成夹具模型）；op ∈ open / plan / replan / commit / cancel。
退出码：0 已处理（回执中给状态）；2 输入文件错误。注入崩溃：UPLIFT_V4_INJECT_LEDGER_CRASH=crash_mid_commit。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v4.ledger import Ledger, LedgerReject, canon, make_model  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--log")
    ns = ap.parse_args(argv)
    try:
        req = json.loads(Path(ns.request).read_text())
    except (OSError, ValueError) as e:
        print(f"[v4_replay] 请求文件错误：{e}", file=sys.stderr)
        return 2
    L = Ledger(ns.db)
    try:
        for spec in req.pop("register_models", []) or []:
            try:
                L.register_model(make_model(int(spec["seed"]), int(spec["d"]), int(spec["k"]), version=spec["version"]))
            except LedgerReject as e:
                Path(ns.output).write_text(canon({"request_id": req.get("request_id"), "status": e.status, "reason": e.reason}))
                return 0
        rec = L.handle(req, inject=os.environ.get("UPLIFT_V4_INJECT_LEDGER_CRASH"))
    finally:
        L.close()
    Path(ns.output).write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))
    if ns.log:
        with open(ns.log, "a") as f:
            f.write(canon({k: rec.get(k) for k in ("request_id", "op", "campaign", "version", "status", "list_hash", "spend",
                                                    "used", "remaining", "arms", "score_cache", "list_cache", "replayed")}) + "\n")
    print(f"[v4_replay] {rec.get('op')} {rec.get('status')} {rec.get('reason', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
