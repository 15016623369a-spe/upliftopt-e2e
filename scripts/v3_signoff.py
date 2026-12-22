"""H3 签收：只在项目负责人明确确认冻结单后运行。不得代签，不因计时自动通过。

    python scripts/v3_signoff.py --dataset hillstrom --mode full --run-id hsF01 \
        --protocol-sha <protocol_sha256> --by "<负责人>" --reply "<原答复摘要>"

写 freeze/signoff.json（绑定协议哈希与运行 ID，不参与冻结哈希），并在 artifacts/v3/decisions.jsonl 追加一条决定记录。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import load_config, validate_run_id  # noqa: E402
from src.v3.freeze import verify_freeze  # noqa: E402
from src.v3.run import atomic_write_json, load_json, out_home, utc_now  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="H3 签收（负责人确认后才可运行）")
    p.add_argument("--dataset", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--protocol-sha", required=True, help="负责人确认的协议哈希（必须与冻结单一致）")
    p.add_argument("--by", required=True, help="确认人")
    p.add_argument("--reply", required=True, help="原答复摘要")
    ns = p.parse_args()
    rd = out_home() / "artifacts" / "v3" / ns.dataset / ns.mode / validate_run_id(ns.run_id)
    cfg = load_config(ns.dataset)
    cred = verify_freeze(rd, cfg)
    if ns.protocol_sha != cred.protocol_sha256:
        print(f"[signoff] 拒绝：确认的协议哈希与冻结单不符（冻结单 {cred.protocol_sha256}）", file=sys.stderr)
        return 4
    if (rd / "freeze" / "signoff.json").exists():
        print("[signoff] 已有签收记录，不覆盖", file=sys.stderr)
        return 4
    rec = {"dataset": ns.dataset, "mode": ns.mode, "run_id": ns.run_id, "protocol_sha256": cred.protocol_sha256,
           "frozen_sha256": cred.frozen_policy_sha256, "signed_by": ns.by, "reply_summary": ns.reply,
           "scope": "Hillstrom 旧 Test 本轮首次回放（H3）", "time_utc": utc_now()}
    atomic_write_json(rd / "freeze" / "signoff.json", rec)
    dec = out_home() / "artifacts" / "v3" / "decisions.jsonl"
    dec.parent.mkdir(parents=True, exist_ok=True)
    with dec.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time_utc": rec["time_utc"], "node": "H3", "options": ["确认冻结单并允许回放", "暂不回放"],
                            "decision": "确认", "reply_summary": ns.reply, "protocol_sha256": cred.protocol_sha256,
                            "run": f"{ns.dataset}/{ns.mode}/{ns.run_id}"}, ensure_ascii=False) + "\n")
    print(f"[signoff] 已记录：{rd / 'freeze' / 'signoff.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
