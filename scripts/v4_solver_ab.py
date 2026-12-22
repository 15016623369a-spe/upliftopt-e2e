#!/usr/bin/env python
"""新旧求解器交替计时（同一时刻、同一纯合成输入），报中位数与倍数，并逐次核对名单与上界完全相同。

python scripts/v4_solver_ab.py [--max-n 1000000]

交替进行是为了让两边受同样的系统负载影响；绝对毫秒数随机器与负载变化，倍数更可靠。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v3 import allocation as OLD  # noqa: E402
from src.v4 import fast_allocation as NEW  # noqa: E402
from src.v4 import replay_fixtures as F  # noqa: E402
from src.v4.ledger import score  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-n", type=int, default=1_000_000)
    ns = ap.parse_args(argv)
    print("| 臂数 | 人数 | 预算档 | 预算是否有约束 | 旧（毫秒） | 新（毫秒） | 倍数 |\n|---|---|---|---|---|---|---|")
    for k in (3, 5):
        for n, rep in ((10_000, 7), (100_000, 5), (1_000_000, 3)):
            if n > ns.max_n:
                continue
            b = F.batch(42, n, k)
            s, C, M, ids = score(b["X"], F.model(42, k)), b["C"], b["M"], b["ids"]
            free = NEW.allocate(s, C, M, F.bmax(C, M), ids).cost            # 不限预算时的花费
            for q in (8, 30):
                B = F.cap_for(C, M, q)
                old, new = [], []
                for _ in range(rep):
                    x, y = OLD.allocate(s, C, M, B, ids), NEW.allocate(s, C, M, B, ids)
                    if not (np.array_equal(x.actions, y.actions) and x.upper == y.upper and x.objective == y.objective):
                        print("名单或上界不一致", file=sys.stderr)
                        return 1
                    old.append(x.elapsed_s)
                    new.append(y.elapsed_s)
                o, w = np.array(old), np.array(new)
                print(f"| {k} | {n:,} | {q}% | {'是' if B < free else '否，花不完'} | {1000 * np.median(o):,.1f} | {1000 * np.median(w):,.1f} | "
                      f"{np.median(o / w):.1f} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
