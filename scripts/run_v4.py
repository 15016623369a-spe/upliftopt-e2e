"""UpliftOpt V4.0 统一入口。从仓库根或任意目录执行：python scripts/run_v4.py --help"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v4.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
