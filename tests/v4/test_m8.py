"""V4 M8 · 性能与演示：微型规模 bench、同名单核对、演示页离线与金额一致。"""
from __future__ import annotations

import json

import pandas as pd

from src.v4.run import main
from src.v4.stage_m8 import warm_qs
from tests.v4.conftest import run_dir


def test_warm_qs_distinct_and_has_30():
    q = warm_qs(30)
    assert len(q) == 30 and len(set(q)) == 30 and q[0] == 30


def test_bench_through_m8_tiny(v4home, cfgdir):
    (cfgdir / "bench.yaml").write_text((cfgdir / "bench.yaml").read_text()
                                       + "bench: {sizes: [1500], cold_runs: 2, warm_warmup: 1, warm_runs: 4}\n")
    assert main(["--mode", "bench", "--run-id", "b8", "--through", "M8", "--config-dir", str(cfgdir)]) == 0
    d = run_dir(v4home, "bench", "b8")
    acc = json.loads((d / "acceptance" / "M8.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    b = pd.read_csv(d / "bench" / "bench.csv")
    assert set(b.path) == {"full_recompute", "score_reuse", "v3_hard"} and (b[b.kind == "cold"].run.max() == 2)
    html = (d / "demo" / "index.html").read_text()
    assert "https://" not in html and "row_id" not in html and "不是实时推理" in html
    chk = (d / "demo_check.md").read_text()
    assert "与 CLI 回执一致：是" in chk
    assert main(["--mode", "bench", "--run-id", "b8", "--check", "M8", "--config-dir", str(cfgdir)]) == 0
