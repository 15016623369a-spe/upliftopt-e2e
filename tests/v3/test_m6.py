"""M6 · 单元枚举、矩阵贯通、主单元复现、冻结包与篡改拒绝、H3 签收约束。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.v3.access import LabelGate
from src.v3.config import load_config
from src.v3.errors import AccessDenied, AcceptanceError
from src.v3.freeze import verify_freeze
from src.v3.matrix import enumerate_units
from src.v3.run import main
from tests.v3.conftest import run_dir


@pytest.mark.parametrize("dataset,mode,n", [("hillstrom", "full", 16), ("semi_synthetic", "full", 18),
                                            ("hillstrom", "dev", 1), ("semi_synthetic", "dev", 1),
                                            ("hillstrom", "smoke", 12), ("semi_synthetic", "smoke", 14),
                                            ("synthetic", "smoke", 6)])
def test_unit_enumeration(dataset, mode, n):
    units = enumerate_units(load_config(dataset), mode)
    assert len(units) == n
    assert len({u.key for u in units}) == n
    prim = [u for u in units if u.is_primary]
    assert len(prim) == 1 and prim[0].seed == 42 and prim[0].q == 30 and prim[0].scenario == "S0"
    if dataset == "hillstrom" and mode == "full":
        assert sum(u.layer == "primary" for u in units) == 5
        assert [u for u in units if u.eval_only][0].outcome == "y2"


def _run(ds, rid, *extra):
    return main(["--dataset", ds, "--mode", "smoke", "--run-id", rid, *extra])


def test_matrix_freeze_and_tamper(v3home):
    ds = "synthetic"
    assert _run(ds, "m6", "--through", "M6") == 0
    d = run_dir(v3home, ds, "smoke", "m6")
    acc = json.loads((d / "acceptance" / "M6.json").read_text())
    assert acc["status"] == "PASS", [c for c in acc["checks"] if c["status"] != "PASS"]
    mx = pd.read_csv(d / "experiment_matrix.csv")
    assert mx["unit"].nunique() == 6 and mx["status"].notna().all()
    assert set(mx["method"]) >= {"B4", "B4-Tree", "B4-Neural", "P1", "D1-StopGrad", "D1-Implicit"}
    assert (mx.loc[mx.status == "OK", "spend"] <= mx.loc[mx.status == "OK", "budget"]).all()
    sl = pd.read_csv(d / "selection_log.csv")
    assert set(sl["route"]) == {"B4", "P1", "D1"} and sl.groupby("route")["selected"].sum().eq(1).all()
    assert _run(ds, "m6", "--resume", "--freeze") == 0
    for name in ("protocol.yaml", "frozen_policy.json", "review.md"):
        assert (d / "freeze" / name).is_file(), name
    cfg = load_config(ds)
    cred = verify_freeze(d, cfg)
    assert cred.verified and cred.run_id == "m6" and not cred.signoff
    fp = json.loads((d / "freeze" / "frozen_policy.json").read_text())
    assert "created_utc" not in fp["hashed"] and fp["frozen_sha256"]
    # 篡改权重 → 拒绝
    w = sorted(d.glob("models/m6/**/*.pt"))[0]
    raw = w.read_bytes()
    w.write_bytes(raw + b"x")
    with pytest.raises(AcceptanceError, match="权重"):
        verify_freeze(d, cfg)
    w.write_bytes(raw)
    # 篡改成本 → 拒绝
    c = sorted(d.glob("costs/S0/select.parquet"))[0]
    rawc = c.read_bytes()
    c.write_bytes(rawc + b"x")
    with pytest.raises(AcceptanceError, match="成本"):
        verify_freeze(d, cfg)
    c.write_bytes(rawc)
    verify_freeze(d, cfg)
    # 篡改冻结单 → 拒绝
    p = d / "freeze" / "protocol.yaml"
    rawp = p.read_text()
    p.write_text(rawp.replace("bootstrap_reps", "bootstrap_reps_x", 1))
    with pytest.raises(AcceptanceError, match="协议"):
        verify_freeze(d, cfg)
    p.write_text(rawp)


def test_config_change_refused_by_verify(v3home, cfgdir):
    ds = "synthetic"
    assert _run(ds, "m6c", "--through", "M6", "--config-dir", str(cfgdir)) == 0
    assert _run(ds, "m6c", "--resume", "--freeze", "--config-dir", str(cfgdir)) == 0
    d = run_dir(v3home, ds, "smoke", "m6c")
    p = cfgdir / "synthetic.yaml"
    p.write_text(p.read_text().replace("q_sensitivity_pct: [10, 100]", "q_sensitivity_pct: [20, 100]"))
    with pytest.raises(AcceptanceError, match="配置"):
        verify_freeze(d, load_config(ds, cfgdir))


def test_hillstrom_replay_needs_signoff(v3home):
    ds = "hillstrom"
    assert _run(ds, "h6", "--through", "M6") == 0
    assert _run(ds, "h6", "--resume", "--freeze") == 0
    d = run_dir(v3home, ds, "smoke", "h6")
    cred = verify_freeze(d, load_config(ds))
    assert cred.verified and not cred.signoff
    gate = LabelGate(ds, "full", "h6", "M7", freeze=cred)
    with pytest.raises(AccessDenied, match="H3"):
        gate.check("test")
    review = (d / "freeze" / "review.md").read_text()
    assert "H3" in review and "δ" in review
