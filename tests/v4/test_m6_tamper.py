"""V4 M6 · 解封前篡改反例：任一行 ID、名单、成本表、公共预测、分数、软分配、权重、单元表、候选锁或签收被改，
都须在读取任何 Eval 标签或真值之前拒绝（访问日志不增加一行）。"""
from __future__ import annotations

import io
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from src.v3.errors import AcceptanceError
from src.v3.run import sha256_file
from src.v4 import formal_eval as FE
from src.v4 import protocol as PR
from src.v4.run import main
from src.v4.stage_m6 import refuse_second_evaluation
from tests.v4.conftest import run_dir


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    home = tmp_path_factory.mktemp("m6t")
    old = {k: os.environ.get(k) for k in ("UPLIFT_V4_HOME", "UPLIFT_DATA_ROOT")}
    os.environ["UPLIFT_V4_HOME"] = str(home)
    os.environ.pop("UPLIFT_DATA_ROOT", None)
    try:
        assert main(["--mode", "smoke", "--run-id", "t6", "--through", "M6"]) == 0
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return home


@pytest.fixture
def rd(evaluated, tmp_path):
    """整份运行拷贝到新 home；清单里的签收路径随之改到拷贝处（它不参与哈希绑定，绑定靠内容哈希）。"""
    home = tmp_path / "home"
    shutil.copytree(evaluated, home)
    d = run_dir(home, "smoke", "t6")
    _manifest(d, lambda m: m.__setitem__("approval", str(d / "freeze" / PR.SIGNOFF_REL)))
    return d


def _manifest(d, fn):
    p = d / "formal" / "lists_manifest.json"
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m))


def _first(d, kind):
    m = json.loads((d / "formal" / "lists_manifest.json").read_text())
    k = sorted(m[kind])[0]
    return k, d / m[kind][k]["path"]


def _swap_parquet(p):
    t = pd.read_parquet(p)
    t.loc[[0, 1], "row_id"] = t.loc[[1, 0], "row_id"].to_numpy()
    t.to_parquet(p, index=False)


def _cost(d):
    k, _ = _first(d, "lists")
    return next((d / "costs").glob(f"*/b{k}/S0/eval.parquet")), k


def _lists(d, fn, rehash):
    k, p = _first(d, "lists")
    z = np.load(p)
    ids, acts = z["ids"].copy(), z["actions"].copy()
    fn(ids, acts)
    buf = io.BytesIO()
    np.savez(buf, ids=ids, actions=acts)
    p.write_bytes(buf.getvalue())
    if rehash:
        _manifest(d, lambda m: m["lists"][k].__setitem__("sha256", sha256_file(p)))


def _flip(ids, acts):
    acts[0, 0] = (acts[0, 0] + 1) % 5


def _swap(ids, acts):
    ids[[0, 1]] = ids[[1, 0]]


def _bytes(kind):
    def f(d):
        _, p = _first(d, kind)
        b = bytearray(p.read_bytes())
        b[len(b) // 2] ^= 1
        p.write_bytes(bytes(b))
    return f


def _cost_value(d):
    p, _ = _cost(d)
    t = pd.read_parquet(p)
    t.loc[0, "c_A1"] += 1
    t.to_parquet(p, index=False)


def _cost_id_rehashed(d):
    p, _ = _cost(d)
    _swap_parquet(p)
    m = json.loads((d / "costs_manifest.json").read_text())
    m["entries"][p.relative_to(d / "costs").with_suffix("").as_posix()]["sha256"] = sha256_file(p)
    (d / "costs_manifest.json").write_text(json.dumps(m))


def _nuisance_id_rehashed(d):
    k, p = _first(d, "nuisance")
    _swap_parquet(p)
    _manifest(d, lambda m: m["nuisance"][k].__setitem__("sha256", sha256_file(p)))


def _cells(d):
    p = d / "formal" / "cells.csv"
    p.write_text(p.read_text().replace(",OK", ",FAILED", 1))


CASES = {
    "名单动作": (lambda d: _lists(d, _flip, False), "lists_hash"),
    "名单 ID 对调且改了清单哈希": (lambda d: _lists(d, _swap, True), "ids_consistent"),
    "成本表数值": (_cost_value, "costs_hash"),
    "成本表 ID 对调且改了清单哈希": (_cost_id_rehashed, "ids_consistent"),
    "公共预测 ID 对调且改了清单哈希": (_nuisance_id_rehashed, "ids_consistent"),
    "公共预测": (_bytes("nuisance"), "nuisance_hash"),
    "权重": (_bytes("models"), "models_hash"),
    "分数": (_bytes("scores"), "scores_hash"),
    "软分配": (_bytes("soft"), "soft_hash"),
    "单元表": (_cells, "cells_hash"),
    "候选锁": (lambda d: _manifest(d, lambda m: m.__setitem__("lock_sha256", "0" * 64)), "protocol_lock"),
    "签收哈希": (lambda d: _manifest(d, lambda m: m.__setitem__("approval_sha256", "0" * 64)), "signoff_matches"),
}


def test_untampered_copy_passes(rd):
    assert all(FE.verify_before_unseal(rd)["checks"].values())


@pytest.mark.parametrize("case", list(CASES))
def test_tamper_is_rejected_before_any_unsealed_read(rd, case):
    tamper, expect = CASES[case]
    tamper(rd)
    before = (rd / "access.jsonl").read_bytes()
    with pytest.raises(AcceptanceError, match=expect):
        FE.evaluate(rd)
    assert (rd / "access.jsonl").read_bytes() == before                # 没有意图、没有读取


@pytest.mark.parametrize("name,edit", [
    ("训练流（种子）", lambda c: c["config"]["seeds"].__setitem__("primary", 43)),
    ("超参", lambda c: c["lock"]["methods"]["MB-Gap"].__setitem__("beta", 1.0)),
])
def test_frozen_recipe_tamper_is_rejected(rd, name, edit):
    p = rd / "freeze" / "frozen_config.json"
    os.chmod(p, 0o644)
    c = json.loads(p.read_text())
    edit(c)
    p.write_text(json.dumps(c))
    before = (rd / "access.jsonl").read_bytes()
    with pytest.raises(AcceptanceError, match="冻结文件被改动"):
        FE.evaluate(rd)
    assert (rd / "access.jsonl").read_bytes() == before


def test_second_formal_evaluation_refused(rd, tmp_path):
    with pytest.raises(AcceptanceError, match="只做一次"):
        refuse_second_evaluation(rd)
    refuse_second_evaluation(tmp_path)                                 # 尚未通过：允许评价或续算
