"""候选锁（M5 第一步）：开发块 0 的 G1/S0、seed 42，按 Select 两档（12、35%）平均硬 DR 选择；平局取更低平均花费，再按配置名。

锁定：B4-Tree 头（两头都报）、P1-30 的 T、η，D1-30 与 MB 的 T、α（Stop 成对继承），MB-Gap 的 β（继承 MB 的 T、α，ε=0），
单付费臂对照的臂（B4-Neural 与 MB-Gap 各自锁一个，评价时不重选），以及固定轮数、预算、成本、切分与随机流。
Hillstrom 只作开发诊断，单列，不得据其改半合成主协议。锁内容哈希（排除时间）供先导与正式核验。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.v3.errors import AcceptanceError
from src.v3.run import load_json
from src.v4.freeze import content_sha
from src.v4.stage_m4 import pick


def _parse(cfgname: str) -> dict[str, float]:
    out = {}
    for tok in cfgname.split("_"):
        for key in ("T", "eta", "alpha", "beta"):
            if tok.startswith(key) and tok[len(key):].replace(".", "", 1).replace("e-", "", 1).isdigit():
                out[key] = float(tok[len(key):])
                break
    return out


def select_unit(rows: pd.DataFrame, unit: str, valid_q: list[int]) -> dict[str, Any]:
    r = rows[rows["item"] == unit]
    if r.empty:
        raise AcceptanceError(f"开发单元 {unit} 没有 Select 结果")
    tree = pick(r, "B4-Tree", valid_q)
    p1 = pick(r, "P1-30", valid_q)
    d1 = pick(r, "D1-30", valid_q)
    mb = pick(r, "MB", valid_q)
    gap = pick(r, "MB-Gap", valid_q)

    def arm(method: str, prefix: str = "") -> int:
        s = r[(r.method == method) & r.q.isin(valid_q)]
        if prefix:
            s = s[s.config.str.startswith(prefix)]
        agg = s.groupby("config").agg(dr=("dr", "mean"), spend=("spend", "mean")).reset_index()
        best = agg.sort_values(["dr", "spend", "config"], ascending=[False, True, True]).iloc[0]["config"]
        return int(str(best).rsplit("A", 1)[1])

    def score(method: str, conf: str) -> dict[str, float]:
        s = r[(r.method == method) & (r.config == conf) & r.q.isin(valid_q)]
        return {"select_dr_mean": float(s["dr"].mean()), "select_spend_mean": float(s["spend"].mean())}

    heads = {h: score("B4-Tree", h) for h in ("probability", "dr_regression")}
    d1c, mbc = _parse(d1), _parse(mb)
    gc = _parse(gap)
    return {"B4-Tree": {"head": tree, "both_heads": heads}, "B4-Neural": {"select": score("B4-Neural", "-")},
            "P1-30": {**_parse(p1), "config": p1, "select": score("P1-30", p1)},
            "D1-30": {**d1c, "config": d1, "select": score("D1-30", d1)},
            "D1-30-Stop": {**d1c, "config": d1, "inherits": "D1-30", "select": score("D1-30-Stop", d1)},
            "MB": {**mbc, "config": mb, "select": score("MB", mb)},
            "MB-Stop": {**mbc, "config": mb, "inherits": "MB", "select": score("MB-Stop", mb)},
            "MB-Gap": {"T": mbc["T"], "alpha": mbc["alpha"], "beta": gc["beta"], "epsilon": 0.0, "config": gap,
                       "select": score("MB-Gap", gap)},
            "B4-Neural-single": {"arm": arm("B4-Neural-single")},
            "MB-Gap-single": {"arm": arm("MB-Gap-single", gap + "_")},
            "A0": {}, "uniform": {}, "segment": {}}


def build_lock(cfg: Any, rd: Any, run_id: str, primary_unit: str, diag_units: list[str]) -> dict[str, Any]:
    rows = pd.concat([pd.read_csv(rd / "baselines.csv"), pd.read_csv(rd / "mb_results.csv")], ignore_index=True)
    vq = list(cfg.raw["budgets"]["valid_q"])
    lock = {"schema": "upliftopt-v4.0/candidate_lock", "dev_run": run_id, "selection_unit": primary_unit,
            "rule": "Select 上 12% 与 35% 两档平均硬 DR 最大；平局取更低平均花费，再按配置名字典序；验证档不参与训练或梯度更新",
            "methods": select_unit(rows, primary_unit, vq),
            "hillstrom_or_three_arm_diagnostics": {u: select_unit(rows, u, vq) for u in diag_units},
            "fixed": {"neural": cfg.raw["training"]["neural"], "lgbm_max_rounds": cfg.raw["training"]["lgbm_max_rounds"],
                      "budgets": cfg.raw["budgets"], "costs": cfg.raw["costs"], "split": cfg.raw["data"]["semi"]["split_pct"],
                      "split_salt": cfg.raw["data"]["semi"]["split_salt"], "simulation": cfg.raw["simulation"],
                      "seed": cfg.primary_seed, "crossfit": cfg.raw["crossfit"]},
            "search_cost": {"P1-30": len(cfg.raw["search"]["p1"]["T"]) * len(cfg.raw["search"]["p1"]["eta"]),
                            "D1-30": 2 * len(cfg.raw["search"]["d1"]["T"]) * len(cfg.raw["search"]["d1"]["alpha"]),
                            "MB": 2 * len(cfg.raw["search"]["mb"]["T"]) * len(cfg.raw["search"]["mb"]["alpha"]),
                            "MB-Gap": len(cfg.raw["search"]["mb_gap"]["beta"]),
                            "note": "MB-Gap 的上游搜索成本 = MB 与 MB-Stop 的 T×α 网格（8 次训练）+ β 网格（4 次）"}}
    lock["sha256"] = content_sha({k: v for k, v in lock.items() if k != "sha256"})
    return lock


def load_lock(path: Any) -> dict[str, Any]:
    lock = load_json(path)
    if content_sha({k: v for k, v in lock.items() if k != "sha256"}) != lock.get("sha256"):
        raise AcceptanceError("候选锁内容与哈希不符（被改动）")
    return lock
