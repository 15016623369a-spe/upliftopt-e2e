"""V4 冻结（M5 第 5 步）与 H2 签收绑定。

`--freeze`（full，新建运行，父运行必须是 pilot）：核验 pilot M0–M5 与 dev 候选锁，读取推荐 R 与资源单，生成只读的
protocol.yaml、frozen_config.json、matrix.csv、power.json、resource_plan.json、review.md、freeze_manifest.json。
签收：只认 decisions.jsonl 中负责人的 H2 预授权（及其修订），逐项核对边界；全部满足时生成独立签收文件
approval/H2_signoff.json，绑定 full run_id、协议哈希、冻结哈希、确认人、原答复摘要与范围。任何一项不满足即停在 H2。
Agent 不代签：签收文件只记录负责人已给出的预授权，并写明生成依据。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.v3.errors import AcceptanceError
from src.v3.run import atomic_write_json, load_json, sha256_file, verify_stage
from src.v4.access import head_at
from src.v4.freeze import content_sha
from src.v4.lock import load_lock

STATUSES = {"PLANNED": "已计划", "OK": "名单与评价完成", "MISSING": "缺失单元（正式结论无效，禁止完整案例筛选）",
            "OVERSPEND": "超支（正式结论无效）", "FAILED": "训练或求解失败（正式结论无效）",
            "DEGENERATE": "配对差方差为零（标退化，保留差值，不造 p 值）", "NOT_RUN": "未运行"}
FREEZE_FILES = ("protocol.yaml", "frozen_config.json", "matrix.csv", "power.json", "resource_plan.json", "review.md")
SIGNOFF_REL = "approval/H2_signoff.json"


def _ro(p: Path) -> None:
    os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def plan_cells(P: dict[str, Any]) -> pd.DataFrame:
    """冻结矩阵：每个 (块, 世界, 种子, 成本, 预算口径, q, 方法, 结果) 一行。"""
    rows = []
    D = P["diagnostics"]
    diag_blocks = P["blocks"][:D["first_blocks"]]
    for b in P["blocks"]:
        for q in [*P["formal_q"], *P["extrapolation_q"]]:
            for m in P["methods"]:
                rows.append((b, P["primary_world"], P["seed"], "S0", "q", q, m, "main" if q in P["formal_q"] else "extrapolation"))
    for b in diag_blocks:
        for s in D["seeds"]:
            for q in P["formal_q"]:
                for m in D["methods_min"]:
                    rows.append((b, P["primary_world"], s, "S0", "q", q, m, "diag_seed"))
        for sc in D["scenarios"]:
            for mode in ("q", "s0_abs"):
                for q in P["formal_q"]:
                    for m in D["methods_min"]:
                        rows.append((b, P["primary_world"], P["seed"], sc, mode, q, m, "diag_cost"))
        for w in D["worlds"]:
            for q in P["formal_q"]:
                for m in D["methods_min"]:
                    rows.append((b, w, P["seed"], "S0", "q", q, m, "diag_world"))
    df = pd.DataFrame(rows, columns=["block", "world", "seed", "scenario", "budget_mode", "q", "method", "layer"])
    df.insert(0, "run_id", P["run_id"])
    df["outcome"] = "y"
    df["status"] = "PLANNED"
    key = ["run_id", "block", "world", "seed", "scenario", "budget_mode", "q", "method", "outcome"]
    if df.duplicated(key).any():
        raise AcceptanceError("冻结矩阵键不唯一")
    return df


def build_protocol(cfg: Any, run_id: str, R: int, lock: dict[str, Any], parents: dict[str, Any], power: dict[str, Any],
                   resources: dict[str, Any]) -> dict[str, Any]:
    raw = cfg.raw
    first = raw["data"]["semi"]["blocks"]["full_first"]
    if cfg.mode == "smoke":
        first = raw["data"]["semi"]["blocks"]["full_first"]
    blocks = list(range(first, first + R))
    inf = raw["inference"]
    return {"schema": "upliftopt-v4.0/protocol", "run_id": run_id, "mode": cfg.mode, "R": R, "blocks": blocks,
            "block_rule": "正式第 r 块用块号 6+r，r=1…R", "primary_world": raw["simulation"]["primary_world"],
            "seed": cfg.primary_seed, "methods": list(raw["methods"]), "formal_q": list(raw["budgets"]["formal_q"]),
            "extrapolation_q": list(raw["budgets"]["extrapolation_q"]),
            "primary": {"contrast": inf["primary"]["contrast"], "world": inf["primary"]["world"], "scenario": inf["primary"]["scenario"],
                        "q": inf["primary"]["q"], "estimand": "d_r = mean_q(V_MB-Gap − V_B4-Neural)，V = 1000×mean μ*_{i,h_i}（硬名单真值）",
                        "interval": "mean(d) ± t.ppf(0.975, R−1)·sd(d, ddof=1)/√R", "sensitivity": {
                            "resample_reps": inf["resample_reps"], "seed": inf["resample_seed"], "note": "按重复整行重抽，分位敏感性，不切换主区间"},
                        "decision_rule": {"ci_contains_0": "证据不足", "upper_lt_0": "退化", "lower_gt_0": "仅支持该仿真环境平均改善",
                                          "zero_variance": "标退化，保留差值，不造 p 值"}},
            "secondary": {"family": inf["secondary"], "test": "双侧配对 t（相同重复差）", "multiplicity": inf["multiplicity"],
                          "alpha": inf["alpha"], "support_rule": "方向为正、对应 95% 区间下界 > 0 且 Holm 调整 p < 0.05",
                          "untestable": "不可检验项在校正中保守占一位（p=1）"},
            "extrapolation": "65% 单列，不换基线", "failure_rules": {
                "missing_or_overspend": "漏单元或超支则正式结论无效，禁止完整案例筛选",
                "oracle": "U < W 超容差即失败", "integrity": "按 (run, 块, 世界, 种子, 成本, q, 方法, 结果) 校验完整性与唯一性；按 ID 严格一对一 join",
                "no_reselection": "正式块不再选超参、臂、轮数或阈值；每方法每块每种子一份主权重，各档共用"},
            "statuses": STATUSES,
            "diagnostics": {**{k: raw["diagnostics"][k] for k in ("seeds", "first_blocks", "scenarios", "worlds", "methods_min",
                                                                   "engineering_single_q")},
                            "budget_modes": {"q": "同 q（该成本场景自身 Bmax 的 q%）", "s0_abs": "同 S0 绝对预算"},
                            "stress": "固定 G1 主名单以 G− 真值重评分（盲目投放压力测试），单列分布突变",
                            "zero_effect": "G0 下全策略真值差与遗憾为零", "negative_effect": "G− 下 A0 最优，不能强迫用完预算"},
            "oracle": raw["oracle"], "lock_sha256": lock["sha256"], "parents": parents,
            "resource_bounds": {"peak_rss_gb_max": 8, "compute_hours_max": None,
                                "note": "负责人修订：取消计算时长上限；R 在 20–60 内取先导推荐值；内存上限 8 GB"},
            "power_ref": {"s_per_1000": power.get("s_per_1000"), "recommended_R": power.get("recommended_R")},
            "resource_ref": {"estimated_total_hours": resources.get("estimated_total_hours"), "peak_rss_gb": resources.get("peak_rss_gb")},
            "limitations": "共享有限特征池（Criteo 特征）与固定效应公式的半合成世界；结论只适用于该仿真环境；成本为 SIMULATED_COST"}


def frozen_config(cfg: Any, lock: dict[str, Any]) -> dict[str, Any]:
    raw = cfg.raw
    keep = ("labels", "data", "simulation", "costs", "budgets", "crossfit", "training", "search", "selection", "pilot", "inference", "diagnostics", "seeds",
            "methods", "oracle", "runtime")
    return {"schema": "upliftopt-v4.0/frozen_config", "config": {k: raw[k] for k in keep}, "config_sha256": cfg.canonical_sha256,
            "lock": lock}


def review_md(P: dict[str, Any], power: dict[str, Any], res: dict[str, Any], cond: dict[str, Any] | None) -> str:
    n_cells = None
    lines = [f"# H2 复核单（{P['run_id']}）", "",
             f"- 重复数 R = {P['R']}（先导推荐；s = {power.get('s_per_1000')}/千人；R₀ = {power.get('R0')}，s 加倍 {power.get('R0_if_s_doubled')}）",
             f"- 正式块：{P['blocks'][0]}–{P['blocks'][-1]}（块号 6+r）；主世界 {P['primary_world']}、S0、seed {P['seed']}",
             f"- 方法：{', '.join(P['methods'])}",
             f"- 主比较：{P['primary']['contrast'][0]} − {P['primary']['contrast'][1]}，q = {P['primary']['q']} 等权；65% 外推单列",
             f"- 次要族（Holm，四项）：{'；'.join(' − '.join(x) for x in P['secondary']['family'])}",
             f"- 失败规则：{P['failure_rules']['missing_or_overspend']}；{P['failure_rules']['oracle']}",
             f"- 资源：峰值内存上限 8 GB（先导峰值 {res.get('peak_rss_gb', 0):.2f} GB）；计算时长不设上限（负责人修订）；"
             f"预计总时长 {res.get('estimated_total_hours', 0):.2f} h、磁盘 {res.get('estimated_disk_gb', 0):.2f} GB（粗估，先导只有 6 块）",
             f"- 降配损失：{res.get('downgrade_loss')}",
             f"- 诊断：前 {P['diagnostics']['first_blocks']} 块种子 {P['diagnostics']['seeds']}、成本 {P['diagnostics']['scenarios']}"
             f"（同 q 与同 S0 绝对预算）、世界 {P['diagnostics']['worlds']}；G− 压力测试；开发块单预算 D1 工程对照", ""]
    if cond is not None:
        lines += ["## 预授权核对", "", *[f"- {k}：{'满足' if v['ok'] else '不满足'}（{v['actual']}）" for k, v in cond.items()], ""]
    lines += ["局限：" + P["limitations"], ""]
    return "\n".join(lines)


def check_preauth(home: Path, P: dict[str, Any], power: dict[str, Any], res: dict[str, Any], lock_ref: str,
                  lock: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dp = home / "artifacts" / "v4" / "decisions.jsonl"
    lines = dp.read_text(encoding="utf-8").splitlines() if dp.is_file() else []
    ents = [(ln, json.loads(ln)) for ln in lines if ln.strip()]
    pre = [(ln, e) for ln, e in ents if e.get("node") == "H2" and e.get("type") in ("pre_authorization", "pre_authorization_amendment")]
    hours_cap = None
    for _, e in pre:
        if "compute_hours_max" in e.get("scope", {}):
            hours_cap = e["scope"]["compute_hours_max"]
    est_h = res.get("estimated_total_hours")
    cond = {
        "存在负责人 H2 预授权": {"ok": any(e["type"] == "pre_authorization" and e.get("decision") == "预授权" for _, e in pre),
                             "actual": [e.get("reply_summary") for _, e in pre]},
        "20 ≤ R ≤ 60 且取先导推荐值": {"ok": 20 <= P["R"] <= 60 and P["R"] == power.get("recommended_R"),
                                  "actual": {"R": P["R"], "recommended": power.get("recommended_R")}},
        "先导未越界（R₀ ≤ 60）": {"ok": not power.get("breach"), "actual": power.get("R0")},
        "峰值内存预估 ≤ 8 GB": {"ok": (res.get("peak_rss_gb") or 99) <= 8, "actual": res.get("peak_rss_gb")},
        "计算时长在授权内": {"ok": hours_cap is None or (est_h or 0) <= hours_cap, "actual": {"estimate_h": est_h, "cap_h": hours_cap}},
        "候选、协议与预算档按 M5 锁定": {"ok": lock_ref == lock["sha256"], "actual": lock["sha256"][:16]},
    }
    return cond, [{"line_sha256": hashlib.sha256(ln.encode()).hexdigest(), "type": e["type"], "time_utc": e.get("time_utc"),
                   "reply_summary": e.get("reply_summary"), "scope": e.get("scope")} for ln, e in pre]


def write_freeze(rd: Path, home: Path, cfg: Any, run_id: str, *, R: int, lock: dict[str, Any], parents: dict[str, Any],
                 power: dict[str, Any], res: dict[str, Any], lock_ref: str, simulated: bool = False) -> dict[str, Any]:
    P = build_protocol(cfg, run_id, R, lock, parents, power, res)
    if (rd / "freeze_manifest.json").is_file():
        raise AcceptanceError("已冻结：冻结只能发生一次（变更须新建运行）")
    cells = plan_cells(P)
    fc = frozen_config(cfg, lock)
    if simulated:
        cond = {"内部模拟签收（smoke）": {"ok": True, "actual": "SIMULATED_SIGNOFF，不能解锁真实路径"}}
        refs: list[dict[str, Any]] = []
    else:
        cond, refs = check_preauth(home, P, power, res, lock_ref, lock)
    (rd / "protocol.yaml").write_text(yaml.safe_dump(P, allow_unicode=True, sort_keys=True), encoding="utf-8")
    atomic_write_json(rd / "frozen_config.json", fc)
    cells.to_csv(rd / "matrix.csv", index=False)
    atomic_write_json(rd / "power.json", {**power, "source": parents})
    atomic_write_json(rd / "resource_plan.json", {**res, "source": parents})
    (rd / "review.md").write_text(review_md(P, power, res, cond), encoding="utf-8")
    hashes = {f: sha256_file(rd / f) for f in FREEZE_FILES}
    man = {"schema": "upliftopt-v4.0/freeze_manifest", "run_id": run_id, "files": hashes,
           "protocol_sha256": hashes["protocol.yaml"],
           "frozen_sha256": content_sha({"frozen_config": hashes["frozen_config.json"], "matrix": hashes["matrix.csv"],
                                          "lock": lock["sha256"], "protocol": hashes["protocol.yaml"]}),
           "n_cells": int(len(cells)), "conditions": cond, "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    atomic_write_json(rd / "freeze_manifest.json", man)
    for f in (*FREEZE_FILES, "freeze_manifest.json"):
        _ro(rd / f)
    ok = all(v["ok"] for v in cond.values())
    if ok:
        so = {"schema": "upliftopt-v4.0/H2_signoff", "run_id": run_id, "protocol_sha256": man["protocol_sha256"],
              "frozen_sha256": man["frozen_sha256"], "lock_sha256": lock["sha256"],
              "confirmer": "SIMULATED（smoke 内部模拟签收）" if simulated else "项目负责人（会话内 H2 预授权）",
              "reply_summary": [r["reply_summary"] for r in refs] or ["SIMULATED"], "decision_refs": refs,
              "scope": {"R": R, "blocks": P["blocks"], "peak_rss_gb_max": 8, "compute_hours_max": None,
                        "matrix_cells": man["n_cells"]},
              "conditions": cond, "simulated": simulated,
              "generated_by": "Agent 依据负责人预授权生成的绑定记录（不是新的签字）" if not simulated else "smoke 内部模拟",
              "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        sp = rd / SIGNOFF_REL
        sp.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(sp, so)
        _ro(sp)
        if not simulated:
            with open(home / "artifacts" / "v4" / "decisions.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"time_utc": so["time_utc"], "node": "H2", "type": "signoff_from_preauthorization", "run_id": run_id,
                                    "protocol_sha256": so["protocol_sha256"], "frozen_sha256": so["frozen_sha256"],
                                    "signoff_sha256": sha256_file(sp), "decision": "条件逐项满足，按预授权生成签收文件",
                                    "reply_summary": "（无新答复；依据此前预授权）"}, ensure_ascii=False) + "\n")
    return {"protocol": P, "manifest": man, "conditions": cond, "ok": ok}


def verify_freeze(rd: Path) -> dict[str, Any]:
    man = load_json(rd / "freeze_manifest.json")
    bad = [f for f, h in man["files"].items() if sha256_file(rd / f) != h]
    if bad:
        raise AcceptanceError(f"冻结文件被改动：{bad}，拒绝续算或解封")
    return man


def verify_signoff(rd: Path, path: Path, run_id: str, *, home: Path, allow_simulated: bool) -> dict[str, Any]:
    man = verify_freeze(rd)
    if not path.is_file():
        raise AcceptanceError("签收文件不存在")
    so = load_json(path)
    probs = []
    if so.get("run_id") != run_id:
        probs.append("run_id 不符")
    if so.get("protocol_sha256") != man["protocol_sha256"]:
        probs.append("协议哈希不符")
    if so.get("frozen_sha256") != man["frozen_sha256"]:
        probs.append("冻结哈希不符")
    if so.get("simulated") and not allow_simulated:
        probs.append("模拟签收不能解锁真实路径")
    if not all(v.get("ok") for v in so.get("conditions", {}).values()):
        probs.append("签收条件未全部满足")
    if not so.get("simulated"):
        dp = home / "artifacts" / "v4" / "decisions.jsonl"
        have = {hashlib.sha256(ln.encode()).hexdigest() for ln in dp.read_text(encoding="utf-8").splitlines()} if dp.is_file() else set()
        if not so.get("decision_refs") or any(r["line_sha256"] not in have for r in so["decision_refs"]):
            probs.append("签收引用的负责人答复在 decisions.jsonl 中不存在或被改动")
    if probs:
        raise AcceptanceError(f"签收核验失败：{'；'.join(probs)}，拒绝解封")
    return {"signoff": so, "signoff_sha256": sha256_file(path), "freeze": man}


def parent_pilot(home: Path, identity: dict[str, Any]) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], str]:
    par = identity.get("parent")
    if not par or par["mode"] != "pilot":
        raise AcceptanceError("full 冻结只接收 pilot 清单（--parent-id 指向 pilot 运行）")
    prd = home / "artifacts" / "v4" / "pilot" / par["run_id"]
    for st in ("M0", "M1", "M2", "M3", "M4", "M5"):
        s, prob = verify_stage(prd, st)
        mp = prd / "manifest" / f"{st}.json"
        if mp.is_file() and "journal" in load_json(mp):
            j = load_json(mp)["journal"]
            if head_at(prd / "access.jsonl", j["n"]) != j["head"]:
                prob = [*prob, "访问日志被改动"]
        if s != "PASS" or prob:
            raise AcceptanceError(f"pilot {st} 未通过或证据损坏：{s} {prob}")
    ref = load_json(prd / "lock_ref.json")
    lock = load_lock(home / "artifacts" / "v4" / "dev" / ref["dev_run"] / "candidate_lock.json")
    if lock["sha256"] != ref["lock_sha256"]:
        raise AcceptanceError("dev 候选锁与 pilot 登记的锁哈希不符")
    return prd, lock, load_json(prd / "power.json"), load_json(prd / "resource_plan.json"), ref["lock_sha256"]
