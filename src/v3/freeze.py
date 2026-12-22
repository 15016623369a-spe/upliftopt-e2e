"""冻结包（--freeze）与冻结校验（M7 读标签前调用）。

freeze/protocol.yaml     主次指标、比较族、候选集合、预算与成本、切分、训练、求解、种子、推断与失败规则
freeze/frozen_policy.json 绑定协议、代码、环境、上游指纹、预处理、权重、公共评价器、成本表与决策规则；
                          frozen_sha256 只对 "hashed" 段计算，排除时间、日志与签收
freeze/review.md         一页：验证结果、单臂退化、精度、预算、实用阈值 δ（默认未设）、预计资源、待决事项
freeze/signoff.json      只在负责人确认后由 scripts/v3_signoff.py 写入（H3），不参与哈希；不得代签

冻结后任何变更都须新建运行。verify_freeze 逐项重算哈希，任何不符都拒绝。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.v3.access import FreezeCredential
from src.v3.config import V3Config, canonical_json
from src.v3.errors import AcceptanceError
from src.v3.matrix import enumerate_units, locked_choices, primary_world
from src.v3.run import (REPO_ROOT, STAGES, RunContext, atomic_write_json, atomic_write_text, environment_fingerprint,
                        load_json, sha256_file, source_fingerprint, utc_now, verify_stage)

FREEZE = "freeze"


def _sha(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _files(rd: Path, pattern: str, exclude: str | None = None) -> dict[str, str]:
    out = {}
    for p in sorted(rd.glob(pattern)):
        rel = p.relative_to(rd).as_posix()
        if p.is_file() and not (exclude and rel.startswith(exclude)):
            out[rel] = sha256_file(p)
    return out


def build_protocol(ctx: RunContext) -> dict[str, Any]:
    cfg, rd = ctx.cfg, ctx.run_dir
    raw = cfg.raw
    locked = locked_choices(rd)
    w0 = primary_world(cfg)
    inf = raw["inference"]
    splits = load_json(rd / "splits.json")["partitions"]
    proto = {
        "schema": "upliftopt-v3.1/protocol", "dataset": cfg.dataset, "mode": ctx.mode, "run_id": ctx.run_id,
        "labels": ctx.identity["labels"],
        "primary": {"contrast": "D1-Implicit − B4", "B4_resolved": locked["B4"], "estimator": "DR（公共评价器，M2 固定）",
                    "metric": "每千名候选人的估计增量访问（Test 硬名单）", "scenario": raw["costs"]["primary"],
                    "q_pct": raw["budget"]["q_primary_pct"], "seed": cfg.primary_seed, "world": w0,
                    "outcome": raw["outcomes"]["primary"], "unit": "per_1000"},
        "secondary_family": {"contrasts": ["P1 − B4", "D1-Implicit − P1", "D1-Implicit − D1-StopGrad"],
                             "multiplicity": inf["multiplicity"],
                             "caveat": "D1 与 P1 目标与解码不同，不能把全部差异归因于隐式微分"},
        "diagnostics": ["D1 − B4-Tree", "D1 − B4-Neural", "D1 − 简单策略", "D1 − 最佳单动作", "DM / IPW 旁列"],
        "secondary_outcome": ({"outcome": raw["outcomes"]["secondary"], "rule": "冻结的 visit 名单，conversion 公共模型单独拟合，禁止策略搜索"}
                              if cfg.dataset == "hillstrom" else None),
        "candidates": {"locked": locked, "rule": "主种子主单元 Select 硬 DR 选择；其余单元只重训不重选",
                       "search_space": {"p1": raw["training"]["p1"], "d1": raw["training"]["d1"],
                                        "b4": raw["training"]["pto"]["heads"] + ["neural"]}},
        "budget": {"q_primary_pct": raw["budget"]["q_primary_pct"], "q_sensitivity_pct": raw["budget"]["q_sensitivity_pct"],
                   "formula": "Bmax=Σ_i max_{合法a} C_ia；B=floor(q×Bmax)；按整个评估分区计算，I/O 分块不重置"},
        "costs": {"label": "SIMULATED_COST", "scenarios": {"base": raw["costs"]["base"], "tiered": raw["costs"]["tiered"]},
                  "hash_salt": raw["costs"]["hash_salt"], "test_costs": "只在 M7 生成"},
        "splits": {p: {"n": v["n"], "row_id_set_sha256": v["row_id_set_sha256"]} for p, v in splits.items()},
        "training": {"neural": raw["training"]["neural"], "epochs": {"pretrain": cfg.mode_cfg(ctx.mode)["neural_pretrain_epochs"],
                                                                     "finetune": cfg.mode_cfg(ctx.mode)["neural_finetune_epochs"]},
                     "pto_lgbm": raw["training"]["pto"]["lgbm"], "lgbm_max_rounds": cfg.mode_cfg(ctx.mode)["lgbm_max_rounds"]},
        "solving": {"allocator": "src/v3/allocation.py allocate：λ=0 → 倍增 + 二分 → 降档 / 升档修复；U−L 证书",
                    "tie_break": "低耗 → 稳定 ID 哈希 → 动作哈希", "inference_input": "未扣推理价格的原始分数"},
        "seeds": {"primary": cfg.primary_seed, "stability": raw["seeds"]["stability"],
                  "rule": "模型种子不改变世界、分区与预算；种子不能当独立用户"},
        "matrix": [u.key for u in enumerate_units(cfg, ctx.mode)],
        "inference": {"bootstrap_reps": int(cfg.mode_cfg(ctx.mode)["bootstrap_reps"]), "alpha": inf["alpha"],
                      "resampling": "配对按行（或独立簇）重抽样，副本序号区分重复；每轮保留冻结成本、重算 Bmax、B 与各策略硬名单",
                      "interval": "2.5% 与 97.5% 分位", "p_value": "(1+#{|d*−d|≥|d|})/(R+1)",
                      "other_units": "描述性差异", "delta": inf["delta"],
                      "decision": "区间含零 → 证据不足；上界<0 → 退化；下界>0 → 仅支持回顾性正差"},
        "failure_rules": ["失败轮、并列比例与切点不稳照实记录，先修复再同种子续算，禁止删轮",
                          "非光滑边界或不稳时补做子抽样并降级解释", "冻结后任何变更新建运行（带父 ID）",
                          "接入标签后发现实质错误：封存原运行、记录原因、新 ID 重跑并标探索",
                          "严禁用半合成结果改真实主场景"],
        "evaluation_order": "M7：先验冻结签名与运行锁，只读 ID、X 生成全部成本与硬名单并落哈希，再由独立进程接入 A、Y 或仿真真值",
        "h3": {"required": cfg.dataset == "hillstrom" and cfg.mode_cfg(ctx.mode)["source"] == "real",
               "scope": "Hillstrom 旧 Test 本轮首次回放前，由负责人确认本冻结单；确认记录绑定协议哈希与运行 ID"},
    }
    return proto


def _hashed(ctx: RunContext, protocol_sha: str) -> dict[str, Any]:
    rd, cfg = ctx.run_dir, ctx.cfg
    src = source_fingerprint(REPO_ROOT)
    locked = locked_choices(rd)
    return {
        "protocol_sha256": protocol_sha,
        "run": {"dataset": cfg.dataset, "mode": ctx.mode, "run_id": ctx.run_id, "labels": ctx.identity["labels"]},
        "code": {"commit": src["commit"], "source_sha256": src["source_sha256"], "diff_sha256": src["diff_sha256"]},
        "environment_sha256": environment_fingerprint()["sha256"],
        "config": {"file_sha256": cfg.file_sha256, "canonical_sha256": cfg.canonical_sha256},
        "upstream": {"run.json": sha256_file(rd / "run.json"),
                     **{s: sha256_file(rd / "manifest" / f"{s}.json") for s in STAGES[:7]}},
        "preprocessing": {"shared_init.pt": sha256_file(rd / "shared_init.pt"), **_files(rd, "models/m6/init/*.pt")},
        "weights": _files(rd, "models/m6/**/*", exclude="models/m6/init/"),
        "evaluator": {"formula": "Γ=m+1[A=a](Y−m)/e；g=Γ−Γ_0；V=mean Σ πΓ；Δ=1000×mean Σ(P−Q)Γ",
                      "common_models": _files(rd, "models/common/**/*.txt"),
                      "nuisance_visible": _files(rd, "nuisance/**/*.parquet")},
        "costs": _files(rd, "costs/**/*.parquet"),
        "decision_rules": {"locked": locked, "budget": "B=floor(q×Bmax)", "deploy": {
            "B4-Tree/B4-Neural/D1": "未校准概率差（或 DR 回归分）交 M3 分配器", "P1": "z − z_参照，不扣 νC",
            "D1": "原始 s，不复用 λ"}},
    }


def _review(ctx: RunContext, proto: dict, frozen_sha: str) -> str:
    rd = ctx.run_dir
    plan = load_json(rd / "planning.json")
    m6 = load_json(rd / "m6_summary.json")
    import pandas as pd
    mx = pd.read_csv(rd / "experiment_matrix.csv")
    st = {s: verify_stage(rd, s)[0] for s in STAGES[:7]}
    spa = mx[(mx["status"] == "OK") & (mx["single_paid_arm"] == True)]  # noqa: E712
    cm = load_json(rd / "costs_manifest.json")["partitions"]["select"][proto["primary"]["scenario"]]
    pr = plan["contrasts"][plan["primary"]]
    lines = [
        f"# 冻结评审 · {ctx.cfg.dataset}/{ctx.mode}/{ctx.run_id}",
        "",
        f"数据标签 **{ctx.identity['labels']['data']}**，成本标签 SIMULATED_COST。协议哈希 `{_sha(proto)[:16]}`，冻结哈希 `{frozen_sha[:16]}`。",
        "",
        f"- **验证结果**：{'，'.join(f'{s} {v}' for s, v in st.items())}；矩阵 {mx['unit'].nunique()} 个单元，"
        f"状态 {mx['status'].value_counts().to_dict()}。",
        f"- **锁定候选**：B4 = {proto['candidates']['locked']['B4']}，P1 = {proto['candidates']['locked']['P1']['name']}，"
        f"D1 = {proto['candidates']['locked']['D1']['name']}（StopGrad 成对）。",
        f"- **单臂退化**：{len(spa)} 份 Select 名单只用一个付费臂" + (f"（{', '.join(sorted(set(spa['method'])))}）" if len(spa) else "") + "。",
        f"- **精度（规划，Select {plan['n_select']} 人，{plan['reps']} 次配对重抽样）**：主比较 D1−B4 点估计 "
        f"{pr['point_per_1000']:+.2f}/千人，SE {pr['se_per_1000']:.2f}，MDE≈{pr['mde_per_1000']:.1f}；Test {plan['n_test']} 人。",
        f"- **预算**：主情景 {proto['primary']['scenario']}，q={proto['primary']['q_pct']}%；Select Bmax {cm['bmax']}，B {cm['B']['30'] if '30' in cm['B'] else cm['B']}。"
        "30% 指资源份额，不等于触达率。",
        "- **实用阈值 δ**：默认未设，不判断商业意义。",
        f"- **预计资源**：M6 用时 {m6['resources']['stage_s']} s；M7 Bootstrap 预估 {plan['projected_m7_bootstrap_s']} s。",
        "- **待决事项**：" + ("**H3**：Hillstrom 旧 Test 本轮首次回放前，需负责人确认本冻结单（确认记录绑定协议哈希与运行 ID）。"
                          if proto["h3"]["required"] else "无（半合成冻结后可独立评估；H3 只针对 Hillstrom 旧 Test）。"),
        "",
        "Select 结果只用于选择与诊断，不是独立证据。冻结后任何变更都须新建运行。",
    ]
    return "\n".join(lines) + "\n"


def run_freeze(ctx: RunContext) -> int:
    rd = ctx.run_dir
    for s in STAGES[:7]:
        status, problems = verify_stage(rd, s)
        if status != "PASS" or problems:
            raise AcceptanceError(f"冻结前 M0–M6 必须全部 PASS 且证据完整：{s} {status} {problems}")
    if (rd / FREEZE / "frozen_policy.json").exists():
        raise AcceptanceError("本运行已冻结；冻结后变更须新建带父 ID 的运行")
    proto = build_protocol(ctx)
    p_sha = _sha(proto)
    atomic_write_text(rd / FREEZE / "protocol.yaml", yaml.safe_dump(proto, allow_unicode=True, sort_keys=False))
    hashed = _hashed(ctx, p_sha)
    frozen_sha = _sha(hashed)
    atomic_write_json(rd / FREEZE / "frozen_policy.json",
                      {"schema": "upliftopt-v3.1/frozen_policy", "created_utc": utc_now(), "hashed": hashed,
                       "frozen_sha256": frozen_sha, "h3_required": proto["h3"]["required"],
                       "signoff": "freeze/signoff.json（负责人确认后写入，不参与哈希）"})
    review = _review(ctx, proto, frozen_sha)
    atomic_write_text(rd / FREEZE / "review.md", review)
    ctx.report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(ctx.report_dir / "review.md", review)
    atomic_write_json(rd / FREEZE / "freeze_manifest.json",
                      {n: sha256_file(rd / FREEZE / n) for n in ("protocol.yaml", "frozen_policy.json", "review.md")})
    ctx.log(f"冻结完成：protocol={p_sha[:16]} frozen={frozen_sha[:16]}", "runner")
    msg = (f"[freeze] 完成。protocol_sha256={p_sha}\n[freeze] frozen_sha256={frozen_sha}")
    if proto["h3"]["required"]:
        msg += "\n[freeze] H3：Hillstrom 旧 Test 首次回放前需负责人确认冻结单（scripts/v3_signoff.py），评价在此之前会被拒绝。"
    print(msg)
    return 0


def verify_freeze(run_dir: Path, cfg: V3Config) -> FreezeCredential:
    """逐项重算冻结哈希；任何不符都抛 AcceptanceError。返回已验证的冻结凭据（含是否已 H3 签收）。"""
    rd = Path(run_dir)
    fpath = rd / FREEZE / "frozen_policy.json"
    if not fpath.is_file():
        raise AcceptanceError("没有冻结单：先运行 --resume --freeze")
    fp = load_json(fpath)
    h = fp["hashed"]
    if _sha(h) != fp["frozen_sha256"]:
        raise AcceptanceError("冻结单内容被改动（frozen_sha256 不符）")
    proto = yaml.safe_load((rd / FREEZE / "protocol.yaml").read_text(encoding="utf-8"))
    if _sha(proto) != h["protocol_sha256"]:
        raise AcceptanceError("协议哈希不一致：protocol.yaml 被改动")
    if cfg.file_sha256 != h["config"]["file_sha256"] or cfg.canonical_sha256 != h["config"]["canonical_sha256"]:
        raise AcceptanceError("配置已变化：与冻结单不符")
    if cfg.dataset != h["run"]["dataset"]:
        raise AcceptanceError("数据集与冻结单不符")
    src = source_fingerprint(REPO_ROOT)
    if src["source_sha256"] != h["code"]["source_sha256"] or src["diff_sha256"] != h["code"]["diff_sha256"]:
        raise AcceptanceError("代码已变化：与冻结单绑定的源码哈希不符")
    if environment_fingerprint()["sha256"] != h["environment_sha256"]:
        raise AcceptanceError("环境已变化：与冻结单不符")
    groups = (("weights", "权重"), ("preprocessing", "预处理"), ("costs", "成本"))
    for key, label in groups:
        for rel, sha in h[key].items():
            p = rd / rel
            if not p.is_file() or sha256_file(p) != sha:
                raise AcceptanceError(f"{label}文件被改动或缺失：{rel}")
    for rel, sha in {**h["evaluator"]["common_models"], **h["evaluator"]["nuisance_visible"]}.items():
        p = rd / rel
        if not p.is_file() or sha256_file(p) != sha:
            raise AcceptanceError(f"公共评价器文件被改动：{rel}")
    for name, sha in h["upstream"].items():
        p = rd / ("run.json" if name == "run.json" else f"manifest/{name}.json")
        if not p.is_file() or sha256_file(p) != sha:
            raise AcceptanceError(f"上游清单 {name} 与冻结单不符")
    signoff = False
    sp = rd / FREEZE / "signoff.json"
    if sp.is_file():
        s = load_json(sp)
        if (s.get("run_id") != h["run"]["run_id"] or s.get("protocol_sha256") != h["protocol_sha256"]
                or s.get("frozen_sha256") != fp["frozen_sha256"] or s.get("dataset") != cfg.dataset):
            raise AcceptanceError("签收记录与冻结单（协议哈希 / 运行 ID）不符")
        signoff = True
    return FreezeCredential(run_id=h["run"]["run_id"], protocol_sha256=h["protocol_sha256"],
                            frozen_policy_sha256=fp["frozen_sha256"], signoff=signoff, _verified=True)
