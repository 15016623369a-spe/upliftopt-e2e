"""V4 M8 · 性能与离线演示（纯合成，SYNTHETIC_DO_NOT_REPORT；功能正确先于速度；无事先服务时限，只报实测）。

性能：三臂、五臂 × 配置规模；冷启动独立进程 cold_runs 次列原值；暖测每条路径独立进程（各自峰值 RSS），预热 W 次后
warm_runs 次换预算，报 P50/P95、吞吐、峰值 RSS、缓存命中、分数与名单哈希；分别计加载、推理、求解、序列化、事务与端到端；
同批重算时延比（分数复用 / 全量重算）；分数缓存命中与冷算同名单；分块打分不重置约束；超时与 OOM 记录。
演示：demo/index.html、demo_cases.json、demo_check.md（页面金额与 CLI 回执逐项核对；视觉检查只引用与页面哈希一致的记录）。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v3.run import StageResult, atomic_write_json, load_json
from src.v4 import demo as DM
from src.v4 import replay_fixtures as F
from src.v4.run import REPO_ROOT, RunContext

TIMEOUT_S = 1800
PATHS = ("full_recompute", "score_reuse", "v3_hard")
VISUAL_RECORD = REPO_ROOT / "docs" / "v4" / "demo_visual_check.json"


def warm_qs(n: int) -> list[int]:
    rest = [q for q in range(4, 100, 2) if q != 30]
    return ([30] + rest * (1 + n // len(rest)))[:n]


def _env(threads: int) -> dict[str, str]:
    t = str(threads)
    return {**os.environ, "OMP_NUM_THREADS": t, "MKL_NUM_THREADS": t, "OPENBLAS_NUM_THREADS": t, "VECLIB_MAXIMUM_THREADS": t,
            "NUMEXPR_NUM_THREADS": t, "PYTHONHASHSEED": "42"}


def _worker(args: list[str], out: Path, env: dict[str, str]) -> dict[str, Any]:
    t = time.perf_counter()
    try:
        r = subprocess.run([sys.executable, "-B", "-m", "src.v4.bench_worker", *args, "--out", str(out)], cwd=REPO_ROOT, env=env,
                           capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "wall_s": time.perf_counter() - t}
    if r.returncode != 0:
        oom = r.returncode < 0 or "MemoryError" in r.stderr
        return {"status": "OOM" if oom else "FAILED", "rc": r.returncode, "stderr": r.stderr[-800:]}
    o = json.loads(out.read_text())
    o["status"] = "OK"
    o["proc_wall_s"] = time.perf_counter() - t
    return o


def environment(threads: int) -> dict[str, Any]:
    def sysctl(k: str) -> str | None:
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip() or None
        except Exception:
            return None
    import sqlite3
    return {"label": "SYNTHETIC_DO_NOT_REPORT", "platform": platform.platform(), "machine": platform.machine(),
            "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(), "ncpu": os.cpu_count(),
            "mem_bytes": int(sysctl("hw.memsize") or 0) or None, "python": sys.version.split()[0], "numpy": np.__version__,
            "pandas": pd.__version__, "sqlite": sqlite3.sqlite_version, "threads": threads,
            "service_slo": None, "note": "没有事先确定的服务时限：只报实测，不做生产达标声明；与其他负载并行时数值不可比"}


def bench(ctx: RunContext) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    cfg = ctx.cfg.raw["bench"]
    rd = ctx.run_dir
    threads = int(ctx.cfg.raw["runtime"]["threads"])
    env = _env(threads)
    fx = rd / "bench" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    wk = rd / "bench" / "worker"
    wk.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    seed = int(cfg["seed"])
    qs = warm_qs(int(cfg["warm_runs"]))
    for k in cfg["arms"]:
        for n in cfg["sizes"]:
            b = F.batch(seed, int(n), int(k))
            fp = fx / f"k{k}_n{n}.npz"
            np.savez(fp, **b)
            tag = f"k{k}_n{n}"
            cold = [_worker(["--kind", "cold", "--fixture", str(fp), "--k", str(k), "--seed", str(seed), "--qs", "30"],
                            wk / f"{tag}_cold{i}.json", env) for i in range(int(cfg["cold_runs"]))]
            for i, c in enumerate(cold):
                r0 = (c.get("runs") or [{}])[0]
                rows.append({"arms": k, "n": n, "kind": "cold", "path": "full_recompute", "run": i + 1, "status": c["status"],
                             "q": 30, "e2e_ms": _ms(r0.get("e2e_s")), "load_ms": _ms(r0.get("load_s")), "infer_ms": _ms(r0.get("infer_s")),
                             "solve_ms": _ms(r0.get("solve_s")), "serialize_ms": _ms(r0.get("serialize_s")),
                             "txn_ms": _ms(r0.get("txn_s")), "proc_wall_ms": _ms(c.get("proc_wall_s")),
                             "peak_rss_mb": c.get("peak_rss_mb"), "overspend": r0.get("over"), "list_hash": (r0.get("list_hash") or "")[:16]})
            warm = {}
            for path in PATHS:
                args = ["--kind", "warm", "--path", path, "--fixture", str(fp), "--k", str(k), "--seed", str(seed), "--qs",
                        ",".join(map(str, qs)), "--warmup", str(cfg["warm_warmup"])]
                if path == "full_recompute":
                    args += ["--chunk", str(max(1, min(100_000, int(n) // 4)))]
                warm[path] = _worker(args, wk / f"{tag}_{path}.json", env)
            full = warm["full_recompute"]
            for path, w in warm.items():
                runs = w.get("runs") or []
                e2e = np.array([r["e2e_s"] for r in runs]) if runs else np.array([np.nan])
                same = None
                if runs and full.get("runs"):
                    same = all(a["list_hash"] == b_["list_hash"] for a, b_ in zip(runs, full["runs"]))
                ratio = (float(np.median(e2e)) / float(np.median([r["e2e_s"] for r in full["runs"]]))
                         if runs and full.get("runs") else None)
                rows.append({"arms": k, "n": n, "kind": "warm", "path": path, "run": len(runs), "status": w["status"],
                             "q": "30+换档", "p50_ms": _ms(np.percentile(e2e, 50)), "p95_ms": _ms(np.percentile(e2e, 95)),
                             "throughput_rows_s": float(n / np.median(e2e)) if runs else None,
                             **{f"{ph}_p50_ms": _ms(np.median([r[f"{ph}_s"] for r in runs])) if runs else None
                                for ph in ("infer", "solve", "serialize", "txn")},
                             "load_ms": _ms(w.get("load_s")), "peak_rss_mb": w.get("peak_rss_mb"),
                             "cache_hit_rate": float(np.mean([r["cache_hit"] for r in runs])) if runs else None,
                             "overspend": any(r["over"] for r in runs) if runs else None,
                             "score_sha": (w.get("score_sha") or "")[:16],
                             "lists_digest": hashlib.sha256("".join(r["list_hash"] for r in runs).encode()).hexdigest()[:16] if runs else "",
                             "same_lists_as_full_recompute": same, "latency_ratio_vs_full": ratio,
                             "chunked_same_list": (w.get("chunked") or {}).get("same_list"),
                             "chunked_max_abs_diff": (w.get("chunked") or {}).get("max_abs_diff")})
            cold_hash = {r["list_hash"] for r in rows if r["kind"] == "cold" and r["arms"] == k and r["n"] == n}
            warm30 = (full.get("runs") or [{}])[0].get("list_hash", "")[:16]
            checks.append({"config": tag, "all_ok": all(c["status"] == "OK" for c in cold) and all(w["status"] == "OK" for w in warm.values()),
                           "cold_equals_warm_q30": cold_hash == {warm30},
                           "score_reuse_same_lists": rows[-2]["same_lists_as_full_recompute"],
                           "v3_hard_same_lists": rows[-1]["same_lists_as_full_recompute"],
                           "cache_hit_rate": rows[-2]["cache_hit_rate"], "chunked_same_list": rows[-3]["chunked_same_list"],
                           "overspend": any(bool(r.get("overspend")) for r in rows[-3 - len(cold):])})
            fp.unlink()
    return pd.DataFrame(rows), environment(threads), checks


def _ms(x: Any) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(1000 * float(x), 3)


def build_demo(ctx: RunContext) -> tuple[Path, dict[str, Any]]:
    rd = ctx.run_dir
    dd = rd / "demo"
    dd.mkdir(parents=True, exist_ok=True)
    cases = DM.build_cases(REPO_ROOT, rd / "demo_work")
    inv = REPO_ROOT / ctx.cfg.raw["v3"]["inventory"]
    v3tree = REPO_ROOT.parent / load_json(inv)["v3_tree"]["name"] if inv.is_file() else None
    hist = DM.history(v3tree, list(ctx.cfg.raw["v3"]["history_runs"]))
    html = DM.render(cases, hist)
    page = dd / "index.html"
    page.write_text(html, encoding="utf-8")
    cj = rd / "demo_cases.json"
    atomic_write_json(cj, {"cases": cases, "history": hist})
    # 页面金额与 CLI 回执逐项核对：页面内嵌 JSON == demo_cases.json；每个档位回执重读 CLI 输出文件比对
    embedded = json.loads(html.split('<script id="demo-data" type="application/json">', 1)[1].split("</script>", 1)[0])
    same_embed = embedded == json.loads(cj.read_text()) and embedded["cases"] == json.loads(json.dumps(cases))
    cli = {q: json.loads((rd / "demo_work" / f"plan_q{q}.out.json").read_text()) for q in cases["tiers"]}
    amount_ok = all(cli[q]["spend"] == cases["tiers"][q]["spend"] and cli[q]["arms"] == cases["tiers"][q]["arms"]
                    and cli[q]["remaining_after"] == cases["tiers"][q]["remaining_after"] for q in cli)
    offline = not any(s in html for s in ("http://", "https://", "<link ", "src=\"http", "@import"))
    no_ids = '"ids"' not in html and "row_id" not in html
    page_sha = hashlib.sha256(html.encode()).hexdigest()
    vis = load_json(VISUAL_RECORD) if VISUAL_RECORD.is_file() else None
    vis_ok = bool(vis and vis.get("page_sha256") == page_sha)
    lines = ["# demo_check（V4 M8）", "",
             f"- 页面：`demo/index.html`（sha256 `{page_sha[:16]}`），自包含离线：{'是' if offline else '否'}；不含 ID / 逐行名单：{'是' if no_ids else '否'}",
             f"- 页面内嵌数据与 demo_cases.json 一致：{'是' if same_embed else '否'}；各档位金额 / 人数 / 剩余与 CLI 回执一致：{'是' if amount_ok else '否'}",
             f"- 历史诊断：{'RETROSPECTIVE（V3 历史汇总只读）' if hist.get('available') else 'HISTORY_UNAVAILABLE'}",
             "- 档位切换为预先由 CLI 计算的静态档位，页面标注“不是实时推理”。", ""]
    if vis_ok:
        lines += ["## 视觉检查（与本页哈希一致的记录）", "", *[f"- {k}：{v}" for k, v in vis["checks"].items()],
                  f"- 检查方式：{vis.get('method')}；时间：{vis.get('time')}", ""]
    else:
        lines += ["## 视觉检查：未验", "", "本页哈希没有对应的视觉检查记录（桌面 / 手机的溢出、键盘、图例、异常态、导出与断网）。"
                  "不写“测试全通过”。", ""]
    (rd / "demo_check.md").write_text("\n".join(lines), encoding="utf-8")
    return page, {"offline": offline, "no_ids": no_ids, "embedded_matches": bool(same_embed), "amounts_match_cli": amount_ok,
                  "visual_checked": vis_ok, "page_sha256": page_sha, "history": hist.get("available", False)}


def run_m8(ctx: RunContext) -> StageResult:
    rd = ctx.run_dir
    t0 = time.perf_counter()
    df, env, bchecks = bench(ctx)
    p1 = rd / "bench" / "bench.csv"
    df.to_csv(p1, index=False)
    p2 = rd / "bench" / "environment.json"                         # M0 的 environment.json 不改写
    atomic_write_json(p2, env)
    p3 = rd / "bench" / "bench_checks.json"
    atomic_write_json(p3, {"label": "SYNTHETIC_DO_NOT_REPORT", "configs": bchecks})
    checks = []
    for c in bchecks:
        ok = c["all_ok"] and c["cold_equals_warm_q30"] and c["score_reuse_same_lists"] and c["v3_hard_same_lists"] \
            and c["cache_hit_rate"] == 1.0 and c["chunked_same_list"] and not c["overspend"]
        checks.append(ctx.check(f"M8.bench.{c['config']}", "该规模完成（无超时 / OOM）；冷算与暖算 30% 同名单；分数复用与 V3 硬分配同名单；"
                                "分数缓存命中率 1；分块打分同名单（不重置约束）；零超支", c, ok, evidence=p3))
    page, dchk = build_demo(ctx)
    checks.append(ctx.check("M8.demo", "自包含离线；不含 ID；页面金额与 CLI 一致；视觉检查若无对应记录则标未验",
                            dchk, dchk["offline"] and dchk["no_ids"] and dchk["embedded_matches"] and dchk["amounts_match_cli"],
                            t0=t0, evidence=rd / "demo_check.md"))
    for f in (rd / "demo_work").glob("demo.sqlite-*"):
        f.unlink()
    outs = [p1, p2, p3, page, rd / "demo_cases.json", rd / "demo_check.md"]
    return StageResult(checks, outs, summary=f"{len(bchecks)} 个规模配置；演示{'已' if dchk['visual_checked'] else '未'}视觉检查")


def run_m3_bench(ctx: RunContext) -> StageResult:
    """bench 的 M3：只在纯合成夹具上核统一分配器（≥40 组小例链式不等式、小批 MILP 精确对账）并登记 bench 候选。"""
    from src.v4 import allocator as AL4
    from src.v4.ledger import score
    rd, seed = ctx.run_dir, int(ctx.cfg.raw["bench"]["seed"])
    t0 = time.perf_counter()
    chain = AL4.small_chain_checks(seed, 48)
    rec = {}
    cand = {}
    for k in ctx.cfg.raw["bench"]["arms"]:
        b = F.batch(seed, 4000, int(k))
        m = F.model(seed, int(k))
        cand[f"k{k}"] = {"model_version": m.version, "model_sha": m.sha, "hidden": [64, 32], "d": F.D_FEATS}
        rec[f"k{k}"] = AL4.reconcile_exact(score(b["X"], m), b["C"], b["M"], 30, b["ids"], batches=20, rows=40, seed=seed)
    p = rd / "solver_checks.json"
    atomic_write_json(p, {"label": "SYNTHETIC_DO_NOT_REPORT", "chain": chain, "reconcile": rec})
    p2 = rd / "bench_candidate.json"
    atomic_write_json(p2, {"label": "SYNTHETIC_DO_NOT_REPORT", "seed": seed, "candidates": cand,
                           "note": "烟测规模前馈网络（64/32）与合成输入固定夹具；不读任何用户分区"})
    ok = chain["chain_holds"] and chain["n"] >= 40 and all(r["max_gap_per_person"] >= -1e-9 for r in rec.values())
    checks = [ctx.check("M3.solver", "≥40 组小例：可行值 ≤ 穷举 = MILP ≤ LP ≤ U；20 个 40 人小批 MILP 对账",
                        {"n": chain["n"], "covered": chain["covered"], "max_gap": {k: r["max_gap_per_person"] for k, r in rec.items()}},
                        ok, t0=t0, evidence=p)]
    return StageResult(checks, [p, p2], summary="bench 分配器自检与候选登记")
