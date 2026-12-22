"""M8 自包含离线演示：历史诊断（V3 历史汇总，RETROSPECTIVE）+ V4 同权重重算（纯合成夹具，经 CLI 生成回执）。

页面金额全部来自 `scripts/v4_replay.py` 的回执（demo_cases.json），页面内嵌同一 JSON；不含 ID、逐行名单、权重、路径。
档位切换是预先由 CLI 算好的静态档位，页面明确标注「非实时推理」。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v4 import replay_fixtures as F
from src.v4.ledger import Ledger, canon

KEEP = ("op", "version", "status", "reason", "cap", "used", "remaining", "remaining_after", "spend", "arms", "list_hash",
        "score_cache", "list_cache", "gap", "candidate", "fallback", "warnings", "skipped_committed", "replayed")


def _cli(repo: Path, work: Path, db: Path, req: dict[str, Any], name: str) -> dict[str, Any]:
    rp, out = work / f"{name}.req.json", work / f"{name}.out.json"
    rp.write_text(canon(req))
    r = subprocess.run([sys.executable, "-B", str(repo / "scripts" / "v4_replay.py"), "--request", str(rp), "--db", str(db),
                        "--output", str(out)], cwd=repo, env=os.environ.copy(), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"demo CLI 失败：{r.stderr[-500:]}")
    return json.loads(out.read_text())


def _keep(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: rec[k] for k in KEEP if k in rec and rec[k] is not None}
    for w in out.get("warnings", []) or []:
        w.pop("note", None)
    if "fallback" in out and isinstance(out["fallback"], dict):
        out["fallback"] = {"verified": out["fallback"].get("verified"), "model": "B4 预案（合成）"}
    if "candidate" in out:
        out["candidate"] = {"status": out["candidate"].get("status")}
    return out


def _diff(L: Ledger, a: str, b: str, k: int) -> dict[str, int]:
    def rows(d: str) -> dict[int, int]:
        return {u: act for u, act, _ in json.loads(L.con.execute("SELECT rows FROM drafts WHERE draft_id=?", (d,)).fetchone()[0])}
    ra, rb = rows(a), rows(b)
    users = set(ra) | set(rb)
    return {"switch_in": sum(1 for u in users if u not in ra and u in rb), "switch_out": sum(1 for u in users if u in ra and u not in rb),
            "arm_changed": sum(1 for u in users if u in ra and u in rb and ra[u] != rb[u]),
            "unchanged_paid": sum(1 for u in users if u in ra and u in rb and ra[u] == rb[u])}


def build_cases(repo: Path, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    db = work / "demo.sqlite"
    for f in work.glob("demo.sqlite*"):
        f.unlink()
    k = 5
    b = F.batch(2026, 2000, k)
    m = F.model(7, k, version="syn-demo-k5")
    fb = F.model(404, k, version="syn-demo-b4")
    caps = {q: F.cap_for(b["C"], b["M"], q) for q in (10, 30, 40)}
    base = {"campaign": "demo", "model_version": m.version, "action_version": "actions-k5", "batch": "demo-batch"}
    reg = [{"version": m.version, "seed": 7, "d": F.D_FEATS, "k": k}, {"version": fb.version, "seed": 404, "d": F.D_FEATS, "k": k}]
    cases: dict[str, Any] = {"label": "SYNTHETIC_DO_NOT_REPORT", "cost_label": "SIMULATED_COST", "model_sha": m.sha[:16],
                             "n": int(b["ids"].size), "arms": k, "bmax": F.bmax(b["C"], b["M"]), "caps": caps, "tiers": {}}
    _cli(repo, work, db, {"op": "open", "request_id": "demo-open", "version": 1, "cap": caps[30], "cost_version": "price-v1",
                          "register_models": reg, **base}, "open")
    for v, q in enumerate((30, 10, 40), start=1):
        req = F.request("plan", f"demo-q{q}", "demo", v, b, cap=caps[q], cost_version="price-v1", **{kk: vv for kk, vv in base.items()
                                                                                                    if kk != "campaign"})
        cases["tiers"][str(q)] = _keep(_cli(repo, work, db, req, f"plan_q{q}"))
    L = Ledger(db)
    cases["list_diff"] = {"30→10": _diff(L, "demo-q30", "demo-q10", k), "10→40": _diff(L, "demo-q10", "demo-q40", k),
                          "30→40": _diff(L, "demo-q30", "demo-q40", k)}
    L.close()
    neg = {kk: vv.copy() for kk, vv in b.items()}
    neg["C"][0, 1] = -5
    mis = {kk: vv.copy() for kk, vv in b.items()}
    mis["C"][0, 1] += 1
    kw = {kk: vv for kk, vv in base.items() if kk != "campaign"}
    cases["anomalies"] = {
        "负成本": _keep(_cli(repo, work, db, F.request("plan", "demo-neg", "demo", 3, neg, cap=caps[40], cost_version="price-v1", **kw), "neg")),
        "同版本改价": _keep(_cli(repo, work, db, F.request("plan", "demo-mis", "demo", 3, mis, cap=caps[40], cost_version="price-v1", **kw),
                                 "mis")),
        "迟到旧版本": _keep(_cli(repo, work, db, F.request("plan", "demo-late", "demo", 2, b, cap=caps[10], cost_version="price-v1", **kw),
                                 "late")),
    }
    q40 = cases["tiers"]["40"]
    cm = _keep(_cli(repo, work, db, F.request("commit", "demo-commit", "demo", 3, draft_id="demo-q40", list_hash=q40["list_hash"]),
                    "commit"))
    up = caps[40] + caps[10]                                  # 承诺 40% 后把上限加 10%：只为未承诺用户重排
    fb_kw = {"cap": up, "cost_version": "price-v1", "timeout_s": 0.0, **kw}
    cases["fallback"] = {
        "超时·无预案": _keep(_cli(repo, work, db, F.request("plan", "demo-to1", "demo", 4, b, **fb_kw), "to1")),
        "超时·预案版本不符": _keep(_cli(repo, work, db, F.request("plan", "demo-to2", "demo", 4, b, fallback={
            "authorized": True, "version": 3, "model_version": fb.version}, **fb_kw), "to2")),
        "超时·已授权预案": _keep(_cli(repo, work, db, F.request("plan", "demo-to3", "demo", 4, b, fallback={
            "authorized": True, "version": 4, "model_version": fb.version}, **fb_kw), "to3")),
    }
    cases["fallback_cap"] = up
    fz = _keep(_cli(repo, work, db, F.request("plan", "demo-shrink", "demo", 5, b, cap=caps[10], cost_version="price-v1", **kw),
                    "shrink"))
    again = _keep(_cli(repo, work, db, F.request("commit", "demo-commit", "demo", 3, draft_id="demo-q40", list_hash=q40["list_hash"]),
                       "commit_again"))
    cases["commit"] = {"提交 40% 名单": cm, "重复提交（同请求）": again, "上限降到已承诺以下": fz}
    L = Ledger(db)
    aud = L.audit("demo")
    L.close()
    cases["audit"] = {k_: v for k_, v in aud.items() if k_ != "campaign"}
    return cases


def history(v3tree: Path | None, runs: list[str]) -> dict[str, Any]:
    """只读 V3 历史汇总（RETROSPECTIVE）：P1 在 30% 训练预算的原生超支、10% 等档零投放。"""
    if not v3tree or not v3tree.is_dir():
        return {"available": False, "status": "HISTORY_UNAVAILABLE"}
    hs = next((r for r in runs if r.startswith("hillstrom")), None)
    if not hs:
        return {"available": False, "status": "HISTORY_UNAVAILABLE"}
    d = v3tree / "artifacts" / "v3" / hs
    out: dict[str, Any] = {"available": True, "label": "RETROSPECTIVE", "run": hs.split("/")[-1]}
    if (d / "p1_repair.csv").is_file():
        r = pd.read_csv(d / "p1_repair.csv")[["config", "budget", "native_spend", "native_overspend_ratio", "repair_spend"]]
        out["p1_30"] = r.to_dict("records")
    if (d / "experiment_matrix.csv").is_file():
        mx = pd.read_csv(d / "experiment_matrix.csv")
        z = mx[(mx.status == "OK") & (mx.share_A0 >= 1.0)]
        out["zero_reach"] = [{"unit": u.split("__s42")[0], "method": me, "spend": int(sp), "budget": int(bu)}
                             for u, me, sp, bu in z[["unit", "method", "spend", "budget"]].itertuples(index=False)]
    out["weights_note"] = "30% 一行来自固定 30% 训练的 P1 四组配置；10% 等档的 P1 是各单元单独重训的另一份权重，不能互相替代。"
    return out


def render(cases: dict[str, Any], hist: dict[str, Any]) -> str:
    data = json.dumps({"cases": cases, "history": hist}, ensure_ascii=False, sort_keys=True)
    return TEMPLATE.replace("/*__DATA__*/null", data)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UpliftOpt V4 · 离线演示</title>
<style>
:root{color-scheme:light;--bg:#f6f6f4;--surface:#ffffff;--text:#191919;--muted:#666666;--line:#dedede;--accent:#257de0;
--a0:#b9b9b9;--a1:#257de0;--a2:#f47230;--a3:#00b894;--a4:#f2a600;--ok:#008a17;--warn:#b26b00;--bad:#c43233;}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111111;--surface:#191919;--text:#efefef;--muted:#9c9c9c;
--line:#333333;--accent:#338ced;--a0:#5c5c5c;--a1:#338ced;--a2:#e76624;--a3:#00a888;--a4:#d28e05;--ok:#0aac23;--warn:#e0a030;--bad:#eb6263;}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",
"Helvetica Neue",Arial,sans-serif}
header{padding:20px 20px 8px;max-width:1080px;margin:0 auto}h1{font-size:20px;margin:0 0 4px}
.sub{color:var(--muted);font-size:13px;margin:0}
.tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}.tag{font-size:12px;border:1px solid var(--line);border-radius:999px;padding:2px 9px;color:var(--muted)}
main{max-width:1080px;margin:0 auto;padding:0 20px 40px}
[role=tablist]{display:flex;gap:4px;border-bottom:1px solid var(--line);margin:14px 0 16px;overflow-x:auto}
[role=tab]{appearance:none;border:0;background:none;color:var(--muted);font:inherit;padding:10px 14px;cursor:pointer;border-bottom:2px solid transparent;white-space:nowrap}
[role=tab][aria-selected=true]{color:var(--text);border-bottom-color:var(--accent);font-weight:600}
[role=tab]:focus-visible,button:focus-visible,input:focus-visible+label{outline:2px solid var(--accent);outline-offset:2px}
section.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:14px}
h2{font-size:16px;margin:0 0 8px}h3{font-size:14px;margin:14px 0 6px}p{margin:6px 0}
.note{color:var(--muted);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.stat{border:1px solid var(--line);border-radius:8px;padding:10px}.stat b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.stat span{color:var(--muted);font-size:12px}
.seg{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 12px}.seg input{position:absolute;opacity:0;width:1px;height:1px}
.seg label{border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer}
.seg input:checked+label{border-color:var(--accent);color:var(--accent);font-weight:600}
.bar{display:flex;height:22px;border-radius:4px;overflow:hidden;gap:2px;background:var(--surface)}
.bar i{display:block;height:100%}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0;font-size:13px}.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{width:12px;height:12px;border-radius:3px;display:inline-block}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:500}
td.n{text-align:right}td.why{white-space:normal;min-width:15em}
.badge{display:inline-flex;align-items:center;gap:4px;font-size:12px;font-weight:600;border-radius:6px;padding:1px 7px;border:1px solid currentColor}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
button.act{font:inherit;border:1px solid var(--accent);color:var(--accent);background:none;border-radius:8px;padding:7px 14px;cursor:pointer}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;word-break:break-all}
.err{border-color:var(--bad)}
@media (max-width:560px){header,main{padding-left:12px;padding-right:12px}section.card{padding:12px}.stat b{font-size:17px}}
</style>
</head>
<body>
<header>
<h1>UpliftOpt V4 · 动态预算多动作分配（离线演示）</h1>
<p class="sub">本页完全离线、自包含。金额与人数全部来自本地 CLI <code>scripts/v4_replay.py</code> 的回执；不含 ID、逐行名单、权重或路径。</p>
<div class="tags"><span class="tag">成本：SIMULATED_COST</span><span class="tag">V4 夹具：SYNTHETIC_DO_NOT_REPORT</span>
<span class="tag">历史：RETROSPECTIVE</span><span class="tag">非生产达标声明</span></div>
</header>
<main>
<div role="tablist" aria-label="演示部分">
<button role="tab" id="t-hist" aria-controls="p-hist" aria-selected="true" tabindex="0">历史诊断（V3）</button>
<button role="tab" id="t-v4" aria-controls="p-v4" aria-selected="false" tabindex="-1">V4 同权重重算</button>
</div>
<div id="p-hist" role="tabpanel" aria-labelledby="t-hist"></div>
<div id="p-v4" role="tabpanel" aria-labelledby="t-v4" hidden></div>
<noscript><section class="card err">需要启用 JavaScript 才能渲染演示数据（数据已内嵌，无需联网）。</section></noscript>
</main>
<script id="demo-data" type="application/json">/*__DATA__*/null</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("demo-data").textContent || "null");
const $ = (s, r = document) => r.querySelector(s);
const fmt = n => (n === null || n === undefined) ? "—" : Number(n).toLocaleString("zh-CN");
const pct = x => (x * 100).toFixed(1) + "%";
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ARM = ["A0 不发", "A1", "A2", "A3", "A4"];
function badge(st){const good=["PLANNED","COMMITTED","OPENED","FALLBACK"],warn=["PAUSED","FROZEN"];
  const c=good.includes(st)?"ok":warn.includes(st)?"warn":"bad";const ic=c==="ok"?"✓":c==="warn"?"!":"✕";
  return `<span class="badge ${c}" title="${esc(st)}"><span aria-hidden="true">${ic}</span>${esc(st)}</span>`;}
function fail(msg){for(const id of ["p-hist","p-v4"]) $("#"+id).innerHTML=`<section class="card err"><h2>数据异常</h2><p>${esc(msg)}</p></section>`;}
function hist(){const h=DATA.history;const el=$("#p-hist");
  if(!h||!h.available){el.innerHTML=`<section class="card"><h2>历史诊断</h2><p>${badge("HISTORY_UNAVAILABLE")} V3 历史包不可用，不伪造复现。</p></section>`;return;}
  const r=(h.p1_30||[]).map(x=>`<tr><td>${esc(x.config)}</td><td class="n">${fmt(x.budget)}</td><td class="n">${fmt(x.native_spend)}</td>
   <td class="n ${x.native_overspend_ratio>0?"bad":""}">${x.native_overspend_ratio>0?"+":""}${pct(x.native_overspend_ratio)}</td><td class="n">${fmt(x.repair_spend)}</td></tr>`).join("");
  const z=(h.zero_reach||[]).map(x=>`<tr><td>${esc(x.unit)}</td><td>${esc(x.method)}</td><td class="n">${fmt(x.spend)}</td><td class="n">${fmt(x.budget)}</td></tr>`).join("");
  el.innerHTML=`<section class="card"><h2>30% 档：原生 argmax 超支（P1，${esc(h.run)}，Select）</h2>
  <p class="note">原生 = 不经预算修复的逐人 argmax；“仅修复”把超支名单压回预算。超支比例 = 原生花费 / 预算 − 1。</p>
  <div class="tw"><table><thead><tr><th>配置</th><th>预算</th><th>原生花费</th><th>原生超支</th><th>仅修复后花费</th></tr></thead><tbody>${r}</tbody></table></div></section>
  <section class="card"><h2>零触达名单（花费为 0，全员 A0）</h2><div class="tw"><table><thead><tr><th>单元</th><th>方法</th><th>花费</th><th>预算</th></tr></thead><tbody>${z}</tbody></table></div>
  <p class="note"><b>不同权重：</b>${esc(h.weights_note)}</p></section>`;}
function v4(){const c=DATA.cases;const el=$("#p-v4");const tiers=Object.keys(c.tiers).sort((a,b)=>a-b);
  el.innerHTML=`<section class="card"><h2>同一模型，切换预算只重算名单</h2>
  <p class="note">模型哈希 <code>${esc(c.model_sha)}</code>（三个档位相同）· 候选 ${fmt(c.n)} 人 · ${c.arms} 个动作 · 全员最贵合法动作总价 Bmax ${fmt(c.bmax)}。
  档位为预先由 CLI 计算的静态结果，<b>不是实时推理</b>。</p>
  <div class="seg" role="radiogroup" aria-label="预算档位">${tiers.map((q,i)=>`<input type="radio" name="q" id="q${q}" value="${q}" ${q==="30"?"checked":""}><label for="q${q}">${q}% 档</label>`).join("")}</div>
  <div id="tier"></div></section>
  <section class="card"><h2>档位间名单差异（人数，不含 ID）</h2><div class="tw"><table><thead><tr><th>切换</th><th>新增付费</th><th>退出付费</th><th>换动作</th><th>不变付费</th></tr></thead><tbody>
  ${Object.entries(c.list_diff).map(([k,d])=>`<tr><td>${esc(k)}</td><td class="n">${fmt(d.switch_in)}</td><td class="n">${fmt(d.switch_out)}</td><td class="n">${fmt(d.arm_changed)}</td><td class="n">${fmt(d.unchanged_paid)}</td></tr>`).join("")}</tbody></table></div></section>
  <section class="card"><h2>成本与版本异常拦截</h2>${rows(c.anomalies)}</section>
  <section class="card"><h2>预案条件（求解超时）</h2><p class="note">已承诺 40% 名单后，把上限提高到 ${fmt(c.fallback_cap)}（只为未承诺用户重排），并模拟求解超时。只有已授权且版本一致的 B4 预案才会被重新校验后使用；候选与回退分开报告，回退成绩不代替模型成绩。</p>${rows(c.fallback)}</section>
  <section class="card"><h2>承诺与缩额</h2>${rows(c.commit)}</section>
  <section class="card"><h2>审计导出</h2><div class="grid">
  <div class="stat"><b>${fmt(c.audit.used)}</b><span>已承诺点数</span></div><div class="stat"><b>${fmt(c.audit.cap)}</b><span>当前上限</span></div>
  <div class="stat"><b>${fmt(c.audit.gap_vs_current_cap)}</b><span>缺口（上限低于已承诺）</span></div>
  <div class="stat"><b>${fmt(c.audit.duplicate_commitments)}</b><span>重复承诺</span></div><div class="stat"><b>${fmt(c.audit.new_overspend)}</b><span>新增超支</span></div></div>
  <p><button class="act" id="export" type="button">导出审计 JSON</button> <span class="note" id="exp-msg" role="status"></span></p></section>`;
  const draw=q=>{const t=c.tiers[q];const arms=t.arms||{};const tot=Object.values(arms).reduce((a,b)=>a+b,0)||1;
    $("#tier").innerHTML=`<div class="grid"><div class="stat"><b>${badge(t.status)}</b><span>状态</span></div><div class="stat"><b>${fmt(t.cap)}</b><span>绝对上限</span></div>
    <div class="stat"><b>${fmt(t.spend)}</b><span>名单花费</span></div><div class="stat"><b>${fmt(t.remaining_after)}</b><span>剩余点数</span></div>
    <div class="stat"><b>${esc(t.score_cache)} / ${esc(t.list_cache)}</b><span>分数缓存 / 名单缓存</span></div></div>
    <h3>各动作人数</h3><div class="bar" role="img" aria-label="${ARM.map((a,j)=>a+" "+(arms[j]||0)+" 人").join("，")}">${ARM.map((a,j)=>arms[j]?`<i style="width:${100*arms[j]/tot}%;background:var(--a${j})" title="${a}：${fmt(arms[j])} 人"></i>`:"").join("")}</div>
    <div class="legend">${ARM.map((a,j)=>`<span><i style="background:var(--a${j})"></i>${a} ${fmt(arms[j]||0)}</span>`).join("")}</div>
    <div class="tw"><table><thead><tr>${ARM.map(a=>`<th>${a}</th>`).join("")}</tr></thead><tbody><tr>${ARM.map((a,j)=>`<td class="n">${fmt(arms[j]||0)}</td>`).join("")}</tr></tbody></table></div>
    <p class="note">名单哈希 <code>${esc((t.list_hash||"").slice(0,16))}</code></p>`;};
  draw("30");el.querySelectorAll('input[name=q]').forEach(r=>r.addEventListener("change",e=>draw(e.target.value)));
  $("#export").addEventListener("click",()=>{try{const blob=new Blob([JSON.stringify({label:c.label,cost_label:c.cost_label,model_sha:c.model_sha,tiers:c.tiers,audit:c.audit},null,1)],{type:"application/json"});
    const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="v4_demo_audit.json";document.body.appendChild(a);a.click();a.remove();
    $("#exp-msg").textContent="已生成本地文件（不联网）";}catch(e){$("#exp-msg").textContent="导出失败："+e.message;}});}
function rows(obj){return `<div class="tw"><table><thead><tr><th>情形</th><th>状态</th><th>花费</th><th>说明</th></tr></thead><tbody>${Object.entries(obj).map(([k,r])=>
  `<tr><td>${esc(k)}</td><td>${badge(r.status)}</td><td class="n">${fmt(r.spend)}</td><td class="why">${esc(r.reason||"")}${r.candidate?` 候选：${esc(r.candidate.status)}`:""}${r.fallback?` · 回退：已重新校验`:""}${r.replayed?" · 返回原回执":""}</td></tr>`).join("")}</tbody></table></div>`;}
function tabs(){const ts=[...document.querySelectorAll('[role=tab]')];const sel=t=>{ts.forEach(x=>{const on=x===t;x.setAttribute("aria-selected",on);x.tabIndex=on?0:-1;
  $("#"+x.getAttribute("aria-controls")).hidden=!on;});t.focus();};
  ts.forEach((t,i)=>{t.addEventListener("click",()=>sel(t));t.addEventListener("keydown",e=>{if(e.key==="ArrowRight")sel(ts[(i+1)%ts.length]);
  if(e.key==="ArrowLeft")sel(ts[(i-1+ts.length)%ts.length]);if(e.key==="Home")sel(ts[0]);if(e.key==="End")sel(ts[ts.length-1]);});});}
try{if(!DATA||!DATA.cases)throw new Error("内嵌数据缺失或损坏");hist();v4();tabs();}catch(e){fail(e.message);}
</script>
</body>
</html>
"""
