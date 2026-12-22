"""V4 决策训练核心：D1-30、D1-30-Stop、MB、MB-Stop、MB-Gap 共用同一循环（只差 Q、β 与 implicit）。

- 网络、优化器、预训练与批序继承 V3（共享 MLP，AdamW，NN.batch_order(seed, epoch)）；各方法从同一份预训练状态复制并重置优化器；
- s = σ(z) − σ(z₀)；每批每档按该批 Bmax 取整得 B_q = (Bmax_批 × q)//100；软层传 C/d 与 B_q/d（d 为场景最高合法单价，跨批固定，
  全零取 1），硬层传原整数；不使用 V3 的 b_n × 批量；
- 损失 = 事实 BCE + α · mean_q[−S_q + β·relu(S_q − H_q − ε)²]；BCE 不按预算重复；每批只做一次 zero_grad、backward、step；
- H_q 由同批同分的 M3 硬分配器在 no_grad 下每批重算（不复用过期名单）；g、C、掩码均不反传。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from src.v3 import costs as K3
from src.v3 import neural as NN
from src.v3.errors import AcceptanceError
from src.v3.implicit import budget_layer, prob_diff
from src.v4 import fast_allocation as FA

F64 = torch.float64


def batch_budgets(C: np.ndarray, M: np.ndarray, qs: list[int]) -> dict[int, int]:
    bm = K3.bmax(C, M)
    return {int(q): bm * int(q) // 100 for q in qs}


def decision_train(init: dict[str, Any], X: np.ndarray, A: np.ndarray, Y: np.ndarray, g: np.ndarray, C: np.ndarray,
                   M: np.ndarray, ids: np.ndarray, *, Q: list[int], T: float, alpha: float, beta: float, epsilon: float,
                   implicit: bool, cfg: dict[str, Any], batch_size: int, seed: int, epochs: int, d: float) -> dict[str, Any]:
    model = NN.model_from_init(init)
    model.train()
    opt = NN.new_optimizer(model, cfg)
    Xt, At, Yt = NN._tensors(X, A, Y, init["std"])
    gt = torch.as_tensor(np.array(g, dtype=np.float64))
    Cint = np.asarray(C, dtype=np.int64)
    Cn = torch.as_tensor(Cint / float(d))
    Mt = torch.as_tensor(np.array(M, dtype=bool))
    ids = np.asarray(ids, dtype=np.int64)
    trace = []
    start = init["pretrain_epochs"]
    t0 = time.perf_counter()
    for ep in range(start, start + epochs):
        for bi, idx in enumerate(NN.batch_order(len(X), batch_size, seed, ep)):
            it = torch.as_tensor(idx)
            logits = model(Xt[it])
            bce = NN.factual_bce(logits, At[it], Yt[it])
            s = prob_diff(logits)
            Bq = batch_budgets(Cint[idx], np.asarray(M)[idx], Q)
            terms, rows_log = [], []
            for q in Q:
                out = budget_layer(s, Cn[it], Mt[it], Bq[q] / d, T, implicit=implicit)
                S = (out["p"] * gt[it]).sum(1).mean()
                with torch.no_grad():
                    r = FA.allocate(s.detach().numpy(), Cint[idx], np.asarray(M)[idx], Bq[q], ids[idx])
                    if r.status != "FEASIBLE":
                        raise AcceptanceError(f"训练批硬名单不可行（q={q}）")
                    H = gt[it][torch.arange(len(idx)), torch.as_tensor(r.actions)].mean()
                gap = S - H
                term = -S + beta * torch.relu(gap - epsilon).square() if beta > 0 else -S
                terms.append(term)
                Sv, Hv = float(S.detach()), float(H)
                coef = alpha * (-1.0 + 2.0 * beta * max(0.0, Sv - Hv - epsilon))
                with torch.no_grad():
                    soft_cost = float((out["p"].detach() * torch.as_tensor(Cint[idx], dtype=F64)).sum())
                rows_log.append({"epoch": ep, "batch": bi, "q": q, "status": out["status"], "lam0": out["lam0"],
                                 "D": out["D"], "residual": out["residual"], "B": Bq[q], "S": Sv, "H": Hv, "gap": Sv - Hv,
                                 "triggered": bool(beta > 0 and Sv - Hv - epsilon > 0), "reverse": bool(coef > 0),
                                 "soft_cost": soft_cost, "hard_cost": int(r.cost), "repair_rate": r.repair_rate})
            loss = bce + alpha * torch.stack(terms).mean()
            opt.zero_grad()
            loss.backward()
            gn = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
            opt.step()
            for rlog in rows_log:
                rlog["grad_norm"] = gn
                rlog["bce"] = float(bce.detach())
                rlog["loss"] = float(loss.detach())
            trace += rows_log
            if not np.isfinite(float(loss.detach())) or not np.isfinite(gn):
                raise AcceptanceError(f"首个非有限值：epoch {ep} batch {bi}（停该单元，保存最小复现）")
    model.eval()
    return {"model": model, "trace": trace, "seconds": round(time.perf_counter() - t0, 2)}


def scores(model: torch.nn.Module, std: dict[str, list[float]], X: np.ndarray) -> np.ndarray:
    """推理分 s = σ(z) − σ(z₀)；不复用训练 λ。"""
    return NN.scores(model, std, X)
