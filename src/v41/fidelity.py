"""V4.1 探索：按保真度定温度的决策训练（方案见 docs/v41/fidelity_dev_plan.md）。

保真度 ρ(T) = 松弛策略价值 ÷ 硬名单价值，两者都用模型当前分数计价，不接触标签或真值。每个预算档各自找使 ρ(T) = 目标的 T，
每轮开始时用固定的一批训练行重算。损失 = BCE + α·各预算档平均(−S)，价格不求梯度；α = 0 时与 B4-Neural 逐位相同。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.v3 import neural as NN
from src.v3.implicit import budget_layer, prob_diff
from src.v4 import fast_allocation as FA

T_MIN, T_MAX = 1e-3, 1.0


def fidelity(s: np.ndarray, C: np.ndarray, B: int, d: float, T: float, hard: float) -> float:
    """松弛策略价值 ÷ 硬名单价值（都按 s 计价）。"""
    out = budget_layer(torch.as_tensor(s), torch.as_tensor(C / d), torch.ones(s.shape, dtype=torch.bool), B / d, T, implicit=False)
    return float((out["p"].numpy() * s).sum()) / hard


def calibrate(s: np.ndarray, C: np.ndarray, ids: np.ndarray, B: int, d: float, target: float) -> float:
    """在 [T_MIN, T_MAX] 上对 log T 二分，取保真度不低于 target 的最高温度；硬名单价值不为正时用 T_MAX。"""
    r = FA.allocate(s, C, np.ones(C.shape, bool), int(B), ids)
    hard = float(s[np.arange(len(s)), r.actions].sum())
    if hard <= 0 or fidelity(s, C, B, d, T_MAX, hard) >= target:
        return T_MAX
    if fidelity(s, C, B, d, T_MIN, hard) < target:
        return T_MIN
    lo, hi = math.log(T_MIN), math.log(T_MAX)
    for _ in range(14):
        mid = (lo + hi) / 2
        if fidelity(s, C, B, d, math.exp(mid), hard) >= target:
            lo = mid
        else:
            hi = mid
    return math.exp(lo)


def train(init: dict[str, Any], X: np.ndarray, A: np.ndarray, Y: np.ndarray, g: np.ndarray, C: np.ndarray, ids: np.ndarray, *,
          Q: list[int], alpha: float, cfg: dict[str, Any], seed: int, d: float, T: float | None = None, target: float | None = None,
          probe: int = 8192) -> dict[str, Any]:
    """T 给定为固定温度；target 给定为按保真度定温度。返回模型与每轮各档的温度、保真度。"""
    if (T is None) == (target is None):
        raise ValueError("T 与 target 必须且只能给一个")
    model = NN.model_from_init(init)
    model.train()
    opt = NN.new_optimizer(model, cfg)
    Xt, At, Yt = NN._tensors(X, A, Y, init["std"])
    gt, Cn = torch.as_tensor(np.array(g, dtype=np.float64)), torch.as_tensor(C / d)
    ones = torch.ones(C.shape, dtype=torch.bool)
    top = C.max(1)
    pr = np.sort(np.random.default_rng(np.random.SeedSequence((int(seed), 4111))).permutation(len(X))[:probe])
    log = []
    for ep in range(init["pretrain_epochs"], init["pretrain_epochs"] + cfg["finetune_epochs"]):
        temps = {}
        for q in Q:
            if T is not None:
                temps[q] = T
            else:
                with torch.no_grad():
                    sp = prob_diff(model(Xt[torch.as_tensor(pr)])).numpy()
                temps[q] = calibrate(sp, C[pr], ids[pr], int(top[pr].sum()) * q // 100, d, target)
            log.append({"epoch": ep, "q": q, "T": temps[q]})
        for idx in NN.batch_order(len(X), cfg["batch_size"], seed, ep):
            it = torch.as_tensor(idx)
            logits = model(Xt[it])
            loss = NN.factual_bce(logits, At[it], Yt[it])
            if alpha > 0:
                s = prob_diff(logits)
                bm = int(top[idx].sum())
                S = [(budget_layer(s, Cn[it], ones[it], (bm * q // 100) / d, temps[q], implicit=False)["p"] * gt[it]).sum(1).mean() for q in Q]
                loss = loss - alpha * torch.stack(S).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError(f"非有限损失：epoch {ep}")
    model.eval()
    return {"model": model, "temps": log}
