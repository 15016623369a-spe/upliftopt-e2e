"""P1 · 直接优化折外策略价值（原始–对偶更新）。

同容量共享 MLP 输出偏好 logits z，p = masked_softmax(z / T)。乘子 ν 从 0 开始，训练批人均预算 b = B / N。
每批先用当前 ν 下降网络损失，再用本次前向、已脱离计算图的超支更新乘子：

    E = mean_i Σ_a p[i,a] C[i,a] − b
    L = −mean_i Σ_a p[i,a] g[i,a] + ν E
    ν ← max(0, ν + η E)

- 前向里不求批内最优价格；只优化决策目标（不加事实 BCE）；g 为 M2 的 Train OOF 伪结果，不进入网络输入；
- C、b 同除场景固定最大点数（η 按此归一）；每个场景、预算和种子都从共享起点重置参数与优化器，按相同批序训练；
- 部署：z − z_参照 作偏好分交 M3 分配器，不扣 νC；logit 不能解释为访问率。
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.v3 import neural as NN


def masked_softmax(z: torch.Tensor, mask: torch.Tensor, T: float) -> torch.Tensor:
    return torch.softmax((z / T).masked_fill(~mask, float("-inf")), dim=1)


def p1_loss(p: torch.Tensor, g: torch.Tensor, Cn: torch.Tensor, b_n: float, nu: float) -> tuple[torch.Tensor, torch.Tensor]:
    E = (p * Cn).sum(1).mean() - b_n
    V = (p * g).sum(1).mean()
    return -V + nu * E, E


def nu_update(nu: float, E: float, eta: float) -> float:
    return max(0.0, float(nu) + float(eta) * float(E))


def step(model: torch.nn.Module, opt: torch.optim.Optimizer, Xb: torch.Tensor, gb: torch.Tensor, Cb: torch.Tensor,
         mb: torch.Tensor, *, b_n: float, nu: float, T: float, eta: float) -> tuple[float, dict[str, Any]]:
    z = model(Xb)
    p = masked_softmax(z, mb, T)
    L, E = p1_loss(p, gb, Cb, b_n, nu)
    opt.zero_grad()
    L.backward()
    gn = float(torch.sqrt(sum((q.grad ** 2).sum() for q in model.parameters() if q.grad is not None)))
    opt.step()
    e = float(E.detach())
    new = nu_update(nu, e, eta)
    with torch.no_grad():
        ent = float(-(p * torch.log(p.clamp_min(1e-300))).sum(1).mean())
        val = float((p * gb).sum(1).mean())
    return new, {"loss": float(L.detach()), "E": e, "value": val, "entropy": ent, "grad_norm": gn,
                 "nu_before": float(nu), "nu_after": new}


def train_p1(init: dict[str, Any], X: np.ndarray, g: np.ndarray, Cn: np.ndarray, mask: np.ndarray, *, b_n: float,
             T: float, eta: float, cfg: dict[str, Any], seed: int, epochs: int) -> dict[str, Any]:
    model = NN.model_from_init(init)
    model.train()
    opt = NN.new_optimizer(model, cfg)
    Xt = NN.apply_std(init["std"], X)
    gt = torch.as_tensor(np.array(g, dtype=np.float64))
    Ct = torch.as_tensor(np.array(Cn, dtype=np.float64))
    Mt = torch.as_tensor(np.array(mask, dtype=bool))
    nu, trace = 0.0, []
    start = init["pretrain_epochs"]
    for ep in range(start, start + epochs):
        for bi, idx in enumerate(NN.batch_order(len(X), cfg["batch_size"], seed, ep)):
            it = torch.as_tensor(idx)
            nu, info = step(model, opt, Xt[it], gt[it], Ct[it], Mt[it], b_n=b_n, nu=nu, T=T, eta=eta)
            trace.append({"epoch": ep, "batch": bi, **info})
    model.eval()
    return {"model": model, "nu": nu, "trace": trace}


@torch.no_grad()
def logits(model: torch.nn.Module, std: dict[str, list[float]], X: np.ndarray) -> np.ndarray:
    return model(NN.apply_std(std, X)).numpy()


def preference_scores(model: torch.nn.Module, std: dict[str, list[float]], X: np.ndarray) -> np.ndarray:
    z = logits(model, std, X)
    return z - z[:, [0]]


def native_argmax(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """不考虑预算的原生 argmax（合法动作内，并列取低序号）。"""
    return np.where(mask, scores, -np.inf).argmax(1).astype(np.int64)


def save_model(path: Path, model: torch.nn.Module) -> bytes:
    from src.v3.run import atomic_write_bytes
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    atomic_write_bytes(Path(path), buf.getvalue())
    return buf.getvalue()


def load_model(path: Path, init: dict[str, Any]) -> torch.nn.Module:
    m = NN.model_from_init(init)
    m.load_state_dict(torch.load(Path(path), weights_only=True))
    m.eval()
    return m
