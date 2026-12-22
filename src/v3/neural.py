"""共享 MLP（B4-Neural 与 P1、D1 共用骨干）。

两层 ReLU 共享干（默认 64/32）+ K 个 logits；只在事实臂上算 BCE。AdamW，float64，CPU 固定线程。
流程：先训练 pretrain_epochs 轮得到共享起点（含 Train 拟合的标准化器），存 shared_init.pt；
B4-Neural、P1、两种 D1 都从同一起点复制、重置优化器，并以相同批序完成后 finetune_epochs 轮。
批序 = 由 (seed, epoch) 派生的确定性置换，与方法无关。评分 = sigmoid(logit_a) − sigmoid(logit_0)。
"""
from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

DTYPE = torch.float64
torch.set_num_threads(4)


class SharedMLP(nn.Module):
    def __init__(self, d: int, k: int, hidden: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(prev, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))


def fit_standardizer(X: np.ndarray) -> dict[str, list[float]]:
    mean, sd = X.mean(0), X.std(0)
    return {"mean": mean.tolist(), "scale": np.where(sd == 0, 1.0, sd).tolist()}


def apply_std(std: dict[str, list[float]], X: np.ndarray) -> torch.Tensor:
    return torch.as_tensor((X - np.asarray(std["mean"])) / np.asarray(std["scale"]), dtype=DTYPE)


def batch_order(n: int, batch_size: int, seed: int, epoch: int) -> list[np.ndarray]:
    perm = np.random.default_rng(np.random.SeedSequence((int(seed), int(epoch), 3107))).permutation(n)
    return [perm[i:i + batch_size] for i in range(0, n, batch_size)]


def factual_bce(logits: torch.Tensor, A: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    z = logits.gather(1, A.view(-1, 1)).squeeze(1)
    return nn.functional.binary_cross_entropy_with_logits(z, Y)


def new_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])


def train_epochs(model: nn.Module, Xt: torch.Tensor, A: torch.Tensor, Y: torch.Tensor, *, epochs: range,
                 cfg: dict[str, Any], seed: int, opt: torch.optim.Optimizer | None = None,
                 extra_loss: Callable[[nn.Module, np.ndarray, torch.Tensor], torch.Tensor] | None = None
                 ) -> tuple[torch.optim.Optimizer, list[dict[str, Any]]]:
    """按 (seed, epoch) 批序训练；extra_loss(model, idx, logits) 供 P1 / D1 追加决策损失。"""
    opt = opt or new_optimizer(model, cfg)
    hist = []
    model.train()
    for ep in epochs:
        tot, nb = 0.0, 0
        for idx in batch_order(len(Xt), cfg["batch_size"], seed, ep):
            it = torch.as_tensor(idx)
            logits = model(Xt[it])
            loss = factual_bce(logits, A[it], Y[it])
            if extra_loss is not None:
                loss = loss + extra_loss(model, idx, logits)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1)})
    model.eval()
    return opt, hist


def _tensors(X, a, y, std):
    return (apply_std(std, X), torch.as_tensor(np.array(a, dtype=np.int64), dtype=torch.long),
            torch.as_tensor(np.array(y, dtype=np.float64), dtype=DTYPE))


def pretrain(X: np.ndarray, a: np.ndarray, y: np.ndarray, *, k: int, cfg: dict[str, Any], seed: int, epochs: int
             ) -> dict[str, Any]:
    torch.manual_seed(seed)
    std = fit_standardizer(X)
    model = SharedMLP(X.shape[1], k, list(cfg["hidden"])).to(DTYPE)
    Xt, At, Yt = _tensors(X, a, y, std)
    _, hist = train_epochs(model, Xt, At, Yt, epochs=range(0, epochs), cfg=cfg, seed=seed)
    return {"state": copy.deepcopy(model.state_dict()), "std": std, "d": X.shape[1], "k": k,
            "hidden": list(cfg["hidden"]), "seed": seed, "pretrain_epochs": epochs, "history": hist}


def model_from_init(init: dict[str, Any]) -> SharedMLP:
    m = SharedMLP(init["d"], init["k"], init["hidden"]).to(DTYPE)
    m.load_state_dict(copy.deepcopy(init["state"]))
    m.eval()
    return m


def save_init(path: Path, init: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    torch.save(init, buf)
    data = buf.getvalue()
    from src.v3.run import atomic_write_bytes
    atomic_write_bytes(Path(path), data)
    return data


def load_init(path: Path) -> dict[str, Any]:
    return torch.load(Path(path), weights_only=False)


def finetune(init: dict[str, Any], X: np.ndarray, a: np.ndarray, y: np.ndarray, *, cfg: dict[str, Any], seed: int,
             epochs: int, extra_loss=None) -> tuple[SharedMLP, list[dict[str, Any]]]:
    """从共享起点复制、重置优化器，按相同批序继续训练 epochs 轮（批序 epoch 号接在预训练之后）。"""
    model = model_from_init(init)
    Xt, At, Yt = _tensors(X, a, y, init["std"])
    start = init["pretrain_epochs"]
    _, hist = train_epochs(model, Xt, At, Yt, epochs=range(start, start + epochs), cfg=cfg, seed=seed,
                           extra_loss=extra_loss)
    return model, hist


@torch.no_grad()
def scores(model: nn.Module, std: dict[str, list[float]], X: np.ndarray) -> np.ndarray:
    p = torch.sigmoid(model(apply_std(std, X))).numpy()
    return p - p[:, [0]]


@torch.no_grad()
def factual_logloss(model: nn.Module, std: dict[str, list[float]], X: np.ndarray, a: np.ndarray, y: np.ndarray) -> float:
    Xt, At, Yt = _tensors(X, a, y, std)
    return float(factual_bce(model(Xt), At, Yt))
