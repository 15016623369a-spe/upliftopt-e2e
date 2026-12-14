"""深度因果模型：DragonNet（Shi, Blei & Veitch, NeurIPS 2019），PyTorch 实现。

架构：共享表征 Φ(x)（3 层 Linear + LayerNorm + ELU + Dropout）→ 三个头
    Q0(x) = E[Y|X, T=0] 的 logit，Q1(x) = E[Y|X, T=1] 的 logit，e(x) = P(T=1|X) 的 logit。
损失：L = BCE(y, Q_t(x)) + α·BCE(t, e(x)) + β·L_treg
    靶向正则（Targeted Regularization）：q̃ = Q_t + ε·H(t, x)，H = t/ê - (1-t)/(1-ê)（ê 裁剪到 [0.05, 0.95]），
    L_treg = mean((y - q̃)²)，ε 为可学习标量。倾向得分头让表征只保留与处理分配相关的信息，靶向正则让
    Q 的组合满足 AIPW 估计方程，从而在 e(X) 非恒定（Criteo 子实验拼接）时减小 ATE 偏差。
τ̂(x) = σ(Q1) - σ(Q0)。

防穿越：特征分位截断与标准化只在 Train 上拟合，Valid / Test 只 transform；早停只看 Valid Qini，Test 不参与。
MPS / CUDA 上的浮点运算不保证逐位可复现（PyTorch 已知限制），种子只锁定初始化与批次顺序。
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from src.metrics.uplift_metrics import compute_qini_coefficient
from src.utils.reproducibility import peak_rss_gb


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class FeaturePreprocessor:
    """分位截断 + 标准化，统计量只来自 Train。"""
    q_low: float = 0.005
    q_high: float = 0.995
    stats: dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, X: np.ndarray) -> "FeaturePreprocessor":
        lo, hi = np.quantile(X, [self.q_low, self.q_high], axis=0)
        Xc = np.clip(X, lo, hi)
        sd = Xc.std(axis=0)
        self.stats = {"lo": lo, "hi": hi, "mean": Xc.mean(axis=0), "std": np.where(sd > 0, sd, 1.0)}
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        s = self.stats
        return ((np.clip(X, s["lo"], s["hi"]) - s["mean"]) / s["std"]).astype(np.float32)


class DragonNetModule(nn.Module):
    def __init__(self, d_in: int, hidden: int = 200, head_hidden: int = 100, dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = d_in
        for _ in range(3):
            layers += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.ELU(), nn.Dropout(dropout)]
            width = hidden
        self.rep = nn.Sequential(*layers)

        def head() -> nn.Sequential:
            return nn.Sequential(nn.Linear(hidden, head_hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(head_hidden, head_hidden), nn.ELU(), nn.Linear(head_hidden, 1))
        self.q0, self.q1 = head(), head()
        self.e_head = nn.Linear(hidden, 1)
        self.epsilon = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.rep(x)
        return self.q0(z).squeeze(-1), self.q1(z).squeeze(-1), self.e_head(z).squeeze(-1)


def dragonnet_loss(y: torch.Tensor, t: torch.Tensor, q0: torch.Tensor, q1: torch.Tensor, e_logit: torch.Tensor,
                   epsilon: torch.Tensor, alpha: float, beta: float, clip: tuple[float, float]) -> tuple[torch.Tensor, dict]:
    """返回 (总损失, 各分项)。q0 / q1 / e_logit 均为 logit。"""
    bce = nn.functional.binary_cross_entropy_with_logits
    l_out = bce(torch.where(t > 0.5, q1, q0), y)
    l_prop = bce(e_logit, t)
    e = torch.sigmoid(e_logit).clamp(*clip)
    q_t = t * torch.sigmoid(q1) + (1 - t) * torch.sigmoid(q0)
    h = t / e - (1 - t) / (1 - e)                              # clever covariate
    l_treg = torch.mean((y - (q_t + epsilon * h)) ** 2)
    total = l_out + alpha * l_prop + beta * l_treg
    return total, {"outcome": float(l_out.detach()), "propensity": float(l_prop.detach()), "treg": float(l_treg.detach())}


class DragonNet:
    """与元学习器相同的接口：fit(X, t, y, X_val, t_val, y_val) / predict(X) → τ̂。"""
    name = "dragonnet"

    def __init__(self, params: dict[str, Any], seed: int = 42) -> None:
        self.p = dict(params)
        self.seed = seed
        self.prep = FeaturePreprocessor(*self.p.get("quantile_clip", (0.005, 0.995)))
        self.device = pick_device(self.p.get("device", "auto"))
        self.info: dict[str, Any] = {}

    # ------------------------------------------------------------ 训练
    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, X_val: np.ndarray, t_val: np.ndarray,
            y_val: np.ndarray, nuisance=None) -> "DragonNet":
        p = self.p
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        t0 = time.perf_counter()
        self.prep.fit(X)
        Xd = torch.from_numpy(self.prep.transform(X)).to(self.device)
        td = torch.from_numpy(np.asarray(t, dtype=np.float32)).to(self.device)
        yd = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(self.device)
        Xv = self.prep.transform(X_val)
        crit = str(p.get("early_stopping", "loss"))          # loss：Model Valid 上的训练目标；qini：旧口径（与冠军选择共用指标，会偏乐观）
        if crit not in ("loss", "qini"):
            raise ValueError(f"未知早停口径 {crit}")
        self.net = DragonNetModule(X.shape[1], int(p["hidden"]), int(p["head_hidden"]), float(p["dropout"])).to(self.device)
        bs, n = int(p["batch_size"]), len(y)
        steps = max(1, int(np.ceil(n / bs)))
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(p["max_epochs"]) * steps)
        clip = tuple(p["clip"])
        best, best_state, bad, history = -np.inf, None, 0, []
        for epoch in range(1, int(p["max_epochs"]) + 1):
            te = time.perf_counter()
            self.net.train()
            perm = torch.randperm(n, generator=gen).to(self.device)
            agg = {"loss": 0.0, "outcome": 0.0, "propensity": 0.0, "treg": 0.0}
            for i in range(steps):
                idx = perm[i * bs:(i + 1) * bs]
                q0, q1, el = self.net(Xd[idx])
                loss, parts = dragonnet_loss(yd[idx], td[idx], q0, q1, el, self.net.epsilon,
                                             float(p["alpha"]), float(p["beta"]), clip)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                agg["loss"] += float(loss.detach())
                for k, v in parts.items():
                    agg[k] += v
            vq = compute_qini_coefficient(y_val, t_val, self._tau(Xv))
            vl = self._valid_loss(Xv, t_val, y_val, clip)
            history.append({"epoch": epoch, "valid_qini": vq, "valid_loss": vl, "seconds": round(time.perf_counter() - te, 2),
                            **{k: v / steps for k, v in agg.items()}, "epsilon": float(self.net.epsilon.detach())})
            score = -vl if crit == "loss" else vq
            if score > best:
                best, best_state, bad = score, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= int(p["patience"]):
                    break
        self.net.load_state_dict(best_state)
        key = (lambda h: -h["valid_loss"]) if crit == "loss" else (lambda h: h["valid_qini"])
        best_h = max(history, key=key)
        self.info = {"device": str(self.device), "n_train": n, "epochs_run": len(history), "early_stopping": f"model_valid_{crit}",
                     "best_epoch": int(best_h["epoch"]), "best_valid_qini": float(best_h["valid_qini"]),
                     "best_valid_loss": float(best_h["valid_loss"]), "train_seconds": round(time.perf_counter() - t0, 2),
                     "peak_rss_gb": round(peak_rss_gb(), 3), "history": history,
                     "n_parameters": int(sum(q.numel() for q in self.net.parameters())),
                     "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()},
                     "preprocessing": "Train 上拟合分位截断 + 标准化，Valid/Test 只 transform"}
        self.seconds = self.info["train_seconds"]
        return self

    @torch.no_grad()
    def _valid_loss(self, Xp: np.ndarray, t: np.ndarray, y: np.ndarray, clip, batch: int = 262144) -> float:
        """验证集上的训练目标（关闭 dropout），按样本数加权平均。"""
        self.net.eval()
        p, tot, n = self.p, 0.0, len(y)
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            q0, q1, el = self.net(torch.from_numpy(Xp[sl]).to(self.device))
            loss, _ = dragonnet_loss(torch.from_numpy(np.asarray(y[sl], dtype=np.float32)).to(self.device),
                                     torch.from_numpy(np.asarray(t[sl], dtype=np.float32)).to(self.device), q0, q1, el,
                                     self.net.epsilon, float(p["alpha"]), float(p["beta"]), clip)
            tot += float(loss) * len(y[sl])
        return tot / n

    # ------------------------------------------------------------ 推理
    @torch.no_grad()
    def _heads(self, Xp: np.ndarray, batch: int = 262144) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.net.eval()
        outs = [[], [], []]
        for i in range(0, len(Xp), batch):
            q0, q1, el = self.net(torch.from_numpy(Xp[i:i + batch]).to(self.device))
            for o, v in zip(outs, (q0, q1, el)):
                o.append(torch.sigmoid(v).float().cpu().numpy())
        return tuple(np.concatenate(o).astype(np.float64) for o in outs)

    def _tau(self, Xp: np.ndarray) -> np.ndarray:
        m0, m1, _ = self._heads(Xp)
        return m1 - m0

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        tau = self._tau(self.prep.transform(X))
        sec = time.perf_counter() - t0
        self.info.setdefault("inference", {})[str(len(X))] = {"seconds": round(sec, 3),
                                                             "rows_per_second": round(len(X) / max(sec, 1e-9))}
        return tau

    def predict_propensity(self, X: np.ndarray) -> np.ndarray:
        return self._heads(self.prep.transform(X))[2]
