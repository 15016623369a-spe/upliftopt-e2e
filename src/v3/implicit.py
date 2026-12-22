"""M5 · 熵正则预算层的隐式微分（D1-Implicit）与只截断影子价格梯度的对照（D1-StopGrad）。

    p_i   = masked_softmax((s_i − λ C_i) / T)
    F     = Σ_i C_iᵀ p_i − B
    L_dec = −Σ_i p_iᵀ g_i / N
    J_i v = p_i ⊙ (v − p_iᵀ v) / T
    D     = Σ_i C_iᵀ J_i C_i                   (活跃内点 ∂F/∂λ = −D，故 dλ/ds_i = J_i C_i / D)
    ∂L_dec/∂s_i = −J_i (g_i − ρ C_i) / N,  ρ = Σ_i C_iᵀ J_i g_i / D

- 每个训练批共享一个 λ（预算按批人均 b × 批大小），不因显存拆预算；
- 最低总消耗 > B：不可行报错；= B：端点，只在各行最便宜的合法动作上做 softmax；F(0) ≤ 0：松弛，λ=0；
- 否则从 1 起倍增括根（≤60 次）、二分（≤100 次），再做有界牛顿修正；float64 稳定 softmax，禁用项为 −∞；
- 两分支共用前向；Implicit 用 λ = λ₀ + (F − F.detach()) / D.detach() 把 dλ/ds 接进计算图，StopGrad 固定 λ₀；
- D 近零时明确报错（查等成本、端点、低温与单位），不静默加常数；g、C、B、掩码都不反传。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.v3 import neural as NN
from src.v3.errors import AcceptanceError

F64 = torch.float64


def softmax_at(s: torch.Tensor, C: torch.Tensor, mask: torch.Tensor, lam: Any, T: float) -> torch.Tensor:
    return torch.softmax(((s - lam * C) / T).masked_fill(~mask, float("-inf")), dim=1)


def prob_diff(logits: torch.Tensor) -> torch.Tensor:
    """未校准概率差 s = σ(logit_a) − σ(logit_0)。"""
    p = torch.sigmoid(logits)
    return p - p[:, :1]


def decision_loss(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return -(p * g).sum() / p.shape[0]


def _validate(s, C, mask, B, T):
    if not (isinstance(T, (int, float)) and math.isfinite(T) and T > 0):
        raise AcceptanceError(f"温度 T 必须为有限正数，得到 {T}")
    if not math.isfinite(float(B)):
        raise AcceptanceError("预算必须有限")
    if s.shape != C.shape or s.shape != mask.shape or s.ndim != 2:
        raise AcceptanceError("s、C、掩码形状不一致")
    if not torch.isfinite(s.detach()).all() or not torch.isfinite(C).all():
        raise AcceptanceError("s 或 C 含非有限值")
    if (~mask).all(1).any():
        raise AcceptanceError("存在没有合法动作的空行")


def budget_layer(s: torch.Tensor, C: torch.Tensor, mask: torch.Tensor, B: float, T: float, *, implicit: bool = True,
                 max_doublings: int = 60, max_bisections: int = 100) -> dict[str, Any]:
    _validate(s, C, mask, B, T)
    B = float(B)
    tol = 1e-12 * max(1.0, abs(B))
    with torch.no_grad():
        sd = s.detach()
        cmin = torch.where(mask, C, torch.full_like(C, float("inf"))).min(1).values
        lmin = float(cmin.sum())

        def Fv(lam: float) -> float:
            return float((softmax_at(sd, C, mask, lam, T) * C).sum()) - B

        if lmin > B + tol:
            raise AcceptanceError(f"预算不可行：最低总消耗 {lmin:.6g} > B={B:.6g}")
        endpoint = abs(lmin - B) <= tol
        F0 = None if endpoint else Fv(0.0)
    if endpoint:                                                   # 只在各行最便宜的合法动作上做 softmax
        m_end = mask & (C == cmin[:, None])
        p = torch.softmax((s / T).masked_fill(~m_end, float("-inf")), dim=1)
        return {"p": p, "lam0": math.inf, "status": "endpoint", "residual": float((p.detach() * C).sum()) - B,
                "D": None, "iters": 0, "B": B}
    if F0 <= tol:                                                  # 松弛：λ=0，两分支梯度相同
        return {"p": softmax_at(s, C, mask, 0.0, T), "lam0": 0.0, "status": "slack", "residual": F0, "D": None,
                "iters": 1, "B": B}
    with torch.no_grad():
        lo, hi, it = 0.0, 1.0, 1
        f_hi = Fv(hi)
        for _ in range(max_doublings):
            if f_hi <= 0:
                break
            lo, hi = hi, hi * 2
            f_hi = Fv(hi)
            it += 1
        if f_hi > 0:
            raise AcceptanceError(f"求根失败：倍增 {max_doublings} 次仍超支")
        for _ in range(max_bisections):
            if hi - lo <= 1e-15 * hi:
                break
            mid = 0.5 * (lo + hi)
            if Fv(mid) > 0:
                lo = mid
            else:
                hi = mid
            it += 1
        lam, f = 0.5 * (lo + hi), Fv(0.5 * (lo + hi))
        for _ in range(5):                                         # 有界牛顿修正：dF/dλ = −D
            p = softmax_at(sd, C, mask, lam, T)
            cen = C - (p * C).sum(1, keepdim=True)
            Dv = float((p * cen.square()).sum()) / T
            if not (Dv > 0 and math.isfinite(Dv)):
                break
            cand = lam + f / Dv
            if not (lo <= cand <= hi):
                break
            fc = Fv(cand)
            it += 1
            if abs(fc) >= abs(f):
                break
            lam, f = cand, fc
            if abs(f) <= 1e-15 * max(1.0, abs(B)):
                break
        lam0 = lam
    if implicit:
        p0 = softmax_at(s, C, mask, lam0, T)
        F = (p0 * C).sum() - B
        center = C - (p0 * C).sum(1, keepdim=True)
        D = (p0 * center.square()).sum() / T
        spread = float((torch.where(mask, C, cmin[:, None]).max(1).values - cmin).square().sum()) / T
        if not torch.isfinite(D.detach()) or float(D.detach()) <= 1e-12 * max(spread, 1e-300):
            raise AcceptanceError(f"D={float(D.detach()):.3g} 近零：检查等成本、端点、低温度与成本单位（不静默加常数）")
        lam_t = lam0 + (F - F.detach()) / D.detach()
        p = softmax_at(s, C, mask, lam_t, T)
        Dval = float(D.detach())
    else:
        p = softmax_at(s, C, mask, lam0, T)
        with torch.no_grad():
            cen = C - (p * C).sum(1, keepdim=True)
            Dval = float((p * cen.square()).sum()) / T
    return {"p": p, "lam0": float(lam0), "status": "active", "residual": float(f), "D": Dval, "iters": it, "B": B}


def train_d1(init: dict[str, Any], X: np.ndarray, a: np.ndarray, y: np.ndarray, g: np.ndarray, Cn: np.ndarray,
             mask: np.ndarray, *, b_n: float, T: float, alpha: float, implicit: bool, cfg: dict[str, Any], seed: int,
             epochs: int) -> dict[str, Any]:
    """损失 BCE_事实 + α L_dec；从共享起点复制、重置优化器、按相同批序训练（与 B4-Neural 同步数）。"""
    model = NN.model_from_init(init)
    model.train()
    opt = NN.new_optimizer(model, cfg)
    Xt, At, Yt = NN._tensors(X, a, y, init["std"])
    gt = torch.as_tensor(np.array(g, dtype=np.float64))
    Ct = torch.as_tensor(np.array(Cn, dtype=np.float64))
    Mt = torch.as_tensor(np.array(mask, dtype=bool))
    trace = []
    start = init["pretrain_epochs"]
    for ep in range(start, start + epochs):
        for bi, idx in enumerate(NN.batch_order(len(X), cfg["batch_size"], seed, ep)):
            it = torch.as_tensor(idx)
            logits = model(Xt[it])
            bce = NN.factual_bce(logits, At[it], Yt[it])
            out = budget_layer(prob_diff(logits), Ct[it], Mt[it], b_n * len(idx), T, implicit=implicit)
            ld = decision_loss(out["p"], gt[it])
            loss = bce + alpha * ld
            opt.zero_grad()
            loss.backward()
            gn = float(torch.sqrt(sum((q.grad ** 2).sum() for q in model.parameters() if q.grad is not None)))
            opt.step()
            trace.append({"epoch": ep, "batch": bi, "status": out["status"], "lam0": out["lam0"],
                          "residual": out["residual"], "B": out["B"], "D": out["D"], "iters": out["iters"],
                          "bce": float(bce.detach()), "decision_loss": float(ld.detach()), "loss": float(loss.detach()),
                          "grad_norm": gn})
    model.eval()
    return {"model": model, "trace": trace}


@torch.no_grad()
def soft_policy(scores: np.ndarray, Cn: np.ndarray, mask: np.ndarray, B_n: float, T: float, batch: int | None = None
                ) -> tuple[np.ndarray, list[float]]:
    """推理诊断：整批（batch=None）或按训练批大小、各批共享一个 λ 的软策略。"""
    n = scores.shape[0]
    chunks = [np.arange(n)] if batch is None else [np.arange(i, min(i + batch, n)) for i in range(0, n, batch)]
    P = np.zeros_like(scores)
    lams = []
    for idx in chunks:
        out = budget_layer(torch.as_tensor(scores[idx]), torch.as_tensor(Cn[idx]), torch.as_tensor(mask[idx]),
                           B_n * len(idx) / n, T, implicit=False)
        P[idx] = out["p"].numpy()
        lams.append(out["lam0"])
    return P, lams


# ---------------------------------------------------------------- 梯度验收（阶段内留证）
def _num_grad(s, C, mask, B, T, g, implicit, eps=1e-5):
    lam_fixed = budget_layer(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(mask), B, T, implicit=False)["lam0"]
    num = np.zeros_like(s)
    for idx in np.ndindex(*s.shape):
        v = []
        for d in (eps, -eps):
            sp = s.copy()
            sp[idx] += d
            st = torch.as_tensor(sp)
            p = (budget_layer(st, torch.as_tensor(C), torch.as_tensor(mask), B, T, implicit=False)["p"] if implicit
                 else softmax_at(st, torch.as_tensor(C), torch.as_tensor(mask), lam_fixed, T))
            v.append(float(decision_loss(p, torch.as_tensor(g))))
        num[idx] = (v[0] - v[1]) / (2 * eps)
    return num


def _ana_grad(s, C, mask, B, T, g, implicit):
    st = torch.tensor(s, dtype=F64, requires_grad=True)
    out = budget_layer(st, torch.as_tensor(C), torch.as_tensor(mask), B, T, implicit=implicit)
    decision_loss(out["p"], torch.as_tensor(g)).backward()
    return st.grad.numpy(), out


def gradient_suite(seed: int = 0, n_points: int = 24) -> dict[str, Any]:
    """5B 全部检查：手算反例、前向相同、松弛一致、活跃正交、数值梯度（活跃 / 松弛各 n_points 个非切换点）、切换点、极端输入。"""
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}
    s, C, g, m = np.zeros((1, 2)), np.array([[0.0, 1.0]]), np.array([[0.0, 1.0]]), np.ones((1, 2), bool)
    gi, out = _ana_grad(s, C, m, 0.25, 1.0, g, True)
    gs, _ = _ana_grad(s, C, m, 0.25, 1.0, g, False)
    res["hand"] = {"p": out["p"].detach().numpy().tolist(), "lam": out["lam0"], "implicit": gi.tolist(), "stopgrad": gs.tolist(),
                   "pass": bool(np.allclose(gi, 0, atol=1e-12) and np.allclose(gs, [[0.1875, -0.1875]], atol=1e-12)
                                and abs(out["lam0"] - math.log(3)) < 1e-12)}

    def prob(n=5, k=3):
        s_ = rng.normal(0, 1, (n, k))
        C_ = rng.uniform(0, 1, (n, k))
        C_[:, 0] = 0
        return s_, C_, rng.normal(0, 1, (n, k)), np.ones((n, k), bool)

    s, C, g, m = prob(6)
    a = budget_layer(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(m), 0.2 * C.max(1).sum(), 0.5, implicit=True)
    b = budget_layer(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(m), 0.2 * C.max(1).sum(), 0.5, implicit=False)
    res["same_forward"] = {"pass": bool(torch.equal(a["p"], b["p"]) and a["lam0"] == b["lam0"])}
    gi, o = _ana_grad(s, C, m, float(C.max(1).sum()), 0.5, g, True)
    gs, _ = _ana_grad(s, C, m, float(C.max(1).sum()), 0.5, g, False)
    res["slack_equal"] = {"status": o["status"], "pass": bool(o["status"] == "slack" and np.array_equal(gi, gs))}
    orth = []
    for _ in range(10):
        s, C, g, m = prob(20, 4)
        lo = C.min(1).sum()
        gi, o = _ana_grad(s, C, m, float(lo + 0.2 * (C.mean(1).sum() - lo)), 0.5, g, True)
        orth.append(abs((C * gi).sum()) / (1 + np.abs(C * gi).sum()))
    res["active_orthogonal"] = {"max_rel": float(max(orth)), "pass": bool(max(orth) <= 1e-10)}
    for regime in ("active", "slack"):
        worst, done = 0.0, 0
        while done < n_points:
            s, C, g, m = prob()
            F0 = float((softmax_at(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(m), 0.0, 0.5).numpy() * C).sum())
            lo = C.min(1).sum()
            B = lo + 0.5 * (F0 - lo) if regime == "active" else F0 * 1.3 + 0.1
            if regime == "active" and F0 - B < 0.05:
                continue
            for imp in (True, False):
                ana, o = _ana_grad(s, C, m, B, 0.5, g, imp)
                num = _num_grad(s, C, m, B, 0.5, g, imp)
                worst = max(worst, float(np.max(np.abs(ana - num) / (1e-6 + 1e-4 * np.abs(num)))))
                if o["status"] != regime:
                    worst = math.inf
            done += 1
        res[f"numeric_{regime}"] = {"points": done, "worst_error_over_bound": worst, "pass": bool(worst <= 1.0)}
    s, C, g, m = prob(6)
    F0 = float((softmax_at(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(m), 0.0, 0.5).numpy() * C).sum())
    at = budget_layer(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(m), F0, 0.5)
    below = budget_layer(torch.as_tensor(s), torch.as_tensor(C), torch.as_tensor(m), F0 - 1e-9, 0.5)
    res["switching"] = {"at": at["status"], "below": below["status"],
                        "pass": bool(at["status"] == "slack" and below["status"] == "active"
                                     and torch.allclose(at["p"], below["p"], atol=1e-7))}
    ext: dict[str, str] = {}
    sm = torch.as_tensor(rng.normal(size=(3, 3)))
    mk = torch.ones((3, 3), dtype=torch.bool)
    eq = torch.full((3, 3), 0.5, dtype=F64)
    Cc = torch.tensor([[0, 1, 0.5]] * 3, dtype=F64)
    cases = {"equal_costs_slack": lambda: budget_layer(sm, eq, mk, 2.0, 0.5)["status"],
             "equal_costs_endpoint": lambda: budget_layer(sm, eq, mk, 1.5, 0.5)["status"],
             "equal_costs_infeasible": lambda: budget_layer(sm, eq, mk, 1.0, 0.5)["status"],
             "min_feasible_budget": lambda: budget_layer(sm, Cc, mk, 0.0, 0.5)["status"],
             "large_scores": lambda: budget_layer(sm * 1e6, Cc, mk, 0.3, 0.5)["status"],
             "low_temperature": lambda: budget_layer(sm.clone().requires_grad_(True), Cc, mk, 0.3, 1e-6)["status"],
             "non_finite": lambda: budget_layer(torch.where(mk, sm, sm) * float("nan"), Cc, mk, 0.3, 0.5)["status"],
             "empty_row": lambda: budget_layer(sm, Cc, torch.zeros((3, 3), dtype=torch.bool), 0.3, 0.5)["status"],
             "zero_temperature": lambda: budget_layer(sm, Cc, mk, 0.3, 0.0)["status"]}
    for name, fn in cases.items():
        try:
            ext[name] = fn()
        except AcceptanceError as e:
            ext[name] = f"rejected: {e}"
    want_reject = ("equal_costs_infeasible", "non_finite", "empty_row", "zero_temperature")
    ok = (ext["equal_costs_slack"] == "slack" and ext["equal_costs_endpoint"] == "endpoint"
          and ext["min_feasible_budget"] == "endpoint" and ext["large_scores"] == "active"
          and all(ext[k].startswith("rejected") for k in want_reject))
    res["extreme"] = {"cases": ext, "pass": bool(ok)}
    res["all_pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict) and "pass" in v)
    return res
