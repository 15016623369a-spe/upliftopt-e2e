"""B4-Tree：先预测后优化的树模型候选（与公共估计器分开训练、分开存档）。

- 概率头：逐臂 LightGBM 预测访问概率，评分 = p_a − p_0；Model Valid 早停，看事实 logloss；
- DR 回归头：对 Train 的 OOF 伪结果 g[:,a]（a≥1）逐臂回归，评分 = [0, ĝ_1, …]；Model Valid 早停，看验证伪结果 MSE。
默认 31 叶、学习率 0.05、最多 300 轮、早停 30 轮（见配置 training.pto.lgbm）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.v3.crossfit import BoosterModel, fit_arm


@dataclass
class TreeHead:
    name: str
    models: list[Any]                 # 概率头：K 个；DR 头：K−1 个（a≥1）
    kind: str
    info: dict[str, Any] = field(default_factory=dict)

    def scores(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "probability":
            p = np.stack([m.predict(X) for m in self.models], 1)
            return p - p[:, [0]]
        g = np.stack([m.predict(X) for m in self.models], 1)
        return np.hstack([np.zeros((len(X), 1)), g])

    def model_strings(self) -> list[str]:
        return [m.to_string() for m in self.models]


def fit_prob_head(X: np.ndarray, a: np.ndarray, y: np.ndarray, Xv: np.ndarray, av: np.ndarray, yv: np.ndarray, *,
                  k: int, params: dict[str, Any], seed: int, smoothing: float = 0.5) -> TreeHead:
    models, infos = [], []
    for arm in range(k):
        m, info = fit_arm(X[a == arm], y[a == arm], Xv[av == arm], yv[av == arm], params, seed, smoothing,
                          np.flatnonzero(a == arm))
        models.append(m)
        infos.append(info | {"arm": arm})
    n = sum(i["n_valid"] for i in infos)
    ll = sum(i["valid_logloss"] * i["n_valid"] for i in infos) / n
    return TreeHead("B4-Tree/probability", models, "probability",
                    {"metric": "factual_logloss", "valid_metric": float(ll), "arms": infos})


def fit_dr_head(X: np.ndarray, g: np.ndarray, Xv: np.ndarray, gv: np.ndarray, *, k: int, params: dict[str, Any],
                seed: int) -> TreeHead:
    import lightgbm as lgb

    lp = {"objective": "regression", "metric": "l2", "learning_rate": params["learning_rate"],
          "num_leaves": params["num_leaves"], "min_child_samples": params["min_child_samples"], "seed": seed,
          "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1}
    models, infos, mse = [], [], []
    for arm in range(1, k):
        b = lgb.train(lp, lgb.Dataset(X, g[:, arm]), num_boost_round=params["max_rounds"],
                      valid_sets=[lgb.Dataset(Xv, gv[:, arm])],
                      callbacks=[lgb.early_stopping(params["early_stopping"], verbose=False)])
        best = b.best_iteration or params["max_rounds"]
        m = BoosterModel(b, best)
        e = float(np.mean((m.predict(Xv) - gv[:, arm]) ** 2))
        mse.append(e)
        models.append(m)
        infos.append({"arm": arm, "best_iteration": int(best), "valid_mse": e,
                      "model_sha256": hashlib.sha256(m.to_string().encode()).hexdigest()})
    return TreeHead("B4-Tree/dr_regression", models, "dr_regression",
                    {"metric": "pseudo_outcome_mse", "valid_metric": float(np.mean(mse)), "arms": infos})
