"""错误业务基线：传统响应模型 P(Y=1|X)。

按“预测转化率最高”投放会优先触达“不发券也会转化”的自然转化人群（Sure Things），
其补贴是浪费的；与 Uplift 模型对比可量化这部分浪费。默认只在处理组上拟合（业务上常见：
用历史上收到过营销的人训练响应模型），可在 config 中改为全量。
"""
from __future__ import annotations

import numpy as np

from src.models.lgbm_base import FitResult, LGBMSpec, fit_lgbm


class ResponseModel:
    name = "response"

    def __init__(self, spec: LGBMSpec, train_on: str = "treated", task: str = "binary") -> None:
        if train_on not in ("treated", "all"):
            raise ValueError("train_on 只能是 treated / all")
        self.spec, self.train_on, self.task = spec, train_on, task
        self.fit_: FitResult | None = None

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, X_val: np.ndarray, t_val: np.ndarray,
            y_val: np.ndarray, nuisance=None) -> "ResponseModel":
        m, mv = (t == 1, t_val == 1) if self.train_on == "treated" else (np.ones_like(t, bool), np.ones_like(t_val, bool))
        self.fit_ = fit_lgbm(X[m], y[m], self.spec, self.task, X_val[mv], y_val[mv])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回预测响应率（作为“投放优先级”得分，而非增益）。"""
        return self.fit_.predict(X)

    @property
    def info(self) -> dict:
        return {"train_on": self.train_on, "best_iter": self.fit_.best_iter, "seconds": self.fit_.seconds,
                "n_train": self.fit_.n_train}
