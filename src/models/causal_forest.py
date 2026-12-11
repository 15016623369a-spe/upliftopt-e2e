"""因果森林：econml.dml.CausalForestDML（Honest 分裂 + DML 残差化），nuisance 用同一套调优 LightGBM。

超大样本下 GRF 的拟合时间随样本近似线性增长、预测随“样本 × 树数”增长，因此：
- 训练集按 (T, Y) 联合分层子抽样到 cf_max_train 行（比例与耗时如实写入 model_training.json）；
- 另在若干更小规模上计时，给出耗时-样本量缩放曲线；
- 预测分块进行，控制峰值内存。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.data.splitter import joint_strata_key
from src.models.lgbm_base import LGBMSpec, _estimator


def _subsample(t: np.ndarray, y: np.ndarray, n: int, seed: int, binary_y: bool = True) -> np.ndarray:
    if n >= len(t):
        return np.arange(len(t))
    key = joint_strata_key(t, y if binary_y else np.zeros_like(t))
    rng = np.random.default_rng(seed)
    parts = [rng.choice(np.flatnonzero(key == k), int(round((key == k).sum() * n / len(t))), replace=False)
             for k in np.unique(key)]
    return np.sort(np.concatenate(parts))


class CausalForestModel:
    name = "causal_forest"

    def __init__(self, spec: LGBMSpec, nuisance_iter: int, params: dict[str, Any], max_train: int,
                 task: str = "binary") -> None:
        self.spec = spec
        self.nuisance_iter = max(int(nuisance_iter), 10)
        self.params = params
        self.max_train = int(max_train)
        self.task = task
        self.info: dict[str, Any] = {}

    def _make(self, n_train: int):
        from econml.dml import CausalForestDML

        p = self.params
        model_y = _estimator(self.spec, "regression", self.nuisance_iter)       # E[Y|X]（二元 Y 亦按回归）
        model_t = _estimator(self.spec, "binary", self.nuisance_iter)           # P(T=1|X)
        leaf = max(20, int(p["min_samples_leaf_frac"] * n_train))
        return CausalForestDML(model_y=model_y, model_t=model_t, discrete_treatment=True, cv=int(p["cv"]),
                               n_estimators=int(p["n_estimators"]), min_samples_leaf=leaf,
                               max_depth=p.get("max_depth"), max_samples=float(p["max_samples"]),
                               honest=bool(p["honest"]), inference=False, n_jobs=self.spec.n_jobs,
                               random_state=self.spec.seed), leaf

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, X_val=None, t_val=None, y_val=None,
            nuisance=None) -> "CausalForestModel":
        idx = _subsample(t, y, self.max_train, self.spec.seed, binary_y=self.task == "binary")
        est, leaf = self._make(len(idx))
        t0 = time.perf_counter()
        est.fit(y[idx].astype(float), t[idx].astype(int), X=X[idx])
        self.est = est
        self.info.update({"n_train_available": int(len(y)), "n_train_used": int(len(idx)),
                          "subsample_ratio": float(len(idx) / len(y)), "min_samples_leaf": leaf,
                          "fit_seconds": round(time.perf_counter() - t0, 2), "nuisance_iter": self.nuisance_iter,
                          **{k: v for k, v in self.params.items() if k != "predict_chunk"}})
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        chunk = int(self.params.get("predict_chunk", 500000))
        t0 = time.perf_counter()
        out = np.concatenate([self.est.effect(X[i:i + chunk]).ravel() for i in range(0, len(X), chunk)])
        self.info.setdefault("predict_seconds", {})[str(len(X))] = round(time.perf_counter() - t0, 2)
        return out

    def time_scaling(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, sizes: list[int]) -> list[dict[str, float]]:
        """在更小规模上重新拟合计时，得到耗时-样本量缩放曲线（与主拟合一起报告）。"""
        rows = []
        for n in sizes:
            if n >= len(y):
                continue
            idx = _subsample(t, y, n, self.spec.seed + 1, binary_y=self.task == "binary")
            est, _ = self._make(len(idx))
            t0 = time.perf_counter()
            est.fit(y[idx].astype(float), t[idx].astype(int), X=X[idx])
            rows.append({"n_train": int(len(idx)), "fit_seconds": round(time.perf_counter() - t0, 2)})
        return rows

    @property
    def seconds(self) -> float:
        return float(self.info.get("fit_seconds", 0.0))
