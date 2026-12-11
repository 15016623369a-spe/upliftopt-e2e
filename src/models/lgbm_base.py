"""所有学习器共用的 LightGBM 底座：统一参数、Valid 早停与网格调参（控制变量、公平比较）。"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace
from typing import Any

import lightgbm as lgb
import numpy as np

from src.data.splitter import joint_strata_key


@dataclass(frozen=True)
class LGBMSpec:
    params: dict[str, Any]                  # 树参数（num_leaves、min_child_samples、学习率等）
    n_estimators: int = 3000
    early_stopping_rounds: int = 50
    seed: int = 42
    n_jobs: int = 8
    fixed_iter: int | None = None           # 无验证集时使用的固定迭代数（如因果森林的 nuisance）

    def with_params(self, **kw: Any) -> "LGBMSpec":
        return replace(self, params={**self.params, **kw})


def spec_from_config(cfg: dict, tuned: dict[str, Any] | None = None) -> LGBMSpec:
    base = dict(cfg["lgbm"]["base"])
    n_est = int(base.pop("n_estimators"))
    params = base | (tuned or {})
    return LGBMSpec(params=params, n_estimators=n_est, early_stopping_rounds=int(cfg["lgbm"]["early_stopping_rounds"]),
                    seed=int(cfg["seed"]), n_jobs=int(cfg["runtime"]["n_jobs"]))


def _estimator(spec: LGBMSpec, task: str, n_estimators: int) -> lgb.LGBMModel:
    kw = dict(spec.params, n_estimators=n_estimators, random_state=spec.seed, n_jobs=spec.n_jobs,
              verbose=-1, deterministic=True, force_col_wise=True)
    return lgb.LGBMClassifier(**kw) if task == "binary" else lgb.LGBMRegressor(**kw)


@dataclass
class FitResult:
    model: lgb.LGBMModel
    task: str
    best_iter: int
    valid_score: float | None
    seconds: float
    n_train: int

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.task == "binary":
            return self.model.predict_proba(X, num_iteration=self.best_iter)[:, 1]
        return self.model.predict(X, num_iteration=self.best_iter)


def fit_lgbm(X: np.ndarray, y: np.ndarray, spec: LGBMSpec, task: str,
             X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> FitResult:
    """task='binary'（logloss）或 'regression'（L2）。给定验证集则早停，只用 Valid 决定迭代数。"""
    t0 = time.perf_counter()
    if X_val is not None and len(X_val) > 0:
        est = _estimator(spec, task, spec.n_estimators)
        metric = "binary_logloss" if task == "binary" else "l2"
        est.fit(X, y, eval_X=(X_val,), eval_y=(y_val,), eval_metric=metric,
                callbacks=[lgb.early_stopping(spec.early_stopping_rounds, verbose=False), lgb.log_evaluation(0)])
        best = int(est.best_iteration_ or spec.n_estimators)
        score = float(est.best_score_["valid_0"][metric])
    else:
        if spec.fixed_iter is None:
            raise ValueError("无验证集时必须给定 fixed_iter")
        est = _estimator(spec, task, spec.fixed_iter)
        est.fit(X, y)
        best, score = spec.fixed_iter, None
    return FitResult(est, task, max(best, 1), score, time.perf_counter() - t0, len(y))


def tune_base_params(X: np.ndarray, t: np.ndarray, y: np.ndarray, X_val: np.ndarray, t_val: np.ndarray,
                     y_val: np.ndarray, spec: LGBMSpec, grid: dict[str, list], max_rows: int | None) -> dict[str, Any]:
    """在 Train 子样本上拟合结果模型 P(Y|X,T)，按 Valid logloss 选树结构参数（Test 不参与）。"""
    rng = np.random.default_rng(spec.seed)
    if max_rows and len(y) > max_rows:
        key = joint_strata_key(t, y)
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(key == k), int(round((key == k).sum() * max_rows / len(y))),
                                                 replace=False) for k in np.unique(key)]))
        X, t, y = X[idx], t[idx], y[idx]
    Xt, Xvt = np.column_stack([X, t]), np.column_stack([X_val, t_val])
    results = []
    names = list(grid)
    for combo in itertools.product(*(grid[k] for k in names)):
        params = dict(zip(names, combo))
        fr = fit_lgbm(Xt, y, spec.with_params(**params), "binary", Xvt, y_val)
        results.append({**params, "valid_logloss": fr.valid_score, "best_iter": fr.best_iter, "seconds": fr.seconds})
    best = min(results, key=lambda r: r["valid_logloss"])
    return {"best_params": {k: best[k] for k in names}, "best_iter": best["best_iter"],
            "grid_results": results, "n_tune_rows": len(y)}
