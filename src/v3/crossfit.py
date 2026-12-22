"""公共交叉拟合：Train 内按动作分层 K 折，每折只用其余各折逐臂拟合 LightGBM 结果模型，Model Valid 早停。

- 每个 Train 行恰得一次 OOF 预测；其余分区用各折模型等权平均；
- 逐臂参数固定（公共估计器，与策略独立存档）；预处理：特征为数值、无缺失，树模型不做变换，
  因而没有需要在训练折上拟合的转换、填补或标准化；
- 某折某臂训练数据只有一类时，用预登记平滑常数 (正例 + s) / (n + 2s) 作常数预测并标记，不填伪正例；
- 训练补集或 Model Valid 缺某臂时拒绝（先查切分）。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

import numpy as np

from src.v3.errors import AcceptanceError


def assign_folds(ids: np.ndarray, actions: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """按动作分层：每臂按 ID 升序后用固定种子打乱，依次轮流分到各折。与输入行序无关。"""
    ids = np.asarray(ids, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    srt = np.argsort(ids, kind="stable")
    a_s = actions[srt]
    fold_s = np.empty(ids.size, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for arm in range(int(a_s.max()) + 1 if a_s.size else 0):
        pos = np.flatnonzero(a_s == arm)
        fold_s[pos[rng.permutation(pos.size)]] = np.arange(pos.size) % n_folds
    out = np.empty_like(fold_s)
    out[srt] = fold_s
    return out


class ConstantModel:
    def __init__(self, p: float):
        self.p = float(p)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.p)

    def to_string(self) -> str:
        return json.dumps({"constant": self.p})


class BoosterModel:
    def __init__(self, booster: Any, best_iteration: int):
        self.booster, self.best_iteration = booster, best_iteration

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(X, num_iteration=self.best_iteration)

    def to_string(self) -> str:
        return self.booster.model_to_string(num_iteration=self.best_iteration)


def _logloss(y: np.ndarray, p: np.ndarray) -> float | None:
    if y.size == 0:
        return None
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_arm(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, params: dict[str, Any], seed: int,
            smoothing: float, train_ids: np.ndarray) -> tuple[Any, dict[str, Any]]:
    info: dict[str, Any] = {"n_train": int(ytr.size), "n_train_pos": int(ytr.sum()), "n_valid": int(yva.size),
                            "train_ids_sha256": hashlib.sha256(np.sort(train_ids).astype(np.int64).tobytes()).hexdigest()}
    if np.unique(ytr).size < 2:
        p = (ytr.sum() + smoothing) / (ytr.size + 2 * smoothing)
        model: Any = ConstantModel(p)
        info |= {"single_class": True, "constant": float(p), "best_iteration": 0}
    else:
        import lightgbm as lgb
        lp = {"objective": "binary", "learning_rate": params["learning_rate"], "num_leaves": params["num_leaves"],
              "min_child_samples": params["min_child_samples"], "seed": seed, "deterministic": True,
              "force_row_wise": True, "num_threads": 4, "verbose": -1}
        booster = lgb.train(lp, lgb.Dataset(Xtr, ytr), num_boost_round=params["max_rounds"],
                            valid_sets=[lgb.Dataset(Xva, yva)],
                            callbacks=[lgb.early_stopping(params["early_stopping"], verbose=False)])
        best = booster.best_iteration or params["max_rounds"]
        model = BoosterModel(booster, best)
        info |= {"single_class": False, "constant": None, "best_iteration": int(best)}
    info["valid_logloss"] = _logloss(yva, model.predict(Xva))
    info["model_sha256"] = hashlib.sha256(model.to_string().encode()).hexdigest()
    return model, info


def crossfit(ids: np.ndarray, X: np.ndarray, a: np.ndarray, y: np.ndarray, folds: np.ndarray,
             Xmv: np.ndarray, amv: np.ndarray, ymv: np.ndarray, others: dict[str, np.ndarray], *, k: int,
             params: dict[str, Any], seed: int, smoothing: float,
             fit_fn: Callable[..., tuple[Any, dict[str, Any]]] | None = None) -> dict[str, Any]:
    fit_fn = fit_fn or fit_arm
    n_folds = int(folds.max()) + 1
    for f in range(n_folds):
        present = np.unique(a[folds != f])
        if present.size < k:
            raise AcceptanceError(f"第 {f} 折的训练补集缺臂 {sorted(set(range(k)) - set(present.tolist()))}，先查切分")
    if np.unique(amv).size < k:
        raise AcceptanceError("Model Valid 缺臂，无法逐臂早停")
    oof = np.full((ids.size, k), np.nan)
    count = np.zeros(ids.size, dtype=np.int64)
    sums = {name: np.zeros((len(Xo), k)) for name, Xo in others.items()}
    models, infos = [], []
    for f in range(n_folds):
        tr, held = folds != f, folds == f
        if np.intersect1d(ids[tr], ids[held]).size:
            raise AcceptanceError("训练折与留出折 ID 重叠")
        for arm in range(k):
            sel = tr & (a == arm)
            vsel = amv == arm
            model, info = fit_fn(X[sel], y[sel], Xmv[vsel], ymv[vsel], params, seed, smoothing, ids[sel])
            hp = model.predict(X[held])
            oof[held, arm] = hp
            ho = held & (a == arm)
            info |= {"fold": f, "arm": arm, "heldout_logloss": _logloss(y[ho], model.predict(X[ho]))}
            for name, Xo in others.items():
                sums[name][:, arm] += model.predict(Xo)
            models.append(model)
            infos.append(info)
        count[held] += 1
    return {"oof": oof, "oof_count": count, "preds": {n: s / n_folds for n, s in sums.items()},
            "models": models, "info": infos}
