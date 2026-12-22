"""M2 · 公共交叉拟合：按动作分层五折、每行恰一次 OOF、无自拟合、单类平滑、缺臂拒绝。"""
from __future__ import annotations

import numpy as np
import pytest

from src.v3 import crossfit as CF
from src.v3.errors import AcceptanceError

PARAMS = {"num_leaves": 7, "learning_rate": 0.1, "max_rounds": 20, "early_stopping": 5, "min_child_samples": 20}


def _toy(n=1500, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    a = rng.integers(0, k, n)
    p = 1 / (1 + np.exp(-(-1 + X[:, 0] + 0.5 * (a == 1) * X[:, 1])))
    y = (rng.random(n) < p).astype(int)
    return np.arange(10, 10 + n, dtype=np.int64), X, a, y


def test_folds_stratified_deterministic_and_order_free():
    ids, _, a, _ = _toy()
    f = CF.assign_folds(ids, a, 5, seed=3102)
    assert set(np.unique(f)) == set(range(5))
    for arm in range(3):
        c = np.bincount(f[a == arm], minlength=5)
        assert c.max() - c.min() <= 1
    perm = np.random.default_rng(1).permutation(ids.size)
    f2 = CF.assign_folds(ids[perm], a[perm], 5, seed=3102)
    assert np.array_equal(f[perm], f2)


def test_oof_once_and_no_self_fit():
    ids, X, a, y = _toy()
    vid, vX, va, vy = _toy(400, seed=5)
    folds = CF.assign_folds(ids, a, 5, seed=3102)
    seen = []

    def spy_fit(Xtr, ytr, Xva, yva, params, seed, smoothing, train_ids):
        seen.append(set(train_ids.tolist()))
        return CF.fit_arm(Xtr, ytr, Xva, yva, params, seed, smoothing, train_ids)

    res = CF.crossfit(ids, X, a, y, folds, vX, va, vy, {"other": vX}, k=3, params=PARAMS, seed=42,
                      smoothing=0.5, fit_fn=spy_fit)
    assert res["oof_count"].tolist() == [1] * ids.size
    assert np.isfinite(res["oof"]).all() and ((res["oof"] > 0) & (res["oof"] < 1)).all()
    assert res["preds"]["other"].shape == (400, 3)
    for info, train in zip(res["info"], seen):
        held = set(ids[folds == info["fold"]].tolist())
        assert not (train & held), "折内模型见过自己要预测的行"
    assert len(seen) == 5 * 3


def test_valid_predictions_are_fold_average():
    ids, X, a, y = _toy()
    vid, vX, va, vy = _toy(300, seed=6)
    folds = CF.assign_folds(ids, a, 5, seed=3102)
    res = CF.crossfit(ids, X, a, y, folds, vX, va, vy, {"v": vX}, k=3, params=PARAMS, seed=42, smoothing=0.5)
    stack = np.stack([m.predict(vX) for m in res["models"]], 0).reshape(5, 3, -1)
    assert np.allclose(res["preds"]["v"], stack.mean(0).T)


def test_single_class_uses_preregistered_smoothing():
    ids, X, a, y = _toy()
    y = y.copy()
    y[a == 2] = 0
    vid, vX, va, vy = _toy(300, seed=7)
    vy = vy.copy()
    vy[va == 2] = 0
    folds = CF.assign_folds(ids, a, 5, seed=3102)
    res = CF.crossfit(ids, X, a, y, folds, vX, va, vy, {}, k=3, params=PARAMS, seed=42, smoothing=0.5)
    flags = [i for i in res["info"] if i["arm"] == 2]
    assert all(i["single_class"] for i in flags)
    n_tr = [(a[folds != f] == 2).sum() for f in range(5)]
    for i in flags:
        assert i["constant"] == pytest.approx(0.5 / (n_tr[i["fold"]] + 1.0))
    assert (res["oof"][:, 2] > 0).all()                    # 不填伪正例，只做平滑


def test_missing_arm_in_training_complement_rejected():
    ids, X, a, y = _toy()
    a = a.copy()
    a[a == 2] = 1
    vid, vX, va, vy = _toy(300, seed=8)
    folds = CF.assign_folds(ids, a, 5, seed=3102)
    with pytest.raises(AcceptanceError, match="缺臂"):
        CF.crossfit(ids, X, a, y, folds, vX, va, vy, {}, k=3, params=PARAMS, seed=42, smoothing=0.5)
