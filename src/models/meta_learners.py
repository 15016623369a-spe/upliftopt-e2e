"""元学习器：S / T / X（交叉拟合）/ DR（交叉拟合）/ IPW 转换结果法，底层统一为 LightGBM。

防同样本过拟合：X-Learner、DR-Learner、IPW-TO 的伪结果全部基于 K 折 Out-of-Fold 的
μ0(x)=E[Y|X,T=0]、μ1(x)=E[Y|X,T=1]、e(x)=P(T=1|X) 构造（CrossFitNuisance），
训练样本自身从不参与给自己打伪标签的模型。新数据（Valid / Test）上的 nuisance 取 K 个折模型的平均。
所有二阶段回归只在 Valid 上早停（Valid 伪结果由仅在 Train 上拟合的 nuisance 生成），Test 不参与任何拟合。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.models.lgbm_base import FitResult, LGBMSpec, fit_lgbm


# ---------------------------------------------------------------- 伪结果公式
def ipw_transformed_outcome(y: np.ndarray, t: np.ndarray, e: np.ndarray) -> np.ndarray:
    """IPW 转换结果 Y* = Y·(T - e)/(e(1 - e))，满足 E[Y*|X] = τ(X)（任意已知 / 一致估计的 e）。

    注意：朴素标签 Z = YT + (1-Y)(1-T) 只在 e ≡ 0.5 时成立，85/15 的 Criteo 上严禁使用。
    """
    return y * (t - e) / (e * (1.0 - e))


def dr_pseudo_outcome(y: np.ndarray, t: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, e: np.ndarray) -> np.ndarray:
    """AIPW / 双稳健伪结果 φ = μ1 - μ0 + T(Y-μ1)/e - (1-T)(Y-μ0)/(1-e)。"""
    return mu1 - mu0 + t * (y - mu1) / e - (1.0 - t) * (y - mu0) / (1.0 - e)


def stratified_folds(t: np.ndarray, y: np.ndarray, n_folds: int, seed: int, binary_y: bool = True) -> np.ndarray:
    """按 (T, Y) 联合分层分配折号，保证每折的处理比例与结果率一致。"""
    key = t.astype(np.int64) * 2 + (y.astype(np.int64) if binary_y else 0)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(t), dtype=np.int64)
    for k in np.unique(key):
        idx = rng.permutation(np.flatnonzero(key == k))
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


# ---------------------------------------------------------------- 交叉拟合 nuisance
@dataclass
class CrossFitNuisance:
    spec: LGBMSpec
    n_folds: int = 5
    propensity: str = "lgbm"              # lgbm | constant
    clip: tuple[float, float] = (0.05, 0.95)
    task: str = "binary"                  # 结果模型任务：binary（visit/conversion）或 regression（spend）
    oof: dict[str, np.ndarray] = field(default_factory=dict)
    models: dict[str, list] = field(default_factory=lambda: {"mu0": [], "mu1": [], "e": []})
    info: dict = field(default_factory=dict)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, X_val: np.ndarray, t_val: np.ndarray,
            y_val: np.ndarray) -> "CrossFitNuisance":
        t0 = time.perf_counter()
        n = len(y)
        fold = stratified_folds(t, y, self.n_folds, self.spec.seed, binary_y=self.task == "binary")
        oof = {k: np.empty(n) for k in ("mu0", "mu1", "e")}
        v0, v1 = t_val == 0, t_val == 1
        iters = {"mu0": [], "mu1": [], "e": []}
        for k in range(self.n_folds):
            tr, te = fold != k, fold == k
            m0 = fit_lgbm(X[tr & (t == 0)], y[tr & (t == 0)], self.spec, self.task, X_val[v0], y_val[v0])
            m1 = fit_lgbm(X[tr & (t == 1)], y[tr & (t == 1)], self.spec, self.task, X_val[v1], y_val[v1])
            oof["mu0"][te], oof["mu1"][te] = m0.predict(X[te]), m1.predict(X[te])
            if self.propensity == "lgbm":
                me = fit_lgbm(X[tr], t[tr], self.spec, "binary", X_val, t_val)
                oof["e"][te] = me.predict(X[te])
                iters["e"].append(me.best_iter)
            elif self.propensity == "constant":
                me = float(t[tr].mean())
                oof["e"][te] = me
            else:
                raise ValueError(f"未知 propensity 方式 {self.propensity}")
            for name, m in (("mu0", m0), ("mu1", m1), ("e", me)):
                self.models[name].append(m)
            iters["mu0"].append(m0.best_iter)
            iters["mu1"].append(m1.best_iter)
        raw_e = oof["e"].copy()
        oof["e"] = np.clip(oof["e"], *self.clip)
        self.oof = oof
        self.info = {"n_folds": self.n_folds, "propensity": self.propensity, "clip": list(self.clip),
                     "best_iters": iters, "seconds": time.perf_counter() - t0,
                     "e_oof_mean": float(raw_e.mean()), "e_oof_std": float(raw_e.std()),
                     "e_oof_min": float(raw_e.min()), "e_oof_max": float(raw_e.max()),
                     "e_clipped_share": float(np.mean((raw_e < self.clip[0]) | (raw_e > self.clip[1])))}
        return self

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for name in ("mu0", "mu1"):
            out[name] = np.mean([m.predict(X) for m in self.models[name]], axis=0)
        if self.propensity == "lgbm":
            e = np.mean([m.predict(X) for m in self.models["e"]], axis=0)
        else:
            e = np.full(len(X), float(np.mean(self.models["e"])))
        out["e_raw"] = e
        out["e"] = np.clip(e, *self.clip)
        return out


# ---------------------------------------------------------------- 学习器
class _Base:
    name = "base"

    def __init__(self, spec: LGBMSpec, task: str = "binary") -> None:
        self.spec, self.task = spec, task
        self.fits: dict[str, FitResult] = {}
        self.seconds = 0.0

    @property
    def info(self) -> dict:
        return {"seconds": round(self.seconds, 2),
                "stages": {k: {"best_iter": f.best_iter, "n_train": f.n_train, "valid_score": f.valid_score,
                               "seconds": round(f.seconds, 2)} for k, f in self.fits.items()}}


class SLearner(_Base):
    """单模型 f(X, T)，τ(x) = f(x,1) - f(x,0)。弱信号下树可能很少在 T 上分裂 → 效应向 0 收缩。"""
    name = "s_learner"

    def fit(self, X, t, y, X_val, t_val, y_val, nuisance=None):
        t0 = time.perf_counter()
        self.fits["f"] = fit_lgbm(np.column_stack([X, t]), y, self.spec, self.task,
                                  np.column_stack([X_val, t_val]), y_val)
        self.seconds = time.perf_counter() - t0
        return self

    def predict(self, X):
        one, zero = np.ones(len(X), np.float32), np.zeros(len(X), np.float32)
        f = self.fits["f"]
        return f.predict(np.column_stack([X, one])) - f.predict(np.column_stack([X, zero]))

    def treatment_split_share(self) -> float:
        """T 这一列在全部分裂中所占比例（诊断 S-Learner 的效应收缩）。"""
        imp = self.fits["f"].model.booster_.feature_importance(importance_type="split")
        return float(imp[-1] / imp.sum()) if imp.sum() > 0 else 0.0


class TLearner(_Base):
    """μ1 只在处理组、μ0 只在对照组上拟合；85/15 时 μ0 的训练样本仅 15%，方差更大。"""
    name = "t_learner"

    def fit(self, X, t, y, X_val, t_val, y_val, nuisance=None):
        t0 = time.perf_counter()
        for g, name in ((1, "mu1"), (0, "mu0")):
            self.fits[name] = fit_lgbm(X[t == g], y[t == g], self.spec, self.task, X_val[t_val == g], y_val[t_val == g])
        self.seconds = time.perf_counter() - t0
        return self

    def predict(self, X):
        return self.fits["mu1"].predict(X) - self.fits["mu0"].predict(X)


class XLearner(_Base):
    """X-Learner（Künzel et al. 2019），伪处理效应用 K 折 OOF 的 μ 构造：
        处理组 D1 = Y - μ0^{(-k)}(X)，对照组 D0 = μ1^{(-k)}(X) - Y
        τ1 = E[D1|X]（处理组上拟合），τ0 = E[D0|X]（对照组上拟合）
        τ(x) = e(x)·τ0(x) + (1 - e(x))·τ1(x)
    85/15 时 e≈0.85，主要权重给 τ0：它基于样本充足的 μ1 构造伪效应，正是 X-Learner 在不平衡下的优势。
    """
    name = "x_learner"

    def fit(self, X, t, y, X_val, t_val, y_val, nuisance: CrossFitNuisance = None):
        t0 = time.perf_counter()
        self.nuis = nuisance
        oof = nuisance.oof
        nv = nuisance.predict(X_val)
        tm, cm, tv, cv = t == 1, t == 0, t_val == 1, t_val == 0
        d1, d0 = y[tm] - oof["mu0"][tm], oof["mu1"][cm] - y[cm]
        d1v, d0v = y_val[tv] - nv["mu0"][tv], nv["mu1"][cv] - y_val[cv]
        self.fits["tau1"] = fit_lgbm(X[tm], d1, self.spec, "regression", X_val[tv], d1v)
        self.fits["tau0"] = fit_lgbm(X[cm], d0, self.spec, "regression", X_val[cv], d0v)
        self.seconds = time.perf_counter() - t0
        return self

    def predict(self, X, e: np.ndarray | None = None):
        e = self.nuis.predict(X)["e"] if e is None else e
        return e * self.fits["tau0"].predict(X) + (1 - e) * self.fits["tau1"].predict(X)


class DRLearner(_Base):
    """DR-Learner（Kennedy 2020）：对 K 折 OOF 构造的 AIPW 伪结果 φ 做回归，τ(x) = E[φ|X=x]。"""
    name = "dr_learner"

    def fit(self, X, t, y, X_val, t_val, y_val, nuisance: CrossFitNuisance = None):
        t0 = time.perf_counter()
        o = nuisance.oof
        nv = nuisance.predict(X_val)
        phi = dr_pseudo_outcome(y, t, o["mu0"], o["mu1"], o["e"])
        phi_v = dr_pseudo_outcome(y_val, t_val, nv["mu0"], nv["mu1"], nv["e"])
        self.pseudo_stats = {"mean": float(phi.mean()), "std": float(phi.std())}
        self.fits["final"] = fit_lgbm(X, phi, self.spec, "regression", X_val, phi_v)
        self.seconds = time.perf_counter() - t0
        return self

    def predict(self, X):
        return self.fits["final"].predict(X)


class IPWTransformedOutcome(_Base):
    """IPW 转换结果法：对 Y* = Y(T-e)/(e(1-e)) 做回归；e 为交叉拟合并裁剪后的倾向得分。"""
    name = "ipw_to"

    def fit(self, X, t, y, X_val, t_val, y_val, nuisance: CrossFitNuisance = None):
        t0 = time.perf_counter()
        ystar = ipw_transformed_outcome(y, t, nuisance.oof["e"])
        ystar_v = ipw_transformed_outcome(y_val, t_val, nuisance.predict(X_val)["e"])
        self.pseudo_stats = {"mean": float(ystar.mean()), "std": float(ystar.std())}
        self.fits["final"] = fit_lgbm(X, ystar, self.spec, "regression", X_val, ystar_v)
        self.seconds = time.perf_counter() - t0
        return self

    def predict(self, X):
        return self.fits["final"].predict(X)
