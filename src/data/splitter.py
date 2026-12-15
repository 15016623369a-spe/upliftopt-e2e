"""按 (treatment, outcome) 联合分层键切分，并输出带哈希的切分清单。

V2 切分：先按 60 / 20 / 20 切出 Train / Valid / Test（与 V1 同种子，成员不变），再把 Valid 按固定种子、
同一分层键一分为二：
- Model Valid：超参、早停、Qini 排名与候选筛选；
- Policy Valid：预算、基线、协变量、校准与决策规则；
- Test：策略冻结后的最终评估。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.fingerprint import array_sha256, set_sha256

SPLITS = ("train", "valid", "test")
EVAL_SPLITS = ("train", "model_valid", "policy_valid", "test")
SCORED_SPLITS = ("model_valid", "policy_valid", "test")


def joint_strata_key(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """联合分层键 = treatment * 2 + outcome（多臂时 arm * 2 + outcome）。"""
    return np.asarray(t, dtype=np.int64) * 2 + np.asarray(y, dtype=np.int64)


def stratified_split(key: np.ndarray, ratios: dict[str, float], seed: int,
                     names: tuple[str, ...] = SPLITS) -> dict[str, np.ndarray]:
    """每个分层内随机打乱后按比例切段，返回各段的行号（升序）。最后一段取余数。"""
    if abs(sum(ratios[s] for s in names) - 1.0) > 1e-9:
        raise ValueError("切分比例之和必须为 1")
    rng = np.random.default_rng(seed)
    out: dict[str, list[np.ndarray]] = {s: [] for s in names}
    key = np.asarray(key)
    for k in np.unique(key):
        idx = rng.permutation(np.flatnonzero(key == k))
        n, start = len(idx), 0
        for s in names[:-1]:
            m = int(round(n * ratios[s]))
            out[s].append(idx[start:start + m])
            start += m
        out[names[-1]].append(idx[start:])
    return {s: np.sort(np.concatenate(v)) for s, v in out.items()}


def split_four_way(key: np.ndarray, ratios: dict[str, float], valid_split: dict, seed: int) -> dict[str, np.ndarray]:
    """先做与 V1 相同的三段切分（保留 Train / Test 成员），再把 Valid 内部按同一分层键一分为二。"""
    parts = stratified_split(key, ratios, seed)
    v = parts.pop("valid")
    r = {"model_valid": float(valid_split["model_valid"]), "policy_valid": float(valid_split["policy_valid"])}
    sub = stratified_split(key[v], r, int(valid_split["seed"]), names=("model_valid", "policy_valid"))
    return {"train": parts["train"], "model_valid": v[sub["model_valid"]], "policy_valid": v[sub["policy_valid"]],
            "test": parts["test"]}


def split_summary(df: pd.DataFrame, parts: dict[str, np.ndarray], t_col: str, outcomes: list[str]) -> dict:
    """各切分段的样本量、处理组占比与结果率（用于核对联合分层效果）。"""
    rows = {}
    for s, idx in parts.items():
        sub = df.iloc[idx]
        rows[s] = {"n": len(sub), "share": len(sub) / len(df), "p_treat": float(sub[t_col].mean())}
        for y in outcomes:
            rows[s][f"{y}_rate"] = float(sub[y].mean())
    return rows


def split_manifest(df: pd.DataFrame, parts: dict[str, np.ndarray], arm_col: str, outcomes: list[str],
                   id_col: str = "row_id") -> dict:
    """切分清单：样本数、各臂人数与正例数、行标识集合哈希（成员）与顺序哈希（落盘行序），以及互斥 / 覆盖校验。"""
    ids = df[id_col].to_numpy()
    if np.unique(ids).size != len(ids):
        raise ValueError("行标识存在重复")
    out: dict = {"splits": {}}
    seen = []
    for s, idx in parts.items():
        sub = df.iloc[idx]
        arm = sub[arm_col].to_numpy()
        arms = {}
        for a in np.unique(df[arm_col].to_numpy()):
            m = arm == a
            arms[str(int(a))] = {"n": int(m.sum()),
                                 **{f"{y}_positive": int((sub[y].to_numpy()[m] > 0).sum()) for y in outcomes}}
        out["splits"][s] = {"n": len(sub), "arms": arms, "row_id_set_sha256": set_sha256(sub[id_col]),
                            "row_order_sha256": array_sha256(sub[id_col].to_numpy(np.int64))}
        seen.append(sub[id_col].to_numpy())
    allid = np.concatenate(seen)
    out["checks"] = {"pairwise_disjoint": bool(np.unique(allid).size == allid.size),
                     "covers_all_rows": bool(allid.size == len(df) and set_sha256(allid) == set_sha256(ids)),
                     "n_total": len(df)}
    if not all(out["checks"].values()):
        raise ValueError(f"切分清单校验失败：{out['checks']}")
    return out
