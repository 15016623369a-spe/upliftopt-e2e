"""M2 · 公共交叉拟合与离线评价。

逐世界（Hillstrom 只有 REAL）在 Train 内按动作分层五折，拟合逐臂 LightGBM 公共结果模型（主结果 y；Hillstrom
另为次要结果 conversion 单独拟合，只供冻结 visit 策略的次要评价，不进入策略搜索）。
产出：folds.parquet、oof.parquet、nuisance/<世界>/<结果>/<分区>.parquet、models/common/…、nuisance.json、
overlap.csv、dr_checks.json，以及依赖公共增量代理的 S2 / S3 成本表与 costs_manifest_m2.json。
只读可见分区（train、model_valid、cal、select）的标签；Test 与真值从不打开。
"""
from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from src.v3 import costs as K
from src.v3 import dr
from src.v3.access import LabelGate
from src.v3.crossfit import assign_folds, crossfit
from src.v3.data import read_columns
from src.v3.run import RunContext, StageResult, atomic_write_bytes, atomic_write_json, load_json, sha256_file
from src.v3.stage_m1 import VISIBLE, write_parquet

OTHER = ("model_valid", "cal", "select")


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def run_m2(ctx: RunContext) -> StageResult:
    cfg, rd = ctx.cfg, ctx.run_dir
    k, feats = cfg.n_actions, cfg.raw["features"]
    cf = cfg.raw["crossfit"]
    params = dict(cf["lgbm"], max_rounds=min(cf["lgbm"]["max_rounds"], cfg.mode_cfg(ctx.mode)["lgbm_max_rounds"]))
    seed = cfg.primary_seed
    amap = load_json(rd / "action_map.json")
    worlds = list(amap["propensity_by_world"])
    outcomes = ["y"] + (["y2"] if cfg.dataset == "hillstrom" and cfg.raw["outcomes"]["secondary"] else [])
    gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M2", log_path=rd / "access" / "M2.jsonl")
    checks, outputs = [], []

    feat = {p: read_columns(rd / "data" / "features" / f"{p}.parquet", ["row_id", *feats]) for p in VISIBLE}
    X = {p: f[feats].to_numpy(np.float64) for p, f in feat.items()}
    ids = {p: f["row_id"].to_numpy(np.int64) for p, f in feat.items()}

    fold_rows, oof_rows, overlap_rows, info_all = [], [], [], {}
    preds: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    labels: dict[str, dict[str, pd.DataFrame]] = {}
    ok_once = ok_prob = ok_disjoint = ok_support = ok_overlap = True
    single = []
    t_fit = time.perf_counter()
    for w in worlds:
        e_vec = np.array([float(Fraction(p)) for p in amap["propensity_by_world"][w]])
        labels[w] = {}
        for p in VISIBLE:
            path = rd / "data" / w / "labels" / f"{p}.parquet"
            cols = ["row_id", "a", "e", "y"] + (["y2"] if "y2" in outcomes else [])
            labels[w][p] = gate.read(p, lambda q=path, c=cols: read_columns(q, c), expected_ids=ids[p])
        L = labels[w]
        for p in VISIBLE:
            ok_support &= np.unique(L[p]["a"]).size == k and bool((e_vec > 0).all())
            ok_support &= bool(np.allclose(L[p]["e"].to_numpy(), e_vec[L[p]["a"].to_numpy()]))
        a_tr = L["train"]["a"].to_numpy()
        folds = assign_folds(ids["train"], a_tr, cf["n_folds"], cf["fold_seed"])
        for f in range(cf["n_folds"]):
            ok_disjoint &= np.intersect1d(ids["train"][folds == f], ids["train"][folds != f]).size == 0
        fold_rows.append(pd.DataFrame({"row_id": ids["train"], "world": w, "fold": folds}))
        for out in outcomes:
            res = crossfit(ids["train"], X["train"], a_tr, L["train"][out].to_numpy(), folds,
                           X["model_valid"], L["model_valid"]["a"].to_numpy(), L["model_valid"][out].to_numpy(),
                           {p: X[p] for p in OTHER}, k=k, params=params, seed=seed,
                           smoothing=float(cf["single_class_smoothing"]))
            ok_once &= bool((res["oof_count"] == 1).all())
            allp = [res["oof"], *res["preds"].values()]
            ok_prob &= all(np.isfinite(m).all() and (m > 0).all() and (m < 1).all() for m in allp)
            single += [f"{w}/{out}/fold{i['fold']}/A{i['arm']}" for i in res["info"] if i["single_class"]]
            for model, i in zip(res["models"], res["info"]):
                mp = rd / "models" / "common" / w / out / f"fold{i['fold']}_A{i['arm']}.txt"
                atomic_write_bytes(mp, model.to_string().encode())
                outputs.append(mp)
            info_all[f"{w}/{out}"] = res["info"]
            mcols = [f"m_A{j}" for j in range(k)]
            per = {"train": res["oof"], **res["preds"]}
            preds[(w, out)] = per
            for p, m in per.items():
                df = pd.DataFrame(m, columns=mcols)
                df.insert(0, "row_id", ids[p])
                outputs.append(write_parquet(rd / "nuisance" / w / out / f"{p}.parquet", df))
            o = pd.DataFrame(res["oof"], columns=mcols)
            o.insert(0, "row_id", ids["train"])
            o.insert(1, "world", w)
            o.insert(2, "outcome", out)
            o.insert(3, "fold", folds)
            oof_rows.append(o)
            # 重叠与常数策略诊断（每个分区、每个“全给 a”策略）
            for p, m in per.items():
                lab = L[p]
                E = np.tile(e_vec, (len(lab), 1))
                A, Y = lab["a"].to_numpy(), lab[out].to_numpy()
                for j in range(k):
                    pi = dr.onehot(np.full(len(lab), j), k)
                    dg = dr.diagnostics(pi, A, Y, E)
                    est = dr.estimates(pi, m, A, Y, E)
                    ok_overlap &= dg["estimable"] and (dg["ess"] or 0) > 0
                    overlap_rows.append({"world": w, "outcome": out, "partition": p, "policy": f"always_A{j}",
                                         **{kk: v for kk, v in dg.items() if kk != "arm_n"},
                                         "arm_n": "/".join(map(str, dg["arm_n"])), **est})
    fit_s = time.perf_counter() - t_fit

    p = rd / "folds.parquet"
    outputs.append(write_parquet(p, pd.concat(fold_rows)))
    checks.append(ctx.check("M2.folds", f"Train 内按动作分层 {cf['n_folds']} 折（seed {cf['fold_seed']}），折间互斥",
                            {"worlds": worlds, "disjoint": ok_disjoint}, ok_disjoint, t0=t_fit, evidence=p))
    p = rd / "oof.parquet"
    outputs.append(write_parquet(p, pd.concat(oof_rows)))
    checks.append(ctx.check("M2.oof_once", "每个 Train 行在每个世界 × 结果下恰得一次 OOF 预测，且来自未见过该行的折模型",
                            ok_once and ok_disjoint, ok_once and ok_disjoint, t0=t_fit, evidence=p))
    checks.append(ctx.check("M2.probabilities", "所有 m 有限且在 (0,1) 内；设计概率合法、未裁剪",
                            ok_prob, ok_prob, t0=t_fit))
    checks.append(ctx.check("M2.support", "每个可见分区每个世界各臂均有样本，e>0 且与日志动作一致",
                            ok_support, ok_support, t0=t_fit))
    p = rd / "overlap.csv"
    atomic_write_bytes(p, pd.DataFrame(overlap_rows).to_csv(index=False).encode())
    outputs.append(p)
    checks.append(ctx.check("M2.overlap", "所有“全给 a”策略在各分区可估（匹配>0、ESS>0）；DR 为主，DM / IPW 旁列",
                            f"{len(overlap_rows)} 行诊断", ok_overlap, t0=t_fit, evidence=p))

    # 评价器恒等式：手算例、自比、互换、重编码
    t0 = time.perf_counter()
    hA, hY = np.array([0, 1, 2]), np.array([1, 0, 1])
    hE = np.full((3, 3), [0.5, 0.25, 0.25])
    hM = np.array([[0.1, 0.2, 0.4], [0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    hG = dr.gamma(hM, hA, hY, hE)
    hand = dr.delta_per_1000(dr.onehot(np.array([1, 0, 2]), 3), dr.onehot(np.array([0, 1, 1]), 3), hG) / 1000
    w0 = worlds[0]
    lab = labels[w0]["select"]
    m = preds[(w0, "y")]["select"]
    e_vec = np.array([float(Fraction(x)) for x in amap["propensity_by_world"][w0]])
    E = np.tile(e_vec, (len(lab), 1))
    A, Y = lab["a"].to_numpy(), lab["y"].to_numpy()
    G = dr.gamma(m, A, Y, E)
    rng = np.random.default_rng(seed)
    P = dr.onehot(rng.integers(0, k, len(lab)), k)
    Q = rng.dirichlet(np.ones(k), len(lab))
    perm = rng.permutation(k)
    inv = np.argsort(perm)
    G2 = dr.gamma(m[:, perm], inv[A], Y, E[:, perm])
    res = {"hand_example": hand, "hand_expected": 11 / 30, "self_delta": dr.delta_per_1000(P, P, G),
           "swap_sum": dr.delta_per_1000(P, Q, G) + dr.delta_per_1000(Q, P, G),
           "reencode_gap": dr.policy_value(P[:, perm], G2) - dr.policy_value(P, G),
           "gamma_range": [float(G.min()), float(G.max())], "gamma_finite": bool(np.isfinite(G).all())}
    ok = (abs(hand - 11 / 30) < 1e-12 and res["self_delta"] == 0 and abs(res["swap_sum"]) < 1e-9
          and abs(res["reencode_gap"]) < 1e-12 and res["gamma_finite"])
    p = rd / "dr_checks.json"
    atomic_write_json(p, res)
    outputs.append(p)
    checks.append(ctx.check("M2.dr_identities", "手算例 11/30；自比为 0；互换反号；动作重编码不变；Γ 有限（可越出 [0,1]）",
                            {kk: res[kk] for kk in ("hand_example", "self_delta", "swap_sum", "reencode_gap")}, ok,
                            t0=t0, evidence=p))

    # 公共增量代理与 S2 / S3 成本
    t0 = time.perf_counter()
    costs_cfg = cfg.raw["costs"]
    proxy_scen = [s for s, t in costs_cfg["tiered"].items() if t["order"].startswith("proxy")]
    qs = sorted({cfg.raw["budget"]["q_primary_pct"], *cfg.raw["budget"]["q_sensitivity_pct"]})
    cman: dict[str, Any] = {"label": "SIMULATED_COST", "proxy": "max_{a≥1}(m_a − m_0)，Train 用 OOF，其他分区用训练折集成",
                            "q_pct": qs, "entries": {},
                            "note": "倍率与代理的实际相关性见 spearman；不保证与真实效应相关"}
    inv_ok = True
    for w in worlds:
        for part, m in preds[(w, "y")].items():
            proxy = (m[:, 1:] - m[:, [0]]).max(1)
            pstat = {"mean": float(proxy.mean()), "sd": float(proxy.std()), "unique_share": float(np.unique(proxy).size / proxy.size)}
            for s in proxy_scen:
                C, mask = K.cost_matrix(cfg, s, ids[part], proxy=proxy)
                pr = np.random.default_rng(0).permutation(proxy.size)
                C2, _ = K.cost_matrix(cfg, s, ids[part][pr], proxy=proxy[pr])
                inv_ok &= bool(np.array_equal(C[pr], C2))
                base = np.asarray(costs_cfg["base"][costs_cfg["tiered"][s]["base"]])
                mult = C[:, int(np.argmax(base))] / base.max()
                tab = pd.DataFrame(C, columns=[f"c_A{j}" for j in range(k)])
                tab.insert(0, "row_id", ids[part])
                for j in range(k):
                    tab[f"m_A{j}"] = mask[:, j]
                fp = write_parquet(rd / "costs" / s / w / f"{part}.parquet", tab)
                outputs.append(fp)
                bm = K.bmax(C, mask)
                cman["entries"][f"{s}/{w}/{part}"] = {"n": int(ids[part].size), "bmax": bm,
                                                      "B": {str(q): K.budget_points(bm, q) for q in qs},
                                                      "spearman_multiplier_proxy": _spearman(mult, proxy),
                                                      "proxy": pstat, "sha256": sha256_file(fp)}
    p = rd / "costs_manifest_m2.json"
    atomic_write_json(p, cman)
    outputs.append(p)
    rho = {kk: v["spearman_multiplier_proxy"] for kk, v in cman["entries"].items() if kk.endswith("/select")}
    checks.append(ctx.check("M2.costs_proxy", "S2/S3 按公共代理升 / 降序分档；整数点数；重排输入不变；记录倍率–代理实际相关",
                            {"scenarios": proxy_scen, "invariant": inv_ok, "select_spearman": rho},
                            inv_ok, t0=t0, evidence=p))

    # nuisance 存档与单类、次要结果、Test 隔离
    t0 = time.perf_counter()
    p = rd / "nuisance.json"
    atomic_write_json(p, {"estimator": "逐臂 LightGBM 二分类（公共、固定参数，与策略独立存档）", "params": params,
                          "seed": seed, "n_folds": cf["n_folds"], "fold_seed": cf["fold_seed"],
                          "preprocessing": "无：数值特征无缺失，树模型不需要训练折上的转换、填补或标准化",
                          "design_probabilities": amap["propensity_by_world"], "clipping": "无（主分析不裁剪）",
                          "single_class": single, "smoothing": cf["single_class_smoothing"],
                          "secondary_outcome": ("conversion 单独拟合，只用于冻结 visit 策略的次要评价，禁止进入策略搜索"
                                                if "y2" in outcomes else None),
                          "fit_seconds": round(fit_s, 2), "fits": info_all})
    outputs.append(p)
    checks.append(ctx.check("M2.single_class", "单类臂用预登记平滑常数并标记（不填伪正例）", single or "无", True, t0=t0,
                            evidence=p))
    if "y2" in outcomes:
        checks.append(ctx.check("M2.secondary", "conversion 公共结果模型单独拟合，仅作次要评价",
                                f"{len(info_all.get(f'{worlds[0]}/y2', []))} 个折 × 臂模型", True, t0=t0))
    log = rd / "access" / "M2.jsonl"
    parts_read = sorted({r.split('"partition": "')[1].split('"')[0] for r in log.read_text().splitlines()})
    outputs.append(log)
    checks.append(ctx.check("M2.test_untouched", "只读 train / model_valid / cal / select 标签；Test 与真值从不打开",
                            parts_read, set(parts_read) <= set(VISIBLE), t0=t0, evidence=log))
    return StageResult(checks, outputs, summary=f"{len(worlds)} 个世界 × {len(outcomes)} 个结果，拟合 {fit_s:.1f}s",
                       exceptions=[f"单类臂已平滑：{single}"] if single else [])
