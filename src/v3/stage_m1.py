"""M1 · 两条数据线和成本合同。

Hillstrom（真实，dev/full）：只读 V2 切分清单的版本、人数与成员 / 顺序哈希；按列白名单读取 Train、Model Valid、
Policy Valid，核对成员哈希；Policy Valid 按动作分层拆 Cal / Select。dev 不触碰 Test；full 只投影读取 Test 的 row_id
核对成员（Test 封存到 M7）。
半合成 / 合成：投影读取源池（或在 smoke 生成合成协变量），加盐哈希抽样与切分，训练集标准化，逐世界生成日志；
真值与 Test 标签写入 sealed/，公开标签只含 X 之外的 a、e、y。
成本：S0 / 等价 / 反序 / S1 在可见分区生成；S2 / S3 依赖 M2 公共代理，M1 只登记接口。

目录：data/features/<分区>.parquet、data/<世界>/labels/<分区>.parquet、sealed/...、costs/<情景>/<分区>.parquet。
"""
from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.v3 import costs as K
from src.v3.access import LabelGate
from src.v3.config import COST_LABEL
from src.v3.data import (check_feature_columns, make_synthetic_hillstrom, max_abs_smd, read_columns,
                         salted_hash_order, split_cal_select, srm_test, v2_array_sha256, v2_set_sha256)
from src.v3.errors import AcceptanceError
from src.v3.run import REPO_ROOT, RunContext, StageResult, atomic_write_bytes, atomic_write_json, load_json, sha256_file
from src.v3.simulation import (covariate_rng, load_pool, pick_slices, simulate_world, split_by_hash, standardize)

VISIBLE = ("train", "model_valid", "cal", "select")
ALL_PARTS = ("train", "model_valid", "policy_valid", "cal", "select", "test")
# AGENTS.md 1A：Train 核对表（动作: 人数, visit 正例, conversion 正例）
HS_TRAIN_TABLE = {0: (12783, 1357, 73), 1: (12784, 2336, 153), 2: (12832, 1943, 117)}
SMD_LIMIT, SRM_P = 0.10, 0.001


def write_parquet(path: Path, df: pd.DataFrame) -> Path:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False), sink)
    atomic_write_bytes(path, sink.getvalue().to_pybytes())
    return path


class _Data:
    """M1 的内存结果：各分区 ID、特征与各世界标签。"""

    def __init__(self) -> None:
        self.ids: dict[str, np.ndarray] = {}
        self.features: dict[str, pd.DataFrame] = {}
        self.labels: dict[str, dict[str, pd.DataFrame]] = {}
        self.truth: dict[str, dict[str, pd.DataFrame]] = {}
        self.e_vec: dict[str, list[str]] = {}
        self.source: dict[str, Any] = {}
        self.test_staged = False


# ---------------------------------------------------------------- Hillstrom
def _hillstrom(ctx: RunContext, checks: list) -> _Data:
    cfg, out = ctx.cfg, _Data()
    d, sp, feats = cfg.raw["data"], cfg.raw["splits"], cfg.raw["features"]
    k = cfg.n_actions
    e_design = [str(Fraction(p)) for p in d["design_probs"]]
    out.e_vec["REAL"] = e_design
    frames: dict[str, pd.DataFrame] = {}
    if cfg.mode_cfg(ctx.mode)["source"] == "synthetic":
        from src.data.splitter import joint_strata_key, split_four_way
        t0 = time.perf_counter()
        df = make_synthetic_hillstrom(int(cfg.mode_cfg(ctx.mode)["n_rows"]), seed=int(sp["seeds"]["outer"]))
        ratios = {"train": 0.6, "valid": 0.2, "test": 0.2}          # V2 configs/config.yaml 的 split 比例
        parts = split_four_way(joint_strata_key(df["arm"], df["visit"]), ratios,
                               {"model_valid": 0.5, "policy_valid": 0.5, "seed": int(sp["seeds"]["valid"])},
                               int(sp["seeds"]["outer"]))
        for name, idx in parts.items():
            frames[name] = df.iloc[idx].reset_index(drop=True)
        out.source = {"kind": "synthetic_hillstrom", "n_rows": len(df), "seed": int(sp["seeds"]["outer"]),
                      "split_rule": "src/data/splitter.py split_four_way，arm*2+visit 联合分层"}
        checks.append(ctx.check("M1.source", "smoke 用固定种子合成三臂样本，不读真实路径", out.source, True, t0=t0))
        out.test_staged = True
    else:
        root = ctx.data_root
        t0 = time.perf_counter()
        raw = root / d["raw_file"]
        raw_sha = sha256_file(raw) if raw.is_file() else None
        out.source = {"kind": "hillstrom_real", "raw_file": d["raw_file"], "raw_sha256": raw_sha,
                      "version": d["version"], "processed": d["processed"]}
        checks.append(ctx.check("M1.source", f"raw/Hillstrom.csv SHA-256 = {d['raw_sha256'][:16]}…",
                                str(raw_sha)[:16], raw_sha == d["raw_sha256"], t0=t0, input_sha=str(raw_sha)))
        t0 = time.perf_counter()
        man = load_json(REPO_ROOT / d["v2_split_manifest"])["hillstrom"]
        sizes = {s: man["splits"][s]["n"] for s in sp["sizes"]}
        tr = man["splits"]["train"]["arms"]
        table = {int(a): (v["n"], v["visit_positive"], v["conversion_positive"]) for a, v in tr.items()}
        ok = man["data_version"] == d["version"] and sizes == sp["sizes"] and table == HS_TRAIN_TABLE
        checks.append(ctx.check("M1.v2_manifest", {"version": d["version"], "sizes": sp["sizes"],
                                                   "train_table": HS_TRAIN_TABLE},
                                {"version": man["data_version"], "sizes": sizes, "train_table": table}, ok, t0=t0,
                                input_sha=sha256_file(REPO_ROOT / d["v2_split_manifest"])))
        t0 = time.perf_counter()
        gate = LabelGate(cfg.dataset, ctx.mode, ctx.run_id, "M1", log_path=ctx.run_dir / "access" / "M1.jsonl",
                         data_root=root)
        member = {}
        for part in ("train", "model_valid", "policy_valid"):
            path = root / d["processed"][part]
            X = read_columns(path, ["row_id", *feats])
            L = gate.read(part, lambda p=path: read_columns(p, ["row_id", "arm", "visit", "conversion"]),
                          expected_ids=X["row_id"].to_numpy())
            frames[part] = pd.concat([X, L.drop(columns="row_id")], axis=1)
            ids = X["row_id"].to_numpy(np.int64)
            member[part] = (v2_set_sha256(ids) == man["splits"][part]["row_id_set_sha256"]
                            and v2_array_sha256(ids) == man["splits"][part]["row_order_sha256"])
        checks.append(ctx.check("M1.membership", "Train / Model Valid / Policy Valid 成员与顺序哈希等于 V2 清单", member,
                                all(member.values()), t0=t0))
        t0 = time.perf_counter()
        if ctx.mode == "full":
            tpath = root / d["processed"]["test"]
            tid = read_columns(tpath, ["row_id"])["row_id"].to_numpy(np.int64)
            ok = (v2_set_sha256(tid) == man["splits"]["test"]["row_id_set_sha256"]
                  and v2_array_sha256(tid) == man["splits"]["test"]["row_order_sha256"])
            out.ids["test"] = np.sort(tid)
            out.source["test_file_sha256"] = sha256_file(tpath)
            checks.append(ctx.check("M1.test_sealed", "full：仅投影读取 Test 的 row_id 核对成员，标签封存到 M7",
                                    f"成员一致={ok}，未读标签", ok, t0=t0))
        else:
            checks.append(ctx.check("M1.test_sealed", "dev：不访问 Hillstrom Test（不打开文件、不读 ID 与标签）",
                                    "未访问", True, t0=t0))
    # Cal / Select
    t0 = time.perf_counter()
    pv = frames.pop("policy_valid")
    pvc = sp["policy_valid"]
    n_cal = pvc["cal"] if ctx.mode != "smoke" else len(pv) * pvc["cal"] // (pvc["cal"] + pvc["select"])
    cal, sel = split_cal_select(pv["row_id"].to_numpy(), pv["arm"].to_numpy(), n_cal, int(pvc["seed"]), k)
    pv_idx = pv.set_index("row_id")
    frames["cal"], frames["select"] = (pv_idx.loc[cal].reset_index(), pv_idx.loc[sel].reset_index())
    out.ids["policy_valid"] = np.sort(pv["row_id"].to_numpy(np.int64))
    want = (pvc["cal"], pvc["select"]) if ctx.mode != "smoke" else (n_cal, len(pv) - n_cal)
    checks.append(ctx.check("M1.cal_select", f"Policy Valid 按动作分层、seed {pvc['seed']} 拆 Cal/Select = {want}",
                            (int(cal.size), int(sel.size)), (cal.size, sel.size) == tuple(want), t0=t0))
    out.labels["REAL"], e_of = {}, np.array([float(Fraction(p)) for p in e_design])
    for name, f in frames.items():
        f = f.sort_values("row_id").reset_index(drop=True)
        out.ids[name] = f["row_id"].to_numpy(np.int64)
        lab = pd.DataFrame({"row_id": f["row_id"].to_numpy(np.int64), "a": f["arm"].to_numpy(np.int64)})
        lab["e"] = e_of[lab["a"].to_numpy()]
        lab["y"] = f["visit"].to_numpy(np.int8)
        lab["y2"] = f["conversion"].to_numpy(np.int8)
        out.features[name] = f[["row_id", *feats]].astype({c: np.float64 for c in feats})
        out.labels["REAL"][name] = lab
    return out


# ---------------------------------------------------------------- 半合成与合成
def _simulated(ctx: RunContext, checks: list) -> _Data:
    cfg, out = ctx.cfg, _Data()
    sim, feats, k = cfg.raw["simulation"], cfg.raw["features"], cfg.n_actions
    mcfg = cfg.mode_cfg(ctx.mode)
    t0 = time.perf_counter()
    if mcfg["source"] == "synthetic":
        n = int(mcfg["n_rows"])
        ids = np.arange(n, dtype=np.int64)
        X = covariate_rng(sim, ctx.mode).normal(size=(n, len(feats)))
        out.source = {"kind": "synthetic_covariates", "n_rows": n, "stream": "SeedSequence(seed_root, 模式号, 99, 重复号, 0)"}
        checks.append(ctx.check("M1.source", "smoke 用固定种子生成合成协变量，不读真实路径", out.source, True, t0=t0))
    else:
        d = cfg.raw["data"]
        path = ctx.data_root / d["source_file"]
        pool = load_pool(path, d["columns"], d["pool_rows"])
        pool_ids = pool["row_id"].to_numpy(np.int64)
        if np.unique(pool_ids).size != pool_ids.size:
            raise AcceptanceError("源池 row_id 重复")
        slices = pick_slices(pool_ids, d["pool_salt"], d["slices"])
        ids = slices[ctx.mode]
        pos = pd.Index(pool_ids).get_indexer(ids)
        X = pool[feats].to_numpy(np.float64)[pos]
        dup = float(pd.DataFrame(X).duplicated().mean())
        out.source = {"kind": "criteo_train_covariates", "source_file": d["source_file"], "pool_rows": int(pool_ids.size),
                      "projected_columns": d["columns"], "slice": d["slices"][ctx.mode],
                      "slices_disjoint": bool(np.intersect1d(slices["dev"], slices["full"]).size == 0),
                      "feature_row_duplicate_share": dup, "source_file_bytes": path.stat().st_size}
        del pool
        ok = out.source["slices_disjoint"] and ids.size == d["slices"][ctx.mode]["n"]
        checks.append(ctx.check("M1.source", f"列白名单投影读取 {d['pool_rows']} 行源池，加盐哈希抽 {ctx.mode} 切片且与另一档互斥",
                                {k_: out.source[k_] for k_ in ("pool_rows", "slices_disjoint", "feature_row_duplicate_share")},
                                ok, t0=t0))
    order = np.argsort(ids)
    ids, X = ids[order], X[order]
    parts = split_by_hash(ids, cfg.raw["splits"]["salts"][ctx.mode], cfg.raw["splits"]["ratios_pct"])
    pv = parts.pop("policy_valid")
    srt = pv[salted_hash_order(pv, cfg.raw["splits"]["policy_valid"]["salt"])]
    parts["cal"], parts["select"] = np.sort(srt[:pv.size // 2]), np.sort(srt[pv.size // 2:])
    out.ids = dict(parts) | {"policy_valid": pv}
    t0 = time.perf_counter()
    checks.append(ctx.check("M1.cal_select", "Policy Valid 按加盐哈希序等分 Cal / Select（与世界无关）",
                            (int(parts["cal"].size), int(parts["select"].size)),
                            abs(parts["cal"].size - parts["select"].size) <= 1, t0=t0))
    tr_pos = np.searchsorted(ids, parts["train"])
    z, zinfo = standardize(X[tr_pos], X, float(cfg.raw["data"].get("z_clip", 3.0)))
    out.source["standardization"] = zinfo
    if zinfo["zero_variance"]:
        ctx.log(f"零方差特征（尺度取 1）：{zinfo['zero_variance']}")
    zdf = pd.DataFrame(z, columns=feats)
    zdf.insert(0, "row_id", ids)
    for name, pid in parts.items():
        out.features[name] = zdf.iloc[np.searchsorted(ids, pid)].reset_index(drop=True)
    out.test_staged = True
    for w, spec in sim["worlds"].items():
        res = simulate_world(z, spec, sim, ctx.mode, k)
        out.e_vec[w] = [str(Fraction(p)) for p in spec["propensity"]]
        lab = pd.DataFrame({"row_id": ids, "a": res["a"], "e": res["e"], "y": res["y"]})
        tru = pd.DataFrame(res["mu"], columns=[f"mu_A{j}" for j in range(k)])
        tru.insert(0, "row_id", ids)
        out.labels[w], out.truth[w] = {}, {}
        for name, pid in parts.items():
            pos = np.searchsorted(ids, pid)
            out.labels[w][name] = lab.iloc[pos].reset_index(drop=True)
            out.truth[w][name] = tru.iloc[pos].reset_index(drop=True)
    # 复现：同一种子重算主世界，动作与结果逐位相同；模型种子不参与
    t0 = time.perf_counter()
    pw = sim["primary_world"]
    again = simulate_world(z, sim["worlds"][pw], sim, ctx.mode, k)
    same = all(np.array_equal(again[c], pd.concat(list(out.labels[pw].values())).sort_values("row_id")[c].to_numpy())
               for c in ("a", "y"))
    checks.append(ctx.check("M1.reproducible", f"{pw} 按 SeedSequence 重算的 A、Y 逐位相同，与模型种子无关", same, same, t0=t0))
    return out


# ---------------------------------------------------------------- 阶段入口
def run_m1(ctx: RunContext) -> StageResult:
    cfg, checks, outputs = ctx.cfg, [], []
    feats, forbidden, k = cfg.raw["features"], cfg.raw["forbidden_columns"], cfg.n_actions
    smoke = cfg.mode_cfg(ctx.mode)["source"] == "synthetic"
    t0 = time.perf_counter()
    checks.append(ctx.check("M1.labels", {"data": ctx.identity["labels"]["data"], "cost": COST_LABEL},
                            ctx.identity["labels"], ctx.identity["labels"]["cost"] == COST_LABEL, t0=t0))
    data = _hillstrom(ctx, checks) if cfg.dataset == "hillstrom" else _simulated(ctx, checks)

    # 写分区文件
    t0 = time.perf_counter()
    for name, f in data.features.items():
        check_feature_columns(list(f.columns[1:]), feats, forbidden)
        if name == "test":
            outputs.append(write_parquet(ctx.run_dir / "sealed" / "features" / "test.parquet", f))
        elif name in VISIBLE:
            outputs.append(write_parquet(ctx.run_dir / "data" / "features" / f"{name}.parquet", f))
    for w, parts in data.labels.items():
        for name, lab in parts.items():
            where = ("sealed", w, "labels") if name == "test" else ("data", w, "labels")
            outputs.append(write_parquet(ctx.run_dir.joinpath(*where) / f"{name}.parquet", lab))
    for w, parts in data.truth.items():
        for name, tru in parts.items():
            outputs.append(write_parquet(ctx.run_dir / "sealed" / w / "truth" / f"{name}.parquet", tru))
    cols_ok = all(list(f.columns) == ["row_id", *feats] for f in data.features.values())
    lab_cols = {tuple(lab.columns) for parts in data.labels.values() for lab in parts.values()}
    checks.append(ctx.check("M1.columns", f"特征表恰为 row_id + {len(feats)} 个处理前特征；公开标签不含真值",
                            {"features_ok": cols_ok, "label_columns": sorted(lab_cols)},
                            cols_ok and not any(c.startswith("mu_") for t in lab_cols for c in t), t0=t0))

    # 分区完整性
    t0 = time.perf_counter()
    disjoint_parts = [p for p in ("train", "model_valid", "cal", "select", "test") if p in data.ids]
    allid = np.concatenate([data.ids[p] for p in disjoint_parts])
    union_pv = np.array_equal(np.sort(np.concatenate([data.ids["cal"], data.ids["select"]])), data.ids["policy_valid"])
    no_dup = all(np.unique(data.ids[p]).size == data.ids[p].size for p in data.ids)
    ok = np.unique(allid).size == allid.size and union_pv and no_dup
    sizes = {p: int(data.ids[p].size) for p in data.ids}
    if cfg.dataset == "hillstrom" and not smoke:
        want = dict(cfg.raw["splits"]["sizes"])
        ok &= all(sizes[p] == want[p] for p in want if p in sizes)
    checks.append(ctx.check("M1.partitions", "分区两两互斥、ID 无重复、Cal∪Select=Policy Valid、人数符合配置",
                            sizes, bool(ok), t0=t0))
    if smoke or cfg.dataset != "hillstrom":
        t0 = time.perf_counter()
        checks.append(ctx.check("M1.test_sealed", "Test 特征与标签只写入 sealed/，公开目录无 Test",
                                "sealed", not (ctx.run_dir / "data" / "features" / "test.parquet").exists(), t0=t0))
    if data.truth:
        t0 = time.perf_counter()
        n_truth = len(list(ctx.run_dir.glob("sealed/*/truth/*.parquet")))
        checks.append(ctx.check("M1.truth_sealed", "真值矩阵 μ* 单独封存于 sealed/<世界>/truth/，禁止用于调参、成本、校准或选模",
                                f"{n_truth} 个真值文件", n_truth == len(data.truth) * len(data.truth[next(iter(data.truth))]),
                                t0=t0))

    # 审计
    t0 = time.perf_counter()
    audit: dict[str, Any] = {"label": ctx.identity["labels"]["data"], "source": data.source, "worlds": {},
                             "note": "匿名 row_id 只能验证行级隔离；SMD/SRM 门槛作用于各世界全部可见行"}
    gate_ok, gate_detail = True, {}
    for w, parts in data.labels.items():
        e = np.array([float(Fraction(p)) for p in data.e_vec[w]])
        wa: dict[str, Any] = {"design_e": data.e_vec[w], "partitions": {}}
        vis_lab = pd.concat([parts[p] for p in VISIBLE])
        vis_x = pd.concat([data.features[p] for p in VISIBLE])
        for p in VISIBLE:
            lab, X = parts[p], data.features[p]
            a = lab["a"].to_numpy()
            wa["partitions"][p] = {
                "n": len(lab), "arm_n": np.bincount(a, minlength=k).tolist(),
                "y_positive": [int(lab["y"][a == j].sum()) for j in range(k)],
                **({"y2_positive": [int(lab["y2"][a == j].sum()) for j in range(k)]} if "y2" in lab else {}),
                "missing_x": int(X[feats].isna().sum().sum()), "srm": srm_test(np.bincount(a, minlength=k), e),
                "max_abs_smd": max_abs_smd(X[feats], a, k)["max_abs_smd"]}
        av = vis_lab["a"].to_numpy()
        srm = srm_test(np.bincount(av, minlength=k), e)
        smd = max_abs_smd(vis_x[feats], av, k)
        wa["visible"] = {"n": len(vis_lab), "srm": srm, "smd": smd,
                         "arm_share": (np.bincount(av, minlength=k) / len(av)).tolist(),
                         "duplicate_row_ids": int(vis_lab["row_id"].duplicated().sum())}
        audit["worlds"][w] = wa
        w_ok = srm["p_value"] >= SRM_P and (smoke or smd["max_abs_smd"] <= SMD_LIMIT) and \
            wa["visible"]["duplicate_row_ids"] == 0 and all(v["missing_x"] == 0 for v in wa["partitions"].values())
        gate_ok &= w_ok
        gate_detail[w] = {"srm_p": round(srm["p_value"], 4), "max_smd": round(smd["max_abs_smd"], 4)}
    if cfg.dataset == "hillstrom" and not smoke:
        tr = data.labels["REAL"]["train"]
        ta = tr["a"].to_numpy()
        audit["train_table"] = {int(j): (int((ta == j).sum()), int(tr["y"][ta == j].sum()), int(tr["y2"][ta == j].sum()))
                                for j in range(k)}
        audit["arm_share_sensitivity"] = {"design": data.e_vec["REAL"],
                                          "train_empirical": (np.bincount(ta, minlength=k) / ta.size).tolist()}
        tt = {int(j): tuple(v) for j, v in audit["train_table"].items()}
        checks.append(ctx.check("M1.train_table", HS_TRAIN_TABLE, tt, tt == HS_TRAIN_TABLE, t0=t0))
    p = ctx.run_dir / "data_audit.json"
    atomic_write_json(p, audit)
    outputs.append(p)
    rule = f"SRM p≥{SRM_P}" + ("（smoke 样本小，SMD 只报告）" if smoke else f" 且最大绝对 SMD≤{SMD_LIMIT}") + "，无缺失、无重复 ID"
    checks.append(ctx.check("M1.audit", rule, gate_detail, gate_ok, t0=t0, evidence=p))

    # 成本与预算
    t0 = time.perf_counter()
    qs = sorted({cfg.raw["budget"]["q_primary_pct"], *cfg.raw["budget"]["q_sensitivity_pct"]})
    costs_cfg = cfg.raw["costs"]
    now = [s for s in cfg.scenarios() if s in costs_cfg["base"] or costs_cfg["tiered"][s]["order"] == "hash"]
    pending = [s for s in cfg.scenarios() if s not in now]
    man: dict[str, Any] = {"label": COST_LABEL, "unit": "整数资源点", "scenarios": {}, "partitions": {},
                           "pending_until_M2": pending, "q_pct": qs,
                           "formula": "Bmax=Σ_i max_{合法a} C_ia；B=floor(q×Bmax)=Bmax×q//100；只约束总点数，允许剩余"}
    for s in cfg.scenarios():
        man["scenarios"][s] = (dict(base=costs_cfg["base"][s]) if s in costs_cfg["base"] else dict(costs_cfg["tiered"][s]))
    invariant, sane = True, True
    examples = []
    for part in VISIBLE:
        ids = data.ids[part]
        man["partitions"][part] = {}
        for s in now:
            C, mask = K.cost_matrix(cfg, s, ids)
            perm = np.random.default_rng(0).permutation(ids.size)
            C2, _ = K.cost_matrix(cfg, s, ids[perm])
            invariant &= bool(np.array_equal(C[perm], C2))
            sane &= bool((C >= 0).all() and (C[:, 0] == 0).all() and mask[:, 0].all() and C.dtype == np.int64)
            bm = K.bmax(C, mask)
            tab = pd.DataFrame(C, columns=[f"c_A{j}" for j in range(k)])
            tab.insert(0, "row_id", ids)
            for j in range(k):
                tab[f"m_A{j}"] = mask[:, j]
            fp = write_parquet(ctx.run_dir / "costs" / s / f"{part}.parquet", tab)
            outputs.append(fp)
            man["partitions"][part][s] = {"n": int(ids.size), "bmax": bm,
                                          "B": {str(q): K.budget_points(bm, q) for q in qs}, "sha256": sha256_file(fp)}
            if part == "select":
                for j in range(min(5, ids.size)):
                    examples.append({"row_id": int(ids[j]), "scenario": s, **{f"c_A{a}": int(C[j, a]) for a in range(k)}})
    if cfg.dataset == "hillstrom":
        sz = cfg.raw["splits"]["sizes"]["test"]
        man["test_cap_from_config"] = {"n": sz, "bmax": 12 * sz, "B_30": 12 * sz * 30 // 100,
                                       "note": "按配置人数推算，未读取 Test；Test 成本只在 M7 生成"}
    p = ctx.run_dir / "costs_manifest.json"
    atomic_write_json(p, man)
    outputs.append(p)
    checks.append(ctx.check("M1.costs", "C 为非负整数点数，A0 恒可行且为 0；重排输入后每个 ID 成本不变",
                            {"scenarios": now, "invariant": invariant, "sane": sane, "pending_until_M2": pending},
                            invariant and sane, t0=t0, evidence=p))
    t0 = time.perf_counter()
    sel = man["partitions"]["select"][costs_cfg["primary"]]
    if cfg.dataset == "hillstrom" and not smoke:
        ok = sel["bmax"] == 38400 and sel["B"]["30"] == 11520 and man["test_cap_from_config"]["B_30"] == 46080
        exp: Any = {"select_B30": 11520, "test_B30": 46080}
    else:
        ok = sel["B"][str(cfg.raw["budget"]["q_primary_pct"])] == sel["bmax"] * cfg.raw["budget"]["q_primary_pct"] // 100
        exp = "B = Bmax×q//100"
    checks.append(ctx.check("M1.budget", exp, {"select_bmax": sel["bmax"], "select_B": sel["B"]}, ok, t0=t0, evidence=p))
    ex = pd.DataFrame(examples)
    p = ctx.run_dir / "cost_examples.csv"
    atomic_write_bytes(p, ex.to_csv(index=False).encode("utf-8"))
    outputs.append(p)

    # 切分与动作映射
    t0 = time.perf_counter()
    spl = {"label": ctx.identity["labels"]["data"], "partitions": {}}
    for part, ids in data.ids.items():
        row = {"n": int(ids.size), "row_id_set_sha256": v2_set_sha256(ids), "row_order_sha256": v2_array_sha256(ids)}
        if part in VISIBLE:
            row["arm_n"] = {w: np.bincount(parts[part]["a"], minlength=k).tolist() for w, parts in data.labels.items()}
        spl["partitions"][part] = row
    p = ctx.run_dir / "splits.json"
    atomic_write_json(p, spl)
    outputs.append(p)
    amap = {"actions": [dict(a, reference=a["id"] == 0) for a in cfg.raw["actions"]],
            "propensity_by_world": data.e_vec, "outcomes": cfg.raw["outcomes"],
            "cost_base": costs_cfg["base"], "label": ctx.identity["labels"]["data"]}
    p = ctx.run_dir / "action_map.json"
    atomic_write_json(p, amap)
    outputs.append(p)
    if (ctx.run_dir / "access" / "M1.jsonl").exists():
        outputs.append(ctx.run_dir / "access" / "M1.jsonl")
    checks.append(ctx.check("M1.manifests", "splits.json、action_map.json 已写出，动作顺序 A0..A{K-1}",
                            [a["name"] for a in amap["actions"]], [a["name"] for a in amap["actions"]] ==
                            [f"A{i}" for i in range(k)], t0=t0, evidence=p))
    return StageResult(checks, outputs, summary=f"可见分区 {', '.join(f'{p}={data.ids[p].size}' for p in VISIBLE)}；"
                       f"S2/S3 待 M2 公共代理", exceptions=[f"成本情景 {pending} 依赖 M2 公共增量代理，M2 固化"] if pending else [],
                       decisions=[])
