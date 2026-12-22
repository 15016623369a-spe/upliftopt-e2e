"""网约车定价补贴模块的可行性检查（标准见 docs/ridehail/feasibility_plan.md）。

python experiments/ridehail_feasibility.py [--rebuild]      # 需要 duckdb；原始文件放在 data/ridehail/raw/
python experiments/ridehail_feasibility.py --retry          # 最后一次重试（标准见 docs/ridehail/retry_plan.md）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ridehail import did as D  # noqa: E402

NEED = {"hvfhs_license_num", "request_datetime", "pickup_datetime", "PULocationID", "DOLocationID", "trip_miles", "trip_time",
        "base_passenger_fare", "congestion_surcharge", "cbd_congestion_fee", "driver_pay"}
MONTHS = ("2023-12", "2024-02", "2024-12", "2025-02")


def load(rebuild: bool):
    import duckdb
    base = ROOT / "data" / "ridehail"
    raw, db = base / "raw", base / "work" / "ridehail.duckdb"
    miss = [m for m in MONTHS if not (raw / f"fhvhv_tripdata_{m}.parquet").is_file()]
    if miss:
        raise SystemExit(f"缺原始文件：{miss}")
    db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db))
    if rebuild or not con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'routes'").fetchone()[0]:
        con.execute((ROOT / "sql" / "ridehail" / "01_route_week.sql").read_text(encoding="utf-8").replace("{raw}", str(raw)))
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{raw}/fhvhv_tripdata_2025-02.parquet')").fetchall()}
    rw, routes = (con.execute(f"SELECT * FROM {t}").fetchdf() for t in ("route_week", "routes"))
    con.close()
    return rw.astype({"trips": float, "fee_trips": float}), routes.astype({"n25": float}), NEED <= cols


RETRY_MONTHS = ("2023-09", "2023-10", "2024-02", "2024-03", "2024-09", "2024-10", "2025-02", "2025-03")


def retry() -> dict:
    """新日历重新汇总并判定；收费线路沿用第一次的归类（2025-02）。"""
    import duckdb
    import pandas as pd

    from src.ridehail.calendar import day_pairs
    _, routes, fields = load(False)
    raw = ROOT / "data" / "ridehail" / "raw"
    files = [raw / f"fhvhv_tripdata_{m}.parquet" for m in RETRY_MONTHS]
    if not all(f.is_file() for f in files):
        raise SystemExit("缺原始文件")
    days = day_pairs()
    con = duckdb.connect(str(ROOT / "data" / "ridehail" / "work" / "ridehail.duckdb"))
    con.register("days_df", days.assign(d=pd.to_datetime(days.d)))
    con.execute("CREATE OR REPLACE TABLE days AS SELECT period, week, CAST(d AS DATE) AS d FROM days_df")
    sql = (ROOT / "sql" / "ridehail" / "02_route_week_calendar.sql").read_text(encoding="utf-8")
    con.execute(sql.replace("{files}", ", ".join(f"'{f}'" for f in files)))
    rw = con.execute("SELECT * FROM route_week2").fetchdf().astype({"trips": float})
    con.close()
    n = days.groupby("period").size()
    cover = float(routes[routes.grp.isin(["charged", "free"])].n25.sum() / routes.n25.sum())
    weeks = sorted(days[days.period == "pre1"].week.unique())
    early, late = [w for w in weeks if w < "2024-10"], [w for w in weeks if w >= "2024-10"]
    out: dict = {"coverage": cover, "fields_ok": bool(fields), "days": {k: int(v) for k, v in n.items()}, "trips": float(rw.trips.sum())}
    for firm in ("Uber", "Lyft"):
        d = D.route_frame(rw, routes, firm, D.RETRY, {p: 5.0 * n[p] for p in ("pre0", "pre1", "post0")})
        wk, qt, pl = D.weekly_gap(rw, d, firm, D.RETRY), D.fare_quartiles(d), D.placebo(rw, d, firm, early, late)
        out[firm] = {"main": D.did(d), "within_pickup_zone": D.did(d, fe=True), "placebo": pl, "weekly": wk.to_dict("records"),
                     "quartiles": qt.to_dict("records")}
        if firm == "Uber":
            out["verdict"] = D.verdict_retry(cover, fields, wk, out[firm]["main"], qt, pl)
    return out


def show(out: dict) -> None:
    pc = lambda r: f"{r['pct']:+.1f}% [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"                # noqa: E731
    print(f"归类覆盖 {out['coverage']:.1%} 字段齐全 {out['fields_ok']}")
    for firm in ("Uber", "Lyft"):
        o = out[firm]
        print(firm, "主估计", pc(o["main"]), "| 同上车区内", pc(o["within_pickup_zone"]), "| 安慰剂", pc(o["placebo"]) if "placebo" in o else "—", "| 线路", o["main"]["n"], "收费", o["main"]["charged_routes"])
        print("  每周同比差距", [(w["phase"], w["week"], round(w["charged_yoy"], 1), round(w["free_yoy"], 1), round(w["gap"], 1)) for w in o["weekly"]])
        for q in o["quartiles"]:
            print(f"  第 {q['quartile']} 档 {q['fare_min']:.0f}–{q['fare_max']:.0f} 美元", pc(q), "收费订单占比", round(q["trips_share_charged"], 2))
    print(json.dumps(out["verdict"], ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ns = ap.parse_args()
    if ns.retry:
        out = retry()
        show(out)
        (ROOT / "reports" / "v4" / "ridehail" / "retry.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0
    rw, routes, fields = load(ns.rebuild)
    cover = float(routes[routes.grp.isin(["charged", "free"])].n25.sum() / routes.n25.sum())
    out: dict = {"coverage": cover, "fields_ok": bool(fields)}
    for firm in ("Uber", "Lyft"):
        d = D.route_frame(rw, routes, firm)
        out[firm] = {"main": D.did(d), "within_pickup_zone": D.did(d, fe=True), "weekly": D.weekly_gap(rw, d, firm).to_dict("records"),
                     "quartiles": D.fare_quartiles(d).to_dict("records")}
        if firm == "Uber":
            import pandas as pd
            out["verdict"] = D.verdict(cover, fields, pd.DataFrame(out[firm]["weekly"]), out[firm]["main"], D.fare_quartiles(d))
    rep = ROOT / "reports" / "v4" / "ridehail"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "feasibility.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    show(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
