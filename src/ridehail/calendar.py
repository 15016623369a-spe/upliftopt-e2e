"""对齐日历：两年相差 364 天；任一年落入错位事件的日子成对剔除；一周剩下不足 5 对即整周不用（docs/ridehail/retry_plan.md）。"""
from __future__ import annotations

import datetime as dt

import pandas as pd

SHIFT = dt.timedelta(days=364)
PRE_START, PRE_WEEKS = dt.date(2024, 9, 2), 8                             # 至 2024-10-27
POST_START, POST_WEEKS = dt.date(2025, 2, 3), 7                           # 至 2025-03-23


def _span(a: str, b: str | None = None) -> set[dt.date]:
    return {d.date() for d in pd.date_range(a, b or a)}


# 只列错位的事件；劳动节、总统日与学校寒假两年正好对齐，保留
EVENTS: dict[str, set[dt.date]] = {
    "联合国大会高级别周": _span("2023-09-18", "2023-09-26") | _span("2024-09-22", "2024-09-30"),
    "哥伦布日及相连周末": _span("2023-10-07", "2023-10-09") | _span("2024-10-12", "2024-10-14"),
    "公立学校停课日": _span("2023-09-25") | _span("2024-10-03", "2024-10-04") | _span("2024-02-09") | _span("2024-03-29") | _span("2025-03-31"),
    "全市紧急状态": _span("2023-09-29"),
}


def day_pairs() -> pd.DataFrame:
    """返回 (period, week, d)。period：pre0 / pre1 为收费前的上一年 / 本年，post0 / post1 为收费后同理。"""
    bad = set().union(*EVENTS.values())
    rows = []
    for tag, start, n in (("pre", PRE_START, PRE_WEEKS), ("post", POST_START, POST_WEEKS)):
        for w in range(n):
            days = [start + dt.timedelta(days=7 * w + i) for i in range(7)]
            keep = [d for d in days if d not in bad and d - SHIFT not in bad]
            if len(keep) >= 5:
                rows += [(f"{tag}{y}", str(days[0]), d - SHIFT if y == 0 else d) for d in keep for y in (0, 1)]
    return pd.DataFrame(rows, columns=["period", "week", "d"])
