-- 逐单记录 → 线路（上车区 × 下车区）× 周 × 平台。
-- 四个时期各取 3 个完整的周一至周日，两年相差正好 364 天；按上车时间归周。
-- {raw} 由脚本替换为原始文件目录。收费字段只有 2025 年的文件才有，用 union_by_name 对齐，缺失即未收费。
CREATE OR REPLACE TABLE periods AS
SELECT * FROM (VALUES
    ('Dec23', DATE '2023-12-04'), ('Feb24', DATE '2024-02-05'),
    ('Dec24', DATE '2024-12-02'), ('Feb25', DATE '2025-02-03')) AS t(period, start_day);

CREATE OR REPLACE TABLE route_week AS
WITH trips AS (
    SELECT hvfhs_license_num AS lic, PULocationID AS pu, DOLocationID AS dro, CAST(pickup_datetime AS DATE) AS d,
           base_passenger_fare AS fare, trip_miles AS miles, COALESCE(cbd_congestion_fee, 0) AS fee
    FROM read_parquet('{raw}/fhvhv_tripdata_*.parquet', union_by_name = true)
)
SELECT p.period, 1 + DATE_DIFF('day', p.start_day, t.d) // 7 AS week,
       CASE t.lic WHEN 'HV0003' THEN 'Uber' WHEN 'HV0005' THEN 'Lyft' ELSE 'Other' END AS firm,
       t.pu, t.dro,
       COUNT(*) AS trips, SUM(CASE WHEN t.fee > 0 THEN 1 ELSE 0 END) AS fee_trips,
       MEDIAN(t.fare) FILTER (WHERE t.fare > 0) AS fare_med, SUM(t.miles) AS miles
FROM trips t JOIN periods p ON t.d BETWEEN p.start_day AND p.start_day + 20
GROUP BY ALL;

-- 线路归类：2025-02 至少 20 单；被收费订单 ≥ 95% 为收费，≤ 5% 为不收费，其余为混合
CREATE OR REPLACE TABLE routes AS
SELECT pu, dro, SUM(trips) AS n25, SUM(fee_trips) * 1.0 / SUM(trips) AS fee_share,
       CASE WHEN SUM(trips) < 20 THEN 'thin' WHEN SUM(fee_trips) >= 0.95 * SUM(trips) THEN 'charged'
            WHEN SUM(fee_trips) <= 0.05 * SUM(trips) THEN 'free' ELSE 'mixed' END AS grp
FROM route_week WHERE period = 'Feb25' GROUP BY ALL;
