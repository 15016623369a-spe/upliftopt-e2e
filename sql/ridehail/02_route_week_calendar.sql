-- 逐单记录 → 线路 × 周 × 平台，只取 days 表里列出的日子（由 src/ridehail/calendar.py 生成）。
CREATE OR REPLACE TABLE route_week2 AS
WITH trips AS (
    SELECT hvfhs_license_num AS lic, PULocationID AS pu, DOLocationID AS dro, CAST(pickup_datetime AS DATE) AS d, base_passenger_fare AS fare
    FROM read_parquet([{files}], union_by_name = true)
)
SELECT y.period, y.week, CASE t.lic WHEN 'HV0003' THEN 'Uber' WHEN 'HV0005' THEN 'Lyft' ELSE 'Other' END AS firm,
       t.pu, t.dro, COUNT(*) AS trips, MEDIAN(t.fare) FILTER (WHERE t.fare > 0) AS fare_med
FROM trips t JOIN days y ON t.d = y.d
GROUP BY ALL;
