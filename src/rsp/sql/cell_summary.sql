-- Data-quality summary per cell: how much data, over which distances,
-- and the RSRP range. Used in the README and to sanity-check an ingest.
SELECT c.cell_id,
       c.freq_mhz,
       COUNT(m.meas_id)                 AS n_measurements,
       ROUND(MIN(m.dist_m), 1)          AS min_dist_m,
       ROUND(AVG(m.dist_m), 1)          AS mean_dist_m,
       ROUND(MAX(m.dist_m), 1)          AS max_dist_m,
       ROUND(MIN(m.rsrp_dbm), 1)        AS min_rsrp_dbm,
       ROUND(AVG(m.rsrp_dbm), 1)        AS mean_rsrp_dbm,
       ROUND(MAX(m.rsrp_dbm), 1)        AS max_rsrp_dbm,
       ROUND(c.site_lat, 5)             AS site_lat_est,
       ROUND(c.site_lon, 5)             AS site_lon_est
FROM cells AS c
LEFT JOIN measurements AS m ON m.cell_id = c.cell_id
GROUP BY c.cell_id
ORDER BY c.cell_id;
