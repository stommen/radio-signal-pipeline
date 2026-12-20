-- Feature extraction: raw samples -> spatially averaged, model-ready rows.
--
-- Parameters (named, bound from Python):
--   :bin_m    side of the averaging bin in metres (e.g. 10 m)
--   :block_m  side of the hold-out block in metres (e.g. 150 m);
--             must be a multiple of :bin_m so bins never straddle blocks
--   :lat0     reference latitude for the metres-per-degree conversion
--
-- Why average in bins? A moving receiver sees fast fading (multipath)
-- that varies over fractions of a wavelength. The classic way to estimate
-- the local mean power is to average over ~40 wavelengths (Lee, 1985;
-- 40 * 0.37 m = 15 m at 811 MHz). Averaging is done on *linear* power
-- (mW), then converted back to dBm: averaging dB values directly would
-- give a biased (too low) mean.

WITH local AS (
    -- Step 1: project lat/lon to a local metric grid (east x, north y).
    SELECT m.*,
           m.lat * 111195.0                              AS y_m,
           m.lon * 111195.0 * cos(radians(:lat0))        AS x_m
    FROM measurements AS m
),
binned AS (
    -- Step 2: assign each sample to a bin, per serving cell.
    SELECT *,
           CAST(floor(x_m / :bin_m) AS INTEGER) AS bin_x,
           CAST(floor(y_m / :bin_m) AS INTEGER) AS bin_y
    FROM local
),
averaged AS (
    -- Step 3: aggregate each (cell, bin): linear-power mean of RSRP,
    -- sample count and the within-bin spread (fast-fading indicator).
    SELECT cell_id, bin_x, bin_y,
           COUNT(*)                                       AS n_samples,
           10.0 * log10(AVG(power(10.0, rsrp_dbm / 10.0))) AS rsrp_dbm,
           -- population std of RSRP in dB: sqrt(E[x^2] - E[x]^2)
           sqrt(max(AVG(rsrp_dbm * rsrp_dbm)
                    - AVG(rsrp_dbm) * AVG(rsrp_dbm), 0.0)) AS rsrp_std_db,
           AVG(dist_m) AS dist_m,
           AVG(dx_m)   AS dx_m,
           AVG(dy_m)   AS dy_m,
           AVG(x_m)    AS x_m,
           AVG(y_m)    AS y_m,
           AVG(lat)    AS lat,
           AVG(lon)    AS lon
    FROM binned
    GROUP BY cell_id, bin_x, bin_y
)
-- Step 4: join the cell table (frequency), derive physics features and the
-- hold-out block id. The block id is the key to a leakage-free split.
SELECT a.cell_id,
       c.freq_mhz,
       a.n_samples,
       a.rsrp_dbm,
       a.rsrp_std_db,
       a.dist_m,
       log10(a.dist_m)                                   AS log10_dist,
       a.dx_m,
       a.dy_m,
       -- bearing from the cell to the receiver, degrees clockwise from north
       CASE WHEN a.dx_m IS NULL THEN NULL
            ELSE (degrees(atan2(a.dx_m, a.dy_m)) + 360.0) % 360.0 END
                                                         AS bearing_deg,
       a.x_m - (SELECT MIN(x_m) FROM averaged)           AS x_m,
       a.y_m - (SELECT MIN(y_m) FROM averaged)           AS y_m,
       a.lat,
       a.lon,
       CAST(floor(a.bin_x * :bin_m / :block_m) AS INTEGER) || '_' ||
       CAST(floor(a.bin_y * :bin_m / :block_m) AS INTEGER) AS block_id
FROM averaged AS a
JOIN cells AS c ON c.cell_id = a.cell_id
WHERE a.dist_m >= :min_dist_m      -- near-field / below-model-validity cut
ORDER BY a.cell_id, a.bin_x, a.bin_y;
