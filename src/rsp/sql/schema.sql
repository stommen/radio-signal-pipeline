-- Database schema for the radio signal-strength pipeline.
--
-- Two tables:
--   cells         one row per transmitting cell (sector): its id, carrier
--                 frequency and (estimated) position.
--   measurements  one row per drive-test sample, linked to the serving cell.
--
-- Keeping the cell properties in their own table is ordinary normalisation:
-- the frequency of a cell is stored once, not repeated on every one of
-- thousands of measurement rows, and a JOIN brings it back when needed.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS measurements;
DROP TABLE IF EXISTS cells;

CREATE TABLE cells (
    cell_id      INTEGER PRIMARY KEY,           -- PCI (physical cell id)
    freq_mhz     REAL    NOT NULL CHECK (freq_mhz > 0),
    site_lat     REAL,                          -- degrees, may be estimated
    site_lon     REAL,                          -- degrees, may be estimated
    description  TEXT
);

CREATE TABLE measurements (
    meas_id      INTEGER PRIMARY KEY,           -- row id in the raw file
    cell_id      INTEGER NOT NULL REFERENCES cells(cell_id),
    lat          REAL    NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lon          REAL    NOT NULL CHECK (lon BETWEEN -180 AND 180),
    speed_kmh    REAL,
    dist_m       REAL    NOT NULL CHECK (dist_m > 0),  -- distance to cell
    dx_m         REAL,                          -- east offset from cell
    dy_m         REAL,                          -- north offset from cell
    rsrp_dbm     REAL    NOT NULL CHECK (rsrp_dbm BETWEEN -160 AND -20),
    rsrq_db      REAL,
    sinr_db      REAL,
    rssi_dbm     REAL
);

-- Index on the foreign key: every feature query joins on cell_id.
CREATE INDEX idx_meas_cell ON measurements(cell_id);
