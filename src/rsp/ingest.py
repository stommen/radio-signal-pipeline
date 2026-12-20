"""Ingest: raw drive-test CSVs -> validated rows -> SQLite.

Input format is the DTU LTE drive-test dataset (Thrane & Christiansen,
IEEE DataPort, doi:10.21227/1xf4-eg98, CC BY 4.0):

    feature_matrix.csv  (index = sample id) Longitude, Latitude, Speed,
                        Distance [km], Distance_x, Distance_y, PCI, ...

The dataset page does not define Distance_x / Distance_y. Checking the
data shows (exactly, to floating-point precision) that
    Distance_x = Latitude  - 55.7846702   (degrees)
    Distance_y = Longitude - 12.523481    (degrees)
i.e. the latitude and longitude offsets from one site that hosts all three
cells, and Distance is the ground distance from that point in km
(it agrees with the offsets to within 0.5 m). We therefore convert
    north offset dy_m = Distance_x * 111195
    east  offset dx_m = Distance_y * 111195 * cos(latitude)
and check the result against Distance (step 6).
    output_matrix.csv   (same index)        SINR, RSRP, RSRQ, Power
    cells.csv           cell_id, freq_mhz, description   (written by us)

Validation steps (each one is counted in the ingest report):
  1. required columns present (clear error if the file layout differs);
  2. the two matrices have identical ids (row i of one = row i of the other);
  3. rows with missing values in required columns are dropped;
  4. units converted to metres (km -> m, degree offsets -> m);
  5. physical range checks: RSRP must lie inside the 3GPP reportable range
     -140 ... -44 dBm (TS 36.133, Sec. 9.1.4), distance > 0, lat/lon valid;
  6. consistency check: sqrt(dx^2 + dy^2) should equal the distance column.
     If it does not, the dx/dy columns are kept out (set NULL) rather than
     trusted blindly.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SQL_DIR = Path(__file__).parent / "sql"

# 3GPP TS 36.133 Sec. 9.1.4: RSRP is reported from -140 dBm to -44 dBm.
RSRP_MIN_DBM, RSRP_MAX_DBM = -140.0, -44.0

# Map from our column names to the raw column names (matched
# case-insensitively, so "rsrp" or "RSRP" both work).
FEATURE_COLS = {"lon": "longitude", "lat": "latitude", "speed_kmh": "speed",
                "dist_km": "distance", "dlat_deg": "distance_x",
                "dlon_deg": "distance_y", "cell_id": "pci"}

# Metres per degree of latitude on a spherical Earth (2 pi 6371 km / 360).
M_PER_DEG_LAT = 111_195.0
OUTPUT_COLS = {"sinr_db": "sinr", "rsrp_dbm": "rsrp", "rsrq_db": "rsrq",
               "rssi_dbm": "power"}
REQUIRED = ["lon", "lat", "dist_km", "cell_id", "rsrp_dbm"]


def _select(df: pd.DataFrame, mapping: dict, name: str) -> pd.DataFrame:
    """Pick and rename columns using a case-insensitive name match."""
    lower = {c.lower().strip(): c for c in df.columns}
    out = {}
    for ours, raw in mapping.items():
        if raw in lower:
            out[ours] = df[lower[raw]]
    missing = [k for k in mapping if k not in out and k in REQUIRED]
    if missing:
        raise ValueError(
            f"{name}: missing required column(s) {missing}; "
            f"file has columns {list(df.columns)}")
    return pd.DataFrame(out, index=df.index)


def load_raw(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the raw CSVs and return (measurements, cells) before validation."""
    raw_dir = Path(raw_dir)
    feat = pd.read_csv(raw_dir / "feature_matrix.csv", index_col=0)
    outp = pd.read_csv(raw_dir / "output_matrix.csv", index_col=0)
    if not feat.index.equals(outp.index):
        raise ValueError("feature_matrix and output_matrix ids differ; "
                         "rows cannot be paired safely")
    df = pd.concat([_select(feat, FEATURE_COLS, "feature_matrix"),
                    _select(outp, OUTPUT_COLS, "output_matrix")], axis=1)
    df.index.name = "meas_id"
    cells = pd.read_csv(raw_dir / "cells.csv")
    return df, cells


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw rows. Returns (clean DataFrame, report dict)."""
    report = {"rows_raw": int(len(df))}

    # 3. Missing values in required columns -> drop the row.
    na = df[REQUIRED].isna().any(axis=1)
    report["dropped_missing"] = int(na.sum())
    df = df[~na].copy()

    # 4. Unit conversion: km -> m, degree offsets -> east/north metres.
    df["dist_m"] = df["dist_km"] * 1e3
    if {"dlat_deg", "dlon_deg"} <= set(df.columns):
        df["dy_m"] = df["dlat_deg"] * M_PER_DEG_LAT
        df["dx_m"] = (df["dlon_deg"] * M_PER_DEG_LAT
                      * np.cos(np.radians(df["lat"])))
    else:
        df["dx_m"] = df["dy_m"] = np.nan

    # 5. Physical range checks.
    bad_rsrp = ~df["rsrp_dbm"].between(RSRP_MIN_DBM, RSRP_MAX_DBM)
    bad_dist = df["dist_m"] <= 0
    bad_pos = ~(df["lat"].between(-90, 90) & df["lon"].between(-180, 180))
    report["dropped_rsrp_out_of_range"] = int(bad_rsrp.sum())
    report["dropped_nonpositive_distance"] = int((bad_dist & ~bad_rsrp).sum())
    report["dropped_bad_position"] = int(
        (bad_pos & ~bad_rsrp & ~bad_dist).sum())
    df = df[~(bad_rsrp | bad_dist | bad_pos)].copy()

    # 6. Consistency of the dx/dy offsets with the distance column.
    if df[["dx_m", "dy_m"]].notna().all(axis=None):
        rel_err = np.abs(np.hypot(df["dx_m"], df["dy_m"]) - df["dist_m"]) \
            / df["dist_m"]
        report["dxdy_median_rel_error"] = float(np.median(rel_err))
        report["dxdy_consistent"] = bool(np.median(rel_err) < 0.05)
        if not report["dxdy_consistent"]:
            df[["dx_m", "dy_m"]] = np.nan          # don't trust them
    else:
        report["dxdy_consistent"] = False

    df["cell_id"] = df["cell_id"].astype(int)
    report["rows_clean"] = int(len(df))
    return df, report


def write_sqlite(df: pd.DataFrame, cells: pd.DataFrame,
                 db_path: str | Path) -> None:
    """Create the schema and insert cells + measurements."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["cell_id", "lat", "lon", "speed_kmh", "dist_m", "dx_m", "dy_m",
            "rsrp_dbm", "rsrq_db", "sinr_db", "rssi_dbm"]
    for c in cols:                      # optional columns may be absent
        if c not in df:
            df[c] = np.nan
    unknown = set(df["cell_id"]) - set(cells["cell_id"])
    if unknown:
        raise ValueError(f"measurements reference unknown cells {unknown}; "
                         "add them to cells.csv")

    with sqlite3.connect(db_path) as con:
        con.executescript((SQL_DIR / "schema.sql").read_text())
        con.executemany(
            "INSERT INTO cells (cell_id, freq_mhz, description) "
            "VALUES (?, ?, ?)",
            cells[["cell_id", "freq_mhz", "description"]]
            .astype(object).itertuples(index=False))
        # NaN -> NULL so that SQL sees "unknown", not a number.
        rows = df[cols].astype(object).where(df[cols].notna(), None)
        con.executemany(
            f"INSERT INTO measurements (meas_id, {', '.join(cols)}) "
            f"VALUES (?{', ?' * len(cols)})",
            ((int(i), *r) for i, r in zip(rows.index, rows.itertuples(
                index=False))))
        # Estimate each cell's position from the measurements (only possible
        # when the dx/dy offsets passed the consistency check).
        con.executescript((SQL_DIR / "estimate_sites.sql").read_text())


def ingest(raw_dir: str | Path, db_path: str | Path,
           report_path: str | Path | None = None) -> dict:
    """Full ingest step. Returns the validation report."""
    df, cells = load_raw(raw_dir)
    clean, report = validate(df)
    write_sqlite(clean, cells, db_path)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2))
    return report
