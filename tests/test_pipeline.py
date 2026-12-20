"""Schema, validation, SQL features and the spatial split."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from rsp.evaluate import cross_validate, splits
from rsp.features import build_features
from rsp.ingest import load_raw, validate


def test_schema_tables_and_foreign_key(db):
    with sqlite3.connect(db) as con:
        tables = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"cells", "measurements"} <= tables
        fks = con.execute("PRAGMA foreign_key_list(measurements)").fetchall()
        assert any(fk[2] == "cells" for fk in fks)
        # Every measurement must point at an existing cell.
        orphans = con.execute(
            "SELECT COUNT(*) FROM measurements m "
            "LEFT JOIN cells c ON c.cell_id = m.cell_id "
            "WHERE c.cell_id IS NULL").fetchone()[0]
        assert orphans == 0


def test_schema_rejects_impossible_rsrp(db):
    with sqlite3.connect(db) as con:
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("INSERT INTO measurements (cell_id, lat, lon, dist_m,"
                        " rsrp_dbm) VALUES (64, 55.0, 12.0, 100.0, 10.0)")


def test_validation_drops_bad_rows(raw_dir):
    df, _ = load_raw(raw_dir)
    df = df.head(10).copy()
    df.iloc[0, df.columns.get_loc("rsrp_dbm")] = -20.0     # above -44 dBm
    df.iloc[1, df.columns.get_loc("rsrp_dbm")] = np.nan    # missing
    df.iloc[2, df.columns.get_loc("dist_km")] = 0.0        # zero distance
    clean, report = validate(df)
    assert report["dropped_rsrp_out_of_range"] == 1
    assert report["dropped_missing"] == 1
    assert report["dropped_nonpositive_distance"] == 1
    assert len(clean) == 7
    assert (clean["dist_m"] == clean["dist_km"] * 1000).all()   # km -> m


def test_site_estimate_matches_truth(db):
    # Synthetic cell 302 is 400 m east, 250 m south of (55.785, 12.520).
    with sqlite3.connect(db) as con:
        lat, lon = con.execute("SELECT site_lat, site_lon FROM cells "
                               "WHERE cell_id = 302").fetchone()
    assert (lat - 55.785) * 111195 == pytest.approx(-250, abs=1)
    assert (lon - 12.520) * 111195 * np.cos(np.radians(55.785)) == \
        pytest.approx(400, abs=2)


def test_features_shape_and_linear_averaging(db):
    df = build_features(db)
    expected = {"cell_id", "freq_mhz", "rsrp_dbm", "dist_m", "log10_dist",
                "bearing_deg", "block_id", "n_samples"}
    assert expected <= set(df.columns)
    assert df["rsrp_dbm"].notna().all()
    assert np.allclose(df["log10_dist"], np.log10(df["dist_m"]))
    assert df["bearing_deg"].between(0, 360).all()
    # Binning must keep every sample (above the distance cut) exactly once.
    with sqlite3.connect(db) as con:
        n_raw = con.execute("SELECT COUNT(*) FROM measurements "
                            "WHERE dist_m >= 20").fetchone()[0]
    assert df["n_samples"].sum() == n_raw


def test_linear_power_average_in_sql():
    # -60 dBm and -70 dBm: linear mean = 10 log10((1e-6 + 1e-7)/2) = -62.6 dBm,
    # not the naive dB mean of -65 dBm.
    with sqlite3.connect(":memory:") as con:
        v = con.execute("SELECT 10*log10(AVG(power(10, x/10.0))) FROM "
                        "(SELECT -60.0 AS x UNION ALL SELECT -70.0)").fetchone()[0]
    assert v == pytest.approx(-62.60, abs=0.01)


def test_spatial_split_never_shares_blocks(db):
    df = build_features(db)
    for tr, te in splits(df, "spatial"):
        assert not set(df.iloc[tr]["block_id"]) & set(df.iloc[te]["block_id"])


def test_cross_validation_runs(db):
    df = build_features(db)
    scores, oof = cross_validate(df, "spatial", n_splits=3)
    assert set(scores["model"]) == {"physics", "ml", "hybrid"}
    assert np.isfinite(scores["rmse_db"]).all()
    assert oof.notna().all(axis=None)
