"""Run the SQL feature queries and return pandas DataFrames.

All the feature logic lives in ``sql/features.sql``; this module only reads
the query text, binds the parameters and hands the result to pandas.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).parent / "sql"


def run_query(db_path: str | Path, name: str, **params) -> pd.DataFrame:
    """Execute ``sql/<name>.sql`` with named parameters."""
    query = (SQL_DIR / f"{name}.sql").read_text()
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(query, con, params=params)


def build_features(db_path: str | Path, bin_m: float = 10.0,
                   block_m: float = 150.0,
                   min_dist_m: float = 20.0) -> pd.DataFrame:
    """Spatially averaged, model-ready feature table (see features.sql)."""
    if block_m % bin_m:
        raise ValueError("block_m must be a multiple of bin_m")
    with sqlite3.connect(db_path) as con:
        lat0 = con.execute("SELECT AVG(lat) FROM measurements").fetchone()[0]
    return run_query(db_path, "features", bin_m=bin_m, block_m=block_m,
                     lat0=lat0, min_dist_m=min_dist_m)


def cell_summary(db_path: str | Path) -> pd.DataFrame:
    return run_query(db_path, "cell_summary")
