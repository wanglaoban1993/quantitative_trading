"""DuckDB storage. All timestamps are stored in UTC to sidestep DST ambiguity."""
from __future__ import annotations

import duckdb
import pandas as pd

from .config import DATA_DIR, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS day_ahead_price (
    ts_utc        TIMESTAMP NOT NULL,
    zone          VARCHAR   NOT NULL,
    resolution_min INTEGER  NOT NULL,
    price_eur_mwh DOUBLE,
    source        VARCHAR   NOT NULL,
    PRIMARY KEY (ts_utc, zone, source)
);
CREATE TABLE IF NOT EXISTS generation (
    ts_utc    TIMESTAMP NOT NULL,
    zone      VARCHAR   NOT NULL,
    psr       VARCHAR   NOT NULL,   -- solar, wind_onshore, wind_offshore, load, ...
    kind      VARCHAR   NOT NULL,   -- actual | forecast
    resolution_min INTEGER NOT NULL,
    mw        DOUBLE,
    source    VARCHAR   NOT NULL,
    PRIMARY KEY (ts_utc, zone, psr, kind, source)
);
CREATE TABLE IF NOT EXISTS imbalance_price (
    ts_utc    TIMESTAMP NOT NULL,
    zone      VARCHAR   NOT NULL,
    price_eur_mwh DOUBLE,
    source    VARCHAR   NOT NULL,
    PRIMARY KEY (ts_utc, zone, source)
);
"""


def connect(path=DB_PATH) -> duckdb.DuckDBPyConnection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def upsert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> int:
    """INSERT OR REPLACE a dataframe whose columns match the table's columns."""
    if df.empty:
        return 0
    df = df.copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_localize(None)
    con.register("_incoming", df)
    cols = ", ".join(df.columns)
    con.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _incoming")
    con.unregister("_incoming")
    return len(df)
