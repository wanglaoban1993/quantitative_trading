"""Data-quality checks and resolution harmonisation."""
from __future__ import annotations

import pandas as pd

from .config import TZ_LOCAL


def find_gaps(ts: pd.Series, resolution_min: int) -> pd.DataFrame:
    """Return missing intervals as (gap_start, gap_end, missing_steps)."""
    ts = pd.to_datetime(ts, utc=True).sort_values().drop_duplicates()
    step = pd.Timedelta(minutes=resolution_min)
    d = ts.diff()
    idx = d[d > step].index
    rows = [
        {"gap_start": ts.shift(1)[i] + step, "gap_end": ts[i] - step, "missing_steps": int(d[i] / step) - 1}
        for i in idx
    ]
    return pd.DataFrame(rows, columns=["gap_start", "gap_end", "missing_steps"])


def count_duplicates(ts: pd.Series) -> int:
    return int(pd.to_datetime(ts, utc=True).duplicated().sum())


def dst_day_lengths(ts: pd.Series, resolution_min: int) -> pd.Series:
    """Hours per local calendar day. 23 / 25 identify the DST change days (so 'a day' is not always 24 h)."""
    local = pd.to_datetime(ts, utc=True).dt.tz_convert(TZ_LOCAL)
    counts = local.dt.date.value_counts().sort_index()
    return counts * resolution_min / 60


def to_hourly(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Average sub-hourly values to hourly (UTC-aligned). Needed to compare data from before and after the 2025-10-01 15-min switch."""
    out = (
        df.set_index(pd.to_datetime(df["ts_utc"], utc=True))[value_col]
        .resample("1h")
        .mean()
        .rename(value_col)
        .reset_index()
    )
    return out


def cross_check(a: pd.Series, b: pd.Series, tol: float = 0.01) -> dict:
    """Compare two sources on their common index; report share of points differing by more than tol (relative)."""
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    if j.empty:
        return {"n": 0, "share_off": float("nan")}
    rel = (j.iloc[:, 0] - j.iloc[:, 1]).abs() / j.iloc[:, 1].abs().clip(lower=1.0)
    return {"n": len(j), "share_off": float((rel > tol).mean())}
