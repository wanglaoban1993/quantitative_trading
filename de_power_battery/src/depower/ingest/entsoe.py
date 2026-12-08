"""ENTSO-E Transparency Platform via entsoe-py. Needs ENTSOE_API_TOKEN.

Provides what Energy-Charts does not: day-ahead wind/solar *forecasts*, which are
required for the forecast-error module. NOTE: written against the entsoe-py API but
not exercised without a token; run `depower ingest --source entsoe` once you have one
and fix any column-name differences in the logs.
"""
from __future__ import annotations

import pandas as pd

from ..config import ZONE, entsoe_token

SOURCE = "entsoe"
_CODE = "DE_LU"


def _client():
    from entsoe import EntsoePandasClient  # lazy import: optional at test time

    return EntsoePandasClient(api_key=entsoe_token())


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="Europe/Berlin")


def fetch_day_ahead_prices(start: str, end: str) -> pd.DataFrame:
    s = _client().query_day_ahead_prices(_CODE, start=_ts(start), end=_ts(end) + pd.Timedelta(days=1))
    df = s.rename("price_eur_mwh").reset_index().rename(columns={"index": "ts_utc"})
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["resolution_min"] = int(df["ts_utc"].diff().dropna().mode().iloc[0].total_seconds() // 60)
    df["zone"], df["source"] = ZONE, SOURCE
    return _trim(df[["ts_utc", "zone", "resolution_min", "price_eur_mwh", "source"]], end)


def fetch_wind_solar(start: str, end: str) -> pd.DataFrame:
    """Day-ahead forecast and actual generation for solar and wind."""
    c = _client()
    s, e = _ts(start), _ts(end) + pd.Timedelta(days=1)
    rows = []

    fc = c.query_wind_and_solar_forecast(_CODE, start=s, end=e, psr_type=None)
    for col in fc.columns:
        psr = {"Solar": "solar", "Wind Onshore": "wind_onshore", "Wind Offshore": "wind_offshore"}.get(col)
        if psr:
            rows.append(_tidy(fc[col], psr, "forecast"))

    act = c.query_generation(_CODE, start=s, end=e, psr_type=None)
    if isinstance(act.columns, pd.MultiIndex):
        act = act.xs("Actual Aggregated", axis=1, level=1, drop_level=True)
    for col in act.columns:
        psr = {"Solar": "solar", "Wind Onshore": "wind_onshore", "Wind Offshore": "wind_offshore"}.get(col)
        if psr:
            rows.append(_tidy(act[col], psr, "actual"))

    return _trim(pd.concat(rows, ignore_index=True), end)


def _trim(df: pd.DataFrame, end: str) -> pd.DataFrame:
    """Drop points at or after local midnight following `end` (the API range is padded by one day)."""
    stop = (_ts(end) + pd.Timedelta(days=1)).tz_convert("UTC")
    return df[df["ts_utc"] < stop].reset_index(drop=True)


def _tidy(series: pd.Series, psr: str, kind: str) -> pd.DataFrame:
    df = series.rename("mw").reset_index().rename(columns={"index": "ts_utc"})
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["resolution_min"] = int(df["ts_utc"].diff().dropna().mode().iloc[0].total_seconds() // 60)
    df["zone"], df["psr"], df["kind"], df["source"] = ZONE, psr, kind, SOURCE
    return df[["ts_utc", "zone", "psr", "kind", "resolution_min", "mw", "source"]]
