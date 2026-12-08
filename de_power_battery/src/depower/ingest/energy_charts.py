"""Energy-Charts (Fraunhofer ISE) API client. No key required, CC BY 4.0 data.

Endpoints used (checked against the live API):
  /price?bzn=DE-LU&start=YYYY-MM-DD&end=YYYY-MM-DD
  /public_power?country=de&start=...&end=...
Note: the API currently marks these responses as 'deprecated'; check
https://api.energy-charts.info for the successor if calls start failing.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from ..config import ZONE

BASE = "https://api.energy-charts.info"
SOURCE = "energy_charts"

PSR_MAP = {
    "Solar": "solar",
    "Wind onshore": "wind_onshore",
    "Wind offshore": "wind_offshore",
    "Load": "load",
}


def _month_chunks(start: str, end: str):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    cur = s
    while cur <= e:
        nxt = min(cur + pd.offsets.MonthEnd(0), e)
        yield cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        cur = nxt + pd.Timedelta(days=1)


_MIN_INTERVAL_S = 1.0  # stay well under the API's rate limit
_last_call = 0.0


def _get(path: str, **params) -> dict:
    """GET with a minimum gap between calls and backoff on 429 / transient errors."""
    global _last_call
    last_err = "no attempt made"
    for attempt in range(7):
        wait = _MIN_INTERVAL_S - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            r = requests.get(f"{BASE}{path}", params=params, timeout=60)
        except requests.RequestException as exc:
            last_err = str(exc)
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        last_err = f"HTTP {r.status_code}"
        if r.status_code == 429:
            retry_after = r.headers.get("Retry-After", "")
            delay = float(retry_after) if retry_after.isdigit() else 15 * 2**attempt
            time.sleep(min(delay, 300))
        elif r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
        else:
            r.raise_for_status()
    raise RuntimeError(f"Energy-Charts request failed after retries ({last_err}): {path} {params}")


def _resolution_min(ts: pd.Series) -> int:
    if len(ts) < 2:
        return 60
    return int(ts.diff().dropna().mode().iloc[0].total_seconds() // 60)


def fetch_day_ahead_prices(start: str, end: str) -> pd.DataFrame:
    frames = []
    for s, e in _month_chunks(start, end):
        d = _get("/price", bzn=ZONE, start=s, end=e)
        if not d.get("unix_seconds"):
            continue
        df = pd.DataFrame(
            {"ts_utc": pd.to_datetime(d["unix_seconds"], unit="s", utc=True), "price_eur_mwh": d["price"]}
        )
        # Resolution can change mid-range (60 -> 15 min on 2025-10-01), so infer per chunk.
        df["resolution_min"] = _resolution_min(df["ts_utc"])
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["ts_utc", "zone", "resolution_min", "price_eur_mwh", "source"])
    out = pd.concat(frames, ignore_index=True)
    out["zone"], out["source"] = ZONE, SOURCE
    return out[["ts_utc", "zone", "resolution_min", "price_eur_mwh", "source"]]


def fetch_public_power(start: str, end: str) -> pd.DataFrame:
    frames = []
    for s, e in _month_chunks(start, end):
        d = _get("/public_power", country="de", start=s, end=e)
        if not d.get("unix_seconds"):
            continue
        ts = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
        res = _resolution_min(pd.Series(ts))
        for p in d["production_types"]:
            psr = PSR_MAP.get(p["name"])
            if psr is None:
                continue
            frames.append(
                pd.DataFrame({"ts_utc": ts, "psr": psr, "mw": p["data"], "resolution_min": res})
            )
    if not frames:
        return pd.DataFrame(columns=["ts_utc", "zone", "psr", "kind", "resolution_min", "mw", "source"])
    out = pd.concat(frames, ignore_index=True)
    out["zone"], out["kind"], out["source"] = ZONE, "actual", SOURCE
    return out[["ts_utc", "zone", "psr", "kind", "resolution_min", "mw", "source"]]


def fetch_public_power_forecast(start: str, end: str, forecast_type: str = "day-ahead") -> pd.DataFrame:
    """Day-ahead (or 'intraday' / 'current') forecasts for solar, wind and load.

    A token-free substitute for ENTSO-E's wind/solar forecast. Stored with kind='forecast'.
    Caveat: Energy-Charts' forecast series is not guaranteed to be the exact ENTSO-E
    submission; once you have the ENTSO-E token, compare the two with quality.cross_check.
    """
    frames = []
    for s, e in _month_chunks(start, end):
        for api_psr, psr in (("solar", "solar"), ("wind_onshore", "wind_onshore"),
                             ("wind_offshore", "wind_offshore"), ("load", "load")):
            ft = "day-ahead" if psr == "load" else forecast_type
            d = _get("/public_power_forecast", country="de", production_type=api_psr,
                     forecast_type=ft, start=s, end=e)
            if not d.get("unix_seconds"):
                continue
            ts = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
            frames.append(pd.DataFrame({
                "ts_utc": ts, "psr": psr, "mw": d["forecast_values"],
                "resolution_min": _resolution_min(pd.Series(ts)),
            }))
    if not frames:
        return pd.DataFrame(columns=["ts_utc", "zone", "psr", "kind", "resolution_min", "mw", "source"])
    out = pd.concat(frames, ignore_index=True)
    out["zone"], out["kind"], out["source"] = ZONE, "forecast", SOURCE
    return out[["ts_utc", "zone", "psr", "kind", "resolution_min", "mw", "source"]]
