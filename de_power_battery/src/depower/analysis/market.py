"""Market analysis: negative prices, solar capture rate, intraday spread."""
from __future__ import annotations

import pandas as pd

from ..config import TZ_LOCAL


def _prep(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["local"] = df["ts_utc"].dt.tz_convert(TZ_LOCAL)
    df["hours"] = df["resolution_min"] / 60.0
    return df


def negative_price_hours(prices: pd.DataFrame, freq: str = "YS") -> pd.Series:
    """Hours with price < 0, per year (default) or month ('MS'). Weights each step by its duration, so 15-min and 60-min data are comparable."""
    df = _prep(prices)
    neg = df[df["price_eur_mwh"] < 0].set_index("local")["hours"]
    return neg.resample(freq).sum()


def solar_capture_rate(prices: pd.DataFrame, solar: pd.DataFrame, freq: str = "MS") -> pd.DataFrame:
    """Capture rate = generation-weighted mean price / time-weighted mean price.

    prices: columns ts_utc, price_eur_mwh (hourly-aligned, see quality.to_hourly)
    solar:  columns ts_utc, mw
    A value of 0.7 means solar sold on average at 70 % of the baseload price (cannibalisation).
    """
    p = prices[["ts_utc", "price_eur_mwh"]].copy()
    s = solar[["ts_utc", "mw"]].copy()
    p["ts_utc"], s["ts_utc"] = pd.to_datetime(p["ts_utc"], utc=True), pd.to_datetime(s["ts_utc"], utc=True)
    j = p.merge(s, on="ts_utc", how="inner").dropna()
    j["local"] = j["ts_utc"].dt.tz_convert(TZ_LOCAL)
    j["rev"] = j["price_eur_mwh"] * j["mw"]
    g = j.set_index("local").resample(freq)
    out = pd.DataFrame(
        {
            "baseload": g["price_eur_mwh"].mean(),
            "solar_weighted": g["rev"].sum() / g["mw"].sum(),
        }
    )
    out["capture_rate"] = out["solar_weighted"] / out["baseload"]
    return out.dropna()


def daily_spread(prices: pd.DataFrame) -> pd.Series:
    """Max minus min price per local day: the raw opportunity for storage arbitrage."""
    df = _prep(prices)
    g = df.groupby(df["local"].dt.date)["price_eur_mwh"]
    return (g.max() - g.min()).rename("spread_eur_mwh")
