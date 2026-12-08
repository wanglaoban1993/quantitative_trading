"""Features for next-day hourly price forecasting.

Timing assumption (the rule that prevents look-ahead): the forecast for local day D is made
before the day-ahead auction of D-1. At that moment
  * all prices up to and including day D-1 are known (D-1 was published on D-2),
  * day-ahead wind / solar / load forecasts for day D are assumed to be available
    (a weather-driven forecaster would have its own; here the published forecasts stand in).
Nothing from day D's own prices may enter a feature. tests/test_forecast.py checks this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import quality
from ..config import TZ_LOCAL

GEN = ["solar", "wind_onshore", "wind_offshore", "load"]
LAG_FEATURES = ["hour", "dow", "month", "pd_mean", "pd_range", "l24_dev", "l168_dev", "mean7_dev"]
FUND_FEATURES = ["solar", "wind_onshore", "wind_offshore", "load", "res_load", "res_dev_day", "res_chg_24"]
# Actuals of day D-2 are complete at the time of the forecast (D-1 afternoon has not happened yet), hence a48.
A48_FEATURES = [f"{c}_a48" for c in GEN] + ["res_a48"]
FEATURE_SETS = {
    "lags_only": LAG_FEATURES,
    "full": LAG_FEATURES + FUND_FEATURES,
    # regulation-safe: the load forecast is due 2 h before gate closure; wind/solar only enter as old actuals
    "load_only": LAG_FEATURES + ["load", "load_chg_24"] + A48_FEATURES,
    # no forecasts at all
    "persist": LAG_FEATURES + A48_FEATURES,
}
NOISY = ["solar", "wind_onshore", "wind_offshore"]


def load_frame(con, source: str = "energy_charts") -> pd.DataFrame:
    """Hourly price plus day-ahead forecasts of solar, wind and load, indexed by UTC hour."""
    prices = con.execute(
        "SELECT ts_utc, resolution_min, price_eur_mwh FROM day_ahead_price WHERE source=? ORDER BY ts_utc",
        [source],
    ).df()
    frame = quality.to_hourly(prices, "price_eur_mwh").rename(columns={"price_eur_mwh": "price"}).set_index("ts_utc")
    for psr in GEN:
        g = con.execute(
            "SELECT ts_utc, mw FROM generation WHERE source=? AND psr=? AND kind='forecast' ORDER BY ts_utc",
            [source, psr],
        ).df()
        frame = frame.join(quality.to_hourly(g, "mw").set_index("ts_utc")["mw"].rename(psr), how="left")
    for psr in GEN:  # actuals, only used lagged by 48 h
        g = con.execute(
            "SELECT ts_utc, mw FROM generation WHERE source=? AND psr=? AND kind='actual' ORDER BY ts_utc",
            [source, psr],
        ).df()
        frame = frame.join(quality.to_hourly(g, "mw").set_index("ts_utc")["mw"].rename(f"{psr}_act"), how="left")
    return frame


def _add_noise(df: pd.DataFrame, k: float, seed: int, phi: float = 0.9) -> None:
    """Degrade wind/solar forecasts in place: add AR(1) noise with std = k x the published forecast's own error std.

    k=1 doubles the error variance. AR(1) (phi=0.9) because real forecast errors persist over hours.
    """
    rng = np.random.default_rng(seed)
    for c in NOISY:
        sd = (df[c] - df[f"{c}_act"]).std()
        z = rng.standard_normal(len(df))
        e = np.empty(len(df))
        e[0] = z[0]
        for t in range(1, len(df)):
            e[t] = phi * e[t - 1] + np.sqrt(1 - phi ** 2) * z[t]
        df[c] = (df[c] + k * sd * e).clip(lower=0)


def build_features(frame: pd.DataFrame, noise_k: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """frame: UTC hourly index, columns price + GEN (+ GEN_act). Returns frame with features, baselines and target y.

    noise_k > 0 degrades the wind/solar forecast columns (see _add_noise) to mimic a weaker forecaster.
    """
    df = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="1h", tz="UTC")).copy()
    if noise_k > 0:
        _add_noise(df, noise_k, seed)
    local = df.index.tz_convert(TZ_LOCAL)
    df["day"] = pd.to_datetime(local.date)
    df["hour"], df["dow"], df["month"] = local.hour, local.day_of_week, local.month

    daily = df.groupby("day")["price"].agg(["mean", "min", "max"])
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    prev = daily.shift(1)  # day D-1 as seen from day D
    df["pd_mean"] = df["day"].map(prev["mean"])
    df["pd_range"] = df["day"].map(prev["max"] - prev["min"])
    df["mean7"] = df["day"].map(daily["mean"].shift(1).rolling(7, min_periods=7).mean())

    p = df["price"]
    df["lag24"], df["lag168"] = p.shift(24), p.shift(168)
    df["avg7"] = sum(p.shift(24 * k) for k in range(1, 8)) / 7  # baseline: same-hour mean of the last 7 days
    df["l24_dev"] = df["lag24"] - df["pd_mean"]
    df["l168_dev"] = df["lag168"] - df["pd_mean"]
    df["mean7_dev"] = df["mean7"] - df["pd_mean"]

    df["res_load"] = df["load"] - df["solar"] - df["wind_onshore"] - df["wind_offshore"]
    df["res_dev_day"] = df["res_load"] - df.groupby("day")["res_load"].transform("mean")
    df["res_chg_24"] = df["res_load"] - df["res_load"].shift(24)
    df["load_chg_24"] = df["load"] - df["load"].shift(24)
    if all(f"{c}_act" in df for c in GEN):
        for c in GEN:
            df[f"{c}_a48"] = df[f"{c}_act"].shift(48)
        df["res_a48"] = df["load_a48"] - df["solar_a48"] - df["wind_onshore_a48"] - df["wind_offshore_a48"]

    df["y"] = df["price"] - df["pd_mean"]  # target: deviation from yesterday's mean, robust to level shifts
    return df
