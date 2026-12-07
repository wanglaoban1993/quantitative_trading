"""Backtest battery arbitrage on day-ahead prices, one local day at a time.

Strategies
  perfect : optimise on the day's actual prices (theoretical upper bound)
  naive7  : optimise on the prices of the same weekday one week earlier, settle at actual prices
Both ignore intraday, FCR/aFRR, market impact and trading costs, so results are
a conservative day-ahead-only estimate, not an achievable-return claim.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from ..config import TZ_LOCAL
from .optimizer import Battery, optimize_day, revenue


def _day_vectors(prices: pd.DataFrame) -> dict:
    df = prices.copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["local"] = df["ts_utc"].dt.tz_convert(TZ_LOCAL)
    df["day"] = df["local"].dt.date
    out = {}
    for day, g in df.sort_values("ts_utc").groupby("day"):
        res = int(g["resolution_min"].iloc[0])
        out[day] = (g["price_eur_mwh"].to_numpy(), res / 60.0)
    return out


def run_backtest(prices: pd.DataFrame, bat: Battery) -> pd.DataFrame:
    days = _day_vectors(prices)
    rows = []
    for day, (p, dt) in days.items():
        perfect = optimize_day(p, dt, bat)
        row = {"day": day, "perfect_eur": perfect["revenue_eur"], "naive7_eur": float("nan")}
        prev = day - timedelta(days=7)
        if prev in days:
            pp, pdt = days[prev]
            # Only usable when the lagged day has the same number of steps (skips DST days and the 60->15 min switch).
            if len(pp) == len(p) and pdt == dt:
                plan = optimize_day(pp, dt, bat)
                row["naive7_eur"] = revenue(plan, p, dt)
        rows.append(row)
    return pd.DataFrame(rows).set_index("day")


def annualise(bt: pd.DataFrame, bat: Battery) -> pd.Series:
    """EUR per MW of power per year, from the mean daily revenue."""
    return bt[["perfect_eur", "naive7_eur"]].mean() * 365 / bat.power_mw
