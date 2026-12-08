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
        row = {"day": day, "perfect_eur": perfect["revenue_eur"], "naive7_eur": float("nan"),
               "perfect_mwh": float(perfect["discharge_mw"].sum() * dt)}  # discharged energy = throughput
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


def summarise(bt: pd.DataFrame, bat: Battery, freq: str = "YS", daily_price: pd.Series | None = None) -> pd.DataFrame:
    """Aggregate the daily backtest by period (freq 'YS' = year, 'MS' = month).

    Revenue is annualised from the mean daily revenue of each period (EUR per MW of power per year),
    so partial periods are comparable. 'naive_share' only uses days where the naive strategy was
    feasible, so it is not distorted by skipped days.
    """
    df = bt.copy()
    df.index = pd.to_datetime(df.index)
    if daily_price is not None:
        dp = daily_price.copy()
        dp.index = pd.to_datetime(dp.index)
        df["mean_price"] = dp
    rows = []
    for period, g in df.groupby(pd.Grouper(freq=freq)):
        if g.empty:
            continue
        ok = g["naive7_eur"].notna()
        rows.append({
            "period": period,
            "days": len(g),
            "mean_price": g["mean_price"].mean() if "mean_price" in g else float("nan"),
            "perfect_eur_mw_yr": g["perfect_eur"].mean() * 365 / bat.power_mw,
            "naive7_eur_mw_yr": g["naive7_eur"].mean() * 365 / bat.power_mw,
            "naive_share": g.loc[ok, "naive7_eur"].sum() / g.loc[ok, "perfect_eur"].sum() if ok.any() else float("nan"),
            "naive_days_used": int(ok.sum()),
        })
    return pd.DataFrame(rows).set_index("period")
